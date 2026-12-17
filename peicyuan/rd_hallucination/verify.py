"""P0 gray-box verifier. All media preprocessing stays inside the official wrapper."""
import math
import json
import re
from . import official  # official import path, bytecode disabled
from mapping_prompt import mapping_prompt


def parse_definitions(prompt):
    pairs = re.findall(r'^\* \*\*(.*?)\*\*\s*\n\s*\* \*\*Definition\*\*: (\[.*\])',
                       prompt, flags=re.M)
    definitions = {}
    for name, value in pairs:
        strings = json.loads(value)
        if (name in definitions or not isinstance(strings, list) or len(strings) != 1
                or not isinstance(strings[0], str) or not strings[0].strip()):
            raise ValueError(f'Invalid official definition: {name}')
        definitions[name] = strings[0]
    missing = set(official.ARTIFACTS) - definitions.keys()
    if missing:
        raise ValueError(f'Missing official definitions: {sorted(missing)}')
    return {name: definitions[name] for name in official.ARTIFACTS}


DEFINITIONS = parse_definitions(mapping_prompt)
QUESTION_VARIANTS = ('official', 'definition')


def question_definition(artifact, question_variant):
    if question_variant not in QUESTION_VARIANTS:
        raise ValueError(f'Unknown question variant: {question_variant}')
    return DEFINITIONS[artifact] if question_variant == 'definition' else None


def tf_prompt(modality, artifact, question_variant='official'):
    from inference.prompt import PERCEPTION_TF_PROMPT_GUIDE
    if modality not in ('image', 'video') or artifact not in official.ARTIFACTS:
        raise ValueError('Expected visual modality and official artifact name')
    # The official guide defines a question slot, not a format-string question.
    question = (f'Is there {artifact} in the {modality}? '
                '(Answer yes if you think it is true, and answer no otherwise.)')
    definition = question_definition(artifact, question_variant)
    if definition is not None:
        question = (f'Is there {artifact} in the {modality}? Definition of {artifact}: {definition} '
                    '(Answer yes if you think it is true, and answer no otherwise.)')
    return PERCEPTION_TF_PROMPT_GUIDE.splitlines()[1].format(modality=modality) + '\n' + question


def system_hint():
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT
    return SYSTEM_HINT


def inspect_tokens(tokenizer):
    """Inspect all case/space variants; aggregate unique single-token alternatives.

    If ANY variant is multi-token, use the explicit lowercase sequences yes/no
    (no EOS) instead. These disjoint prefix events have sequence-probability mass.
    """
    variants = {label: [prefix + word for prefix in ('', ' ')
                       for word in (label, label.title(), label.upper())]
                for label in ('yes', 'no')}
    encodings = {label: {s: list(tokenizer.encode(s, add_special_tokens=False)) for s in strings}
                 for label, strings in variants.items()}
    if any(not ids for group in encodings.values() for ids in group.values()):
        raise ValueError('Empty yes/no encoding')
    single = all(len(ids) == 1 for group in encodings.values() for ids in group.values())
    ids = {label: sorted({v[0] for v in group.values()}) for label, group in encodings.items()}
    if single and set(ids['yes']) & set(ids['no']):
        raise ValueError('Overlapping yes/no token IDs')
    sequences = {label: encodings[label][label] for label in ('yes', 'no')}
    if not single and (sequences['yes'] == sequences['no'] or
                       sequences['yes'][:len(sequences['no'])] == sequences['no'] or
                       sequences['no'][:len(sequences['yes'])] == sequences['yes']):
        raise ValueError('Candidate sequences must define disjoint prefix events')
    return dict(mode='single_token_union' if single else 'explicit_sequences',
                encodings=encodings, token_ids=ids if single else sequences,
                sequence_policy='lowercase, no leading space, no EOS' if not single else None)


def scores_from_logits(logits, decision):
    import torch
    logp = torch.log_softmax(torch.as_tensor(logits).double(), dim=-1)
    logs = [torch.logsumexp(logp[decision['token_ids'][label]], 0).item() for label in ('yes', 'no')]
    return scores_from_logprobs(*logs)


def scores_from_logprobs(yes, no):
    top = max(yes, no)
    if not math.isfinite(top):
        raise ValueError('Nonfinite candidate probabilities')
    denom = math.exp(yes - top) + math.exp(no - top)
    return dict(q=math.exp(yes - top) / denom, mass=math.exp(top) * denom,
                log_p_yes=yes, log_p_no=no)


class GenerationProbe:
    """Delegate model operations; return sequences to the unchanged upstream decoder.

    output_logits contains RAW logits (Transformers 4.57.6), unlike output_scores.
    Forced candidate decoding uses raw logits before the prefix constraint.
    """
    def __init__(self, model, decision):
        self.model, self.decision = model, decision
        self.result = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, **kwargs):
        import torch
        raw = self.model.generate(**kwargs, return_dict_in_generate=True, output_logits=True)
        first = raw.logits[0][0].detach().cpu().double()
        sequences = raw.sequences
        del raw
        if self.decision['mode'] == 'single_token_union':
            self.result = scores_from_logits(first, self.decision)
        else:
            start = kwargs['input_ids'].shape[-1]
            logs = []
            for label in ('yes', 'no'):
                tokens = self.decision['token_ids'][label]
                forced = dict(kwargs, max_new_tokens=len(tokens), min_new_tokens=len(tokens),
                              prefix_allowed_tokens_fn=lambda batch, ids, t=tokens: [t[len(ids) - start]])
                candidate = self.model.generate(**forced, return_dict_in_generate=True, output_logits=True)
                if candidate.sequences[0, start:].tolist() != tokens:
                    raise ValueError('Forced sequence terminated unexpectedly')
                logs.append(sum(torch.log_softmax(step[0].double(), -1)[token].item()
                                for step, token in zip(candidate.logits, tokens)))
                del candidate
            self.result = scores_from_logprobs(*logs)
        # Keep only candidate logits, not a vocabulary-sized output per question.
        self.result['first_step_candidate_logits'] = {
            label: {str(i): first[i].item() for i in sorted(set(ids))}
            for label, ids in self.decision['token_ids'].items()}
        return sequences


class Verifier:
    def __init__(self, wrapper, question_variant='official'):
        if question_variant not in QUESTION_VARIANTS:
            raise ValueError(f'Unknown question variant: {question_variant}')
        self.question_variant = question_variant
        self.wrapper = wrapper
        wrapper.ensure_loaded()
        self.decision = inspect_tokens(wrapper.processor.tokenizer)
        self.last_model_calls = 0

    def __call__(self, media_path, modality, artifact):
        from inference.dataio.samples import TaskSample
        from inference.runner.common import _set_all_seeds
        _set_all_seeds(42)
        wrapper = self.wrapper
        wrapper.system_hint, wrapper.user_prefix = system_hint(), None
        wrapper.generation_overrides = {}
        sample = TaskSample(task='p0', sample_id='p0', modality=modality,
                            prompt=tf_prompt(modality, artifact, self.question_variant), fake_path=str(media_path),
                            relative_fake_path=str(media_path))
        original = wrapper.model
        probe = GenerationProbe(original, self.decision)
        wrapper.model = probe
        try:
            text = wrapper.generate(sample)
        finally:
            wrapper.model = original
        self.last_model_calls = 1 if self.decision['mode'] == 'single_token_union' else 3
        return dict(probe.result, answer=text, token_decision=self.decision,
                    question_variant=self.question_variant,
                    definition=question_definition(artifact, self.question_variant),
                    prompt=sample.prompt, system_hint=wrapper.system_hint,
                    model_calls=self.last_model_calls)


def load_verifier(cache_dir, question_variant='official'):
    """Server entry only. Offline prevents all accidental downloads."""
    import os
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from inference.runner.tf_eval import instantiate_wrapper
    from inference.runner.common import maybe_localize
    model = maybe_localize('Qwen/Qwen3-VL-8B-Instruct', str(cache_dir))
    wrapper = instantiate_wrapper(model, max_new_tokens=512, torch_dtype='bf16', device_map='auto',
                                  gpus='0', per_gpu_max_memory_gib=None, flash_attn=False,
                                  cache_dir=str(cache_dir), offline=True, video_max_frames=16,
                                  system_hint=system_hint(), user_prefix=None, offload=False)
    return Verifier(wrapper, question_variant)
