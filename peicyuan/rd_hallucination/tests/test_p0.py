"""CPU-only P0 tests: real official preprocessing with fake model/processor."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from rd_hallucination.common import OFFICIAL, ROOT, write_json
from rd_hallucination.official import ARTIFACTS
from rd_hallucination.p0 import (digest, prepare_claims, run_manifest, select_tf, stratified_sample,
                                 tf_population)
from rd_hallucination.p0_report import auc, claimed_report, load_run, tf_metrics, tf_report
from rd_hallucination.verify import (GenerationProbe, Verifier, inspect_tokens,
                                     scores_from_logits, scores_from_logprobs, system_hint, tf_prompt)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [0 if text.strip().lower() == 'yes' else 1]


def test_prompt_exact_official_guide_and_question():
    from inference.prompt import PERCEPTION_TF_PROMPT_GUIDE
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT
    for mod in ('image', 'video'):
        expected = f'<{mod}>\nIs there Noise in the {mod}? (Answer yes if you think it is true, and answer no otherwise.)'
        assert tf_prompt(mod, 'Noise') == expected
        assert PERCEPTION_TF_PROMPT_GUIDE.splitlines()[1].format(modality=mod) == f'<{mod}>'
    # At least one question in the real official bank has this exact wording.
    source = json.loads((OFFICIAL / 'benchmark_perception_tf/img_editing_questions.json').read_text(encoding='utf-8'))
    assert any(r['question'] == tf_prompt('image', r['artifact']) for r in source if r['question_type'] == 'artifact')
    assert system_hint() == SYSTEM_HINT and '\n\nTask:\n' in system_hint()
    assert '\\n' not in system_hint()
    with pytest.raises(ValueError):
        tf_prompt('audio', 'Noise')


def test_candidate_inspection_deduplicates_and_records_variants():
    decision = inspect_tokens(Tokenizer())
    assert decision['mode'] == 'single_token_union'
    assert decision['token_ids'] == {'yes': [0], 'no': [1]}
    assert set(decision['encodings']['yes']) == {'yes', 'Yes', 'YES', ' yes', ' Yes', ' YES'}


def test_distinct_case_and_space_ids_are_aggregated():
    class Distinct:
        def encode(self, text, **kwargs):
            return [(['yes', 'Yes', 'YES', ' yes', ' Yes', ' YES',
                      'no', 'No', 'NO', ' no', ' No', ' NO']).index(text)]
    decision = inspect_tokens(Distinct())
    result = scores_from_logits(torch.zeros(14), decision)
    assert result['q'] == pytest.approx(.5)
    assert result['mass'] == pytest.approx(12 / 14)


def test_multitoken_fallback_and_invalid_tokenizers():
    class Multi(Tokenizer):
        def encode(self, text, **kwargs):
            return [0, 2] if text.strip().lower() == 'yes' else [1, 2]
    result = inspect_tokens(Multi())
    assert result['mode'] == 'explicit_sequences'
    assert result['token_ids'] == {'yes': [0, 2], 'no': [1, 2]}
    class Empty:
        def encode(self, *args, **kwargs):
            return []
    class Collision:
        def encode(self, *args, **kwargs):
            return [1]
    for tokenizer in (Empty(), Collision()):
        with pytest.raises(ValueError):
            inspect_tokens(tokenizer)


def test_q_mass_math_and_extreme_logits():
    decision = inspect_tokens(Tokenizer())
    result = scores_from_logits(torch.tensor([2., 1., 3.]), decision)
    assert result['q'] == pytest.approx(torch.sigmoid(torch.tensor(1.)).item())
    assert result['mass'] == pytest.approx(torch.softmax(torch.tensor([2., 1., 3.]), 0)[:2].sum().item())
    assert scores_from_logits([-10000., -10001., 10000.], decision)['q'] == pytest.approx(result['q'])
    assert scores_from_logprobs(-10000, -10000)['q'] == .5


@pytest.mark.parametrize('modality', ['image', 'video'])
def test_official_preprocessing_parity(monkeypatch, tmp_path, modality):
    from inference.dataio.samples import TaskSample
    from inference.wrappers.qwen import Qwen3VLWrapper
    events = []
    class Inputs(dict):
        def to(self, **kwargs):
            events.append(('to', kwargs))
            return self
    class Processor:
        tokenizer = Tokenizer()
        def apply_chat_template(self, messages, **kwargs):
            events.append(('template', messages, kwargs))
            return 'official chat'
        def __call__(self, **kwargs):
            events.append(('processor', kwargs))
            return Inputs(input_ids=torch.tensor([[2, 2]]))
        def batch_decode(self, ids, **kwargs):
            events.append(('decode', ids.tolist(), kwargs))
            return ['yes']
    class Model:
        device = torch.device('cpu')
        def generate(self, **kwargs):
            events.append(('generate', {k: v for k, v in kwargs.items() if k != 'input_ids'}))
            sequence = torch.tensor([[2, 2, 0]])
            if kwargs.get('return_dict_in_generate'):
                return SimpleNamespace(sequences=sequence, logits=(torch.tensor([[2., 1., 0.]]),))
            return sequence
    def vision(messages):
        events.append(('vision', messages))
        return ['image payload'], [list(range(25))] if modality == 'video' else None
    monkeypatch.setitem(sys.modules, 'qwen_vl_utils', SimpleNamespace(process_vision_info=vision))
    wrapper = Qwen3VLWrapper('mock', video_max_frames=16, max_new_tokens=512, torch_dtype=torch.bfloat16)
    wrapper.model, wrapper.processor, wrapper._loaded = Model(), Processor(), True
    path = tmp_path / 'media'
    sample = TaskSample('p0', 'p0', modality, tf_prompt(modality, 'Noise'), str(path), str(path))
    wrapper.system_hint = system_hint()
    expected_answer = wrapper.generate(sample)
    baseline = list(events)
    events.clear()
    model = wrapper.model
    result = Verifier(wrapper)(path, modality, 'Noise')
    assert result['answer'] == expected_answer
    assert result['q'] == pytest.approx(.73105857863)
    assert wrapper.model is model
    # All messages, template args, vision packing, processor args, device transfer,
    # and decoding args are the actual official function calls, identical.
    assert [e for e in events if e[0] != 'generate'] == [e for e in baseline if e[0] != 'generate']
    generated = next(e[1] for e in events if e[0] == 'generate')
    assert generated == dict(max_new_tokens=512, do_sample=False, temperature=0.0,
                             return_dict_in_generate=True, output_logits=True)
    if modality == 'video':
        assert next(e[1] for e in events if e[0] == 'processor')['videos'] == [list(range(16))]
    text = next(e[1] for e in events if e[0] == 'template')[-1]['content'][-1]['text']
    assert text.startswith('Is there Noise')  # Official strip_modality_tags was called.


def test_sequence_probe_uses_raw_conditional_probabilities():
    class Model:
        def generate(self, **kwargs):
            assert kwargs['output_logits']
            prefix = kwargs.get('prefix_allowed_tokens_fn')
            if prefix:
                first = prefix(0, torch.tensor([9, 9]))[0]
                second = prefix(0, torch.tensor([9, 9, first]))[0]
                return SimpleNamespace(sequences=torch.tensor([[9, 9, first, second]]),
                                       logits=(torch.tensor([[0., 0., 0.]]), torch.tensor([[0., 0., 0.]])))
            return SimpleNamespace(sequences=torch.tensor([[9, 9, 0]]), logits=(torch.tensor([[0., 0., 0.]]),))
    probe = GenerationProbe(Model(), dict(mode='explicit_sequences', token_ids={'yes': [0, 2], 'no': [1, 2]}))
    result = probe.generate(input_ids=torch.tensor([[9, 9]]), max_new_tokens=512, do_sample=False, temperature=0.)
    assert result.tolist() == [[9, 9, 0]]
    assert probe.result['q'] == .5
    assert probe.result['mass'] == pytest.approx(2 / 9)


def test_sampler_determinism_allocation():
    rows = [dict(id=i, modality='image' if i < 6 else 'video', artifact='Noise', gt_answer=True) for i in range(10)]
    sample, strata = stratified_sample(rows, 5, ('modality',), seed=42)
    assert sample == stratified_sample(list(reversed(rows)), 5, ('modality',), seed=42)[0]
    assert strata == [dict(modality='image', population_N=6, sample_N=3),
                      dict(modality='video', population_N=4, sample_N=2)]
    assert len({r['id'] for r in sample}) == 5
    with pytest.raises(ValueError):
        stratified_sample(rows, 11, ('modality',))


def test_real_tf_population_and_1000_strata(tmp_path):
    train = ROOT / 'baseline_data/splits/v1/train.csv'
    bank = OFFICIAL / 'benchmark_perception_tf'
    rows, summary = tf_population(train, bank)
    assert summary == dict(N=8331, yes_N=4350, no_N=3981, media_N=1944, nonfake_N=0, nonnull_location_N=0)
    out = tmp_path / 'selection'
    summary = select_tf(train, bank, out)
    selected = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    strata = json.loads((out / 'selection.json').read_text(encoding='utf-8'))['strata']
    assert len(selected) == sum(s['sample_N'] for s in strata) == 1000
    assert len(strata) == 68
    for s in strata:
        assert s['sample_N'] == sum(r['modality'] == s['modality'] and r['artifact'] == s['artifact']
                                    and str(r['gt_answer']) == s['gt_answer'] for r in selected)
    assert summary['group_overlap'] == dict(val=0, test_id=0, test_ood=0)


def test_population_discrepancy_stops(tmp_path):
    from rd_hallucination.common import write_csv
    train = tmp_path / 'train.csv'
    write_csv(train, [], ['sample_path', 'label', 'group_id', 'task', 'split'])
    with pytest.raises(ValueError, match='discrepancy'):
        tf_population(train, OFFICIAL / 'benchmark_perception_tf')


def test_resumption_and_reports_fail_closed(tmp_path):
    manifest = tmp_path / 'manifest.json'
    items = [dict(id=str(i), sample_path='img_editing/x', modality='image', artifact='Noise', gt_answer=True) for i in range(3)]
    write_json(manifest, items)
    (tmp_path / 'img_editing').mkdir()
    (tmp_path / 'img_editing/x').write_text('mock media', encoding='utf-8')
    calls = []
    def verify(*args):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError('interrupted')
        return dict(answer='yes', q=.8, mass=.5, token_decision={})
    out = tmp_path / 'run'
    with pytest.raises(RuntimeError):
        run_manifest(manifest, tmp_path, out, lambda: verify)
    with pytest.raises(ValueError, match='Incomplete'):
        load_run(out, manifest)
    assert len(list((out / 'records').glob('*.json'))) == 1
    first = next((out / 'records').glob('*.json')).read_bytes()
    run_manifest(manifest, tmp_path, out, lambda: verify, resume=True)
    assert len(calls) == 4  # one completed + interruption + two remaining
    assert first in [p.read_bytes() for p in (out / 'records').glob('*.json')]
    assert len(load_run(out, manifest)) == 3
    run_manifest(manifest, tmp_path, out, lambda: pytest.fail('must not load model'), resume=True)
    with pytest.raises(FileExistsError):
        run_manifest(manifest, tmp_path, out, lambda: verify)
    with pytest.raises(ValueError, match='configuration'):
        run_manifest(manifest, tmp_path, out, lambda: verify, resume=True, config={'changed': True})
    assert len(list(out.glob('attempt_*.json'))) == 3


def test_toy_tf_report():
    rows = [dict(item=dict(modality='image', artifact='Noise', gt_answer=y), answer=a, q=q, mass=.4)
            for y, a, q in [(True, 'yes', .9), (True, 'yes.', .6), (False, 'no', .2), (False, 'yes', .6)]]
    report = tf_report(rows)
    assert report['overall']['balanced_accuracy'] == .5
    assert report['overall']['invalid_answer_rate'] == .25
    assert report['overall']['AUROC'] == .875
    assert report['overall']['mean_mass'] == .4
    assert tf_metrics([])['balanced_accuracy'] is None
    assert auc([True], [.7]) is None
    assert len(report['strata']) == 2
    with_zero = tf_report(rows, [dict(modality='video', artifact='Noise', gt_answer='False', population_N=1)])
    empty = next(s for s in with_zero['strata'] if s['modality'] == 'video')
    assert empty['N'] == 0 and empty['population_N'] == 1 and empty['AUROC'] is None


def test_claimed_toy_scores_zero_claims_penalty_and_scope():
    def sample(sid, label, artifacts, status='valid', prediction='Likely Manipulated'):
        return dict(batch='main', task='img_editing', runner_sample_id=sid, label=label, sample_path=sid,
                    modality='image', mapped_artifacts=artifacts, gt_artifacts=['Noise'], gt_status='matched',
                    evaluation_artifacts=['Noise', 'Banding'], validation_status=status,
                    handled=status == 'missing-keys', prediction=prediction)
    samples = [sample('1', 'fake', ['Noise', 'Banding']), sample('2', 'fake', []),
               sample('3', 'real', ['Noise'], 'valid-equivalent'),
               sample('4', 'fake', ['Banding'], 'missing-keys')]
    rows = [dict(item=dict(sample_key=['main', 'img_editing', sid], artifact=a), q=q)
            for sid, a, q in [('1', 'Noise', .8), ('1', 'Banding', .4), ('3', 'Noise', .5), ('4', 'Banding', .2)]]
    result = claimed_report(samples, rows)
    assert result['handled_excluded_N'] == result['valid_equivalent_N'] == 1
    overall = result['overall']
    assert overall['claimed_AUROC'] == 1
    assert overall['real_claims']['N'] == 1
    assert overall['zero_claim_samples_N'] == 1
    baseline = overall['thresholds'][0]
    assert baseline['Cover'] == .5 and baseline['CHAIR'] == .75
    at_5 = next(r for r in overall['thresholds'] if r['tau'] == .5)
    assert at_5['CHAIR'] == .5 and at_5['Cover'] == .5
    assert at_5['deletion_rate'] == pytest.approx(1 / 3)
    assert claimed_report(samples, rows, True)['handled_excluded_N'] == 0
    with pytest.raises(ValueError, match='Missing/extra'):
        claimed_report(samples, rows[:1])


def test_prepare_claims_uses_official_parse_and_source_modality(monkeypatch, tmp_path):
    from rd_hallucination.tests.test_phase1 import fixture_population, mapped, mapping_text, response
    from rd_hallucination.common import read_csv, write_csv
    # Use the existing real official GT fixture and identities, with an explicit
    # train CSV so no val paths can accidentally enter the diagnostic.
    predictions, maps, cross, gt = fixture_population(tmp_path)
    cross_file = tmp_path / 'crosswalk.csv'
    write_csv(cross_file, cross, list(cross[0]))
    for pred in predictions:
        pred['sample']['modality'] = 'image'
    train = tmp_path / 'train.csv'
    fields = ['sample_path', 'task', 'label', 'group_id', 'split']
    write_csv(train, [dict(sample_path=r['sample_path'], task=r['task'], label=r['label'],
                           group_id=r['sample_path'], split='train') for r in cross], fields)
    pred_file, map_file = tmp_path / 'pred.json', tmp_path / 'map.json'
    write_json(pred_file, predictions)
    write_json(map_file, maps)
    out = tmp_path / 'claims'
    prepare_claims(cross_file, [str(pred_file)], [str(map_file)], gt, out, train=train)
    selected = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert all(r['modality'] == 'image' for r in selected)
    assert all(r['artifact'] in ARTIFACTS for r in selected)
    # Official detector can exit zero while storing [ERROR]; never treat that
    # as an ordinary baseline classification in the claimed-artifact diagnostic.
    predictions[0]['response'] = '[ERROR] failure'
    error_file = tmp_path / 'error_predictions.json'
    write_json(error_file, predictions)
    with pytest.raises(ValueError, match='detector response'):
        prepare_claims(cross_file, [str(error_file)], [str(map_file)], gt, tmp_path / 'bad_claims', train=train)


def test_claim_sample_proportions_and_train_only(tmp_path):
    from rd_hallucination.p0 import select_claim_samples, train_rows
    from rd_hallucination.common import read_csv, write_csv
    out = tmp_path / 'chosen'
    select_claim_samples(ROOT / 'baseline_data/splits/v1/train.csv', out)
    _, rows = read_csv(out / 'samples.csv')
    selection = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
    assert len(rows) == 100 and all(r['split'] == 'train' for r in rows)
    assert {r['label'] for r in rows} == {'fake', 'real'}
    assert all(abs(s['sample_N'] - s['population_N'] * 100 / selection['population_N']) < 1
               for s in selection['strata'])
    invalid = tmp_path / 'train.csv'
    write_csv(invalid, [dict(rows[0], split='val')], list(rows[0]))
    with pytest.raises(ValueError, match='Only train'):
        train_rows(invalid)


def test_probe_failure_restores_official_model(tmp_path):
    class Wrapper:
        processor = SimpleNamespace(tokenizer=Tokenizer())
        model = object()
        def ensure_loaded(self):
            pass
        def generate(self, sample):
            raise RuntimeError('model failure')
    wrapper = Wrapper()
    original = wrapper.model
    with pytest.raises(RuntimeError):
        Verifier(wrapper)(tmp_path / 'x', 'image', 'Noise')
    assert wrapper.model is original


def test_resume_corruption_and_missing_media(tmp_path):
    item = dict(id='1', sample_path='img_editing/x', modality='image', artifact='Noise')
    manifest = tmp_path / 'manifest.json'
    write_json(manifest, [item])
    out = tmp_path / 'run'
    with pytest.raises(ValueError, match='Missing media'):
        run_manifest(manifest, tmp_path, out, lambda: pytest.fail('no model'))
    (tmp_path / 'img_editing').mkdir()
    (tmp_path / 'img_editing/x').write_text('media', encoding='utf-8')
    (out / 'records' / (digest('1') + '.json')).write_text('{broken', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        run_manifest(manifest, tmp_path, out, lambda: pytest.fail('no model'), resume=True)


def test_detection_and_empty_claim_penalties_remain_fixed():
    sample = dict(batch='main', task='img_editing', runner_sample_id='1', sample_path='x',
                  modality='image', label='fake', validation_status='valid', handled=False,
                  gt_status='matched', mapped_artifacts=['Noise'], gt_artifacts=['Noise'],
                  evaluation_artifacts=['Noise'], prediction='Likely Authentic')
    row = dict(item=dict(sample_key=['main', 'img_editing', '1'], artifact='Noise'), q=.4)
    thresholds = claimed_report([sample], [row])['overall']['thresholds']
    assert thresholds[0]['CHAIR'] == 1 and thresholds[0]['Cover'] == 1
    assert next(t for t in thresholds if t['tau'] == .5)['CHAIR'] == 1
    assert next(t for t in thresholds if t['tau'] == .5)['Cover'] == 0
