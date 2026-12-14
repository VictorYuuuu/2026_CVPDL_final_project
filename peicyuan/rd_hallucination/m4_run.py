"""M4-only guarded official detection/mapper launcher; no upstream file edits.

The official factory, wrapper, prompts, retries, seed and generation are retained.
Models load and pass revision assertions before entering the inference loop.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import os
from pathlib import Path
import sys
import time
import weakref

from .common import OFFICIAL, write_json
from .m3_common import new_output, read_json, sha256
from .m4_agree import load_frozen
from .m4_revision import EXTERNAL_IDS, MAPPER_ID, assert_loaded, preflight
from .pipeline import commands


def authorize_split(split, rule):
    if split == 'val':
        if not rule:
            raise ValueError('Train frozen-rule JSON required BEFORE any val inference')
        return load_frozen(rule)  # standalone diagnostics allowed even after failed gate
    if split != 'train':
        raise ValueError('Only train and val are in scope')
    return None


def guarded_factory(factory, resolved, telemetry, torch):
    """Preload outside the official runner's per-sample exception handling."""
    def build(*args, **kwargs):
        wrapper = factory(*args, **kwargs)
        if wrapper.model_id != resolved['resolved_id']:
            raise ValueError('Unexpected registry identity')
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        wrapper.ensure_loaded()
        assert_loaded(wrapper, resolved)
        load_seconds = time.perf_counter()-started
        load_peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        telemetry['load_seconds'] = telemetry.get('load_seconds', 0)+load_seconds
        telemetry['load_peak_vram_bytes'] = max(telemetry.get('load_peak_vram_bytes', 0), load_peak)
        telemetry['dtype'] = str(getattr(wrapper.model, 'dtype', wrapper._torch_dtype))
        reference = weakref.ref(wrapper)
        original = weakref.WeakMethod(wrapper.generate)
        def generate(sample):
            current = reference()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            response = None
            try:
                response = original()(sample)
                return response
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tokenizer = getattr(current, 'tokenizer', None)
                count = len(tokenizer.encode(response, add_special_tokens=False)) if tokenizer and response else None
                telemetry['attempts'].append(dict(sample_id=sample.sample_id, task=sample.task,
                    latency_ms=(time.perf_counter()-start)*1000,
                    peak_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
                    reencoded_tokens=count, truncation_proxy=count >= current.max_new_tokens-5 if count is not None else None,
                    truncation_note='re-encoded text length >= token budget minus 5; proxy, not generation finish_reason'))
        wrapper.generate = generate
        return wrapper
    return build


def run(stage, split, model_id, download_log, cache_dir, output, manifest=None, input_root=None, rule=None):
    frozen = authorize_split(split, rule)
    if model_id not in EXTERNAL_IDS:
        raise ValueError('Only the two frozen M4 external models are allowed')
    out = new_output(output)
    if os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise ValueError('TRANSFORMERS_OFFLINE=1 is required')
    target = model_id if stage == 'detection' else MAPPER_ID
    resolved = preflight(download_log, target, cache_dir)
    if frozen is not None:
        recorded = frozen['training']['revisions'][model_id][stage]['resolved']
        if resolved['revision'] != recorded['revision'] or resolved['log_sha256'] != recorded['log_sha256']:
            raise ValueError('Val revision/log differs from frozen train inference')
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    import torch
    if stage == 'detection':
        config = read_json(Path(manifest)/'manifest_config.json')
        if any(not t.startswith('img_') for tasks in config['batches'].values() for t in tasks):
            raise ValueError('M4 inference requires image-only manifests')
        planned = commands('detection', manifest=manifest, run=out/'B', batch='main',
                           cache_dir=cache_dir, model_id=model_id)
        owner = importlib.import_module('inference.runner.common')
        entrypoint = importlib.import_module('inference.cli.run_detection').main
    elif stage == 'mapper':
        planned = commands('mapper', input_root=input_root, output=out/'mapB', batch='main', cache_dir=cache_dir)
        owner = importlib.import_module('inference.runner.eval_hallucination_from_analysis_text')
        from .mapper_launch import main as entrypoint
    else:
        raise ValueError('Unknown M4 inference stage')
    versions = {}
    for name in ('torch', 'transformers', 'huggingface-hub', 'timm', 'einops', 'qwen-vl-utils'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    telemetry = dict(stage=stage, split=split, model_id=model_id, resolved=resolved,
                     rule_sha256=sha256(rule) if rule else None, versions=versions,
                     base_seed=42, max_retries=2, attempts=[])
    original, argv = owner.build_model_wrapper, sys.argv
    owner.build_model_wrapper = guarded_factory(original, resolved, telemetry, torch)
    out.mkdir(parents=True)
    try:
        for cmd in planned:
            sys.argv = [cmd[3], *cmd[4:]]
            entrypoint()
    finally:
        owner.build_model_wrapper = original
        sys.argv = argv
        from .m3_project import record_files
        records = record_files(out/'B/main/models'/model_id.split('/')[-1] if stage == 'detection' else out/'mapB/main')
        telemetry['records'] = [dict(key=list(k), latency_ms=r.get('latency_ms'), final_seed=r.get('final_seed'),
                                     fallback_count=r.get('fallback_count'), response_sha256=hashlib.sha256(
                                         str(r.get('response', '')).encode()).hexdigest()) for k, (_, r) in records.items()]
        write_json(out/'telemetry.json', telemetry)
    return telemetry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('detection', 'mapper'))
    p.add_argument('--split', choices=('train', 'val'), required=True)
    for name in ('model-id', 'download-log', 'cache-dir', 'output'):
        p.add_argument('--'+name, required=True)
    for name in ('manifest', 'input-root', 'rule'):
        p.add_argument('--'+name)
    a = p.parse_args()
    if a.stage == 'detection' and not a.manifest or a.stage == 'mapper' and not a.input_root:
        p.error('--manifest is required for detection; --input-root for mapper')
    run(a.stage, a.split, a.model_id, a.download_log, a.cache_dir, a.output, a.manifest, a.input_root, a.rule)


if __name__ == '__main__':
    main()
