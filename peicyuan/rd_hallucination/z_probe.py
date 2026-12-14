"""Resumable Z inference with unchanged Verifier and observed processor telemetry."""
import argparse
from pathlib import Path
import math
import time
import uuid

from .common import write_json
from .m3_common import new_output, read_json, sha256
from .p0 import digest


class ObservedModel:
    """Observe actual model inputs without changing processor/model arguments."""
    def __init__(self, model, processor, telemetry):
        self.model, self.processor, self.telemetry = model, processor, telemetry

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, **kwargs):
        grid = kwargs.get('image_grid_thw')
        if grid is not None:
            grids = grid.detach().cpu().tolist()
            ip = self.processor.image_processor
            patch, merge = ip.patch_size, ip.merge_size
            self.telemetry.update(image_grid_thw=grids,
                processed_image_dims=[[h*patch, w*patch] for t, h, w in grids],
                visual_token_count=sum(t*h*w//(merge*merge) for t, h, w in grids))
        return self.model.generate(**kwargs)


def load_records(root, expected, kind='probe'):
    config = read_json(Path(root)/'config.json')
    if config['kind'] != kind or config['items_sha256'] != digest(expected):
        raise ValueError('Inference manifest binding mismatch')
    lookup = {r['id']: r for r in expected}
    result = {}
    for file in (Path(root)/'records').glob('*.json'):
        r = read_json(file)
        key = r['item']['id']
        if key in result or key not in lookup or r['item'] != lookup[key]:
            raise ValueError('Duplicate/foreign/mismatched inference record')
        if kind == 'probe' and r['status'] == 'ok':
            if not isinstance(r.get('q'), (int, float)) or not math.isfinite(r['q']) or not 0 <= r['q'] <= 1:
                raise ValueError('Invalid saved q')
        result[key] = r
    return result


def cache_revision(cache):
    from inference.runner.common import maybe_localize
    import os
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    resolved = maybe_localize('Qwen/Qwen3-VL-8B-Instruct', str(cache))
    if resolved == 'Qwen/Qwen3-VL-8B-Instruct':
        from huggingface_hub import try_to_load_from_cache
        config = try_to_load_from_cache(resolved, 'config.json', cache_dir=str(cache))
        if not isinstance(config, str):
            raise ValueError('Qwen config is absent from the offline cache')
        # Keep the snapshot path: config may be a symlink into blobs.
        path = Path(config).absolute().parent
    else:
        path = Path(resolved).resolve()
    if path.parent.name != 'snapshots' or len(path.name) != 40:
        raise ValueError('Expected immutable offline Qwen snapshot, as used by M3')
    return dict(revision=path.name, config_sha256=sha256(path/'config.json'))


def run(manifest, output, factory, split='train', rule=None, resume=False,
        kind='probe', media_root=None, cache=None):
    from .z_analyze import authorize
    payload = read_json(manifest)
    method = payload['method'] if kind == 'probe' else 'z1'
    frozen = authorize(method, split, rule)
    if kind == 'probe':
        if payload['split'] != split or payload['rule_sha256'] != (sha256(rule) if rule else None):
            raise ValueError('View split/freeze mismatch')
        rows = payload['views']
        for r in rows:
            if sha256(r['path']) != r['output_sha256']:
                raise ValueError('View bytes differ from inventory')
    else:
        rows = payload
    revision = cache_revision(cache) if cache else dict(revision='synthetic')
    if frozen and revision != frozen['training']['revision']:
        raise ValueError('Val model revision differs from train freeze')
    config = dict(schema='Z-inference-r2', kind=kind, method=method, split=split,
        items_sha256=digest(rows), input_sha256=sha256(manifest), rule_sha256=sha256(rule) if rule else None,
        revision=revision, seed=42, dtype='bf16', max_new_tokens=128 if kind == 'localize' else 512,
        coordinates='relative_0_1000', question_variant='official', do_sample=False)
    if kind == 'localize':
        from .z_localize import SYSTEM, prompt
        config['system_hint'] = SYSTEM
        config['prompts_sha256'] = digest([prompt(r['artifact']) for r in rows])
        root = Path(media_root).resolve()
        paths = [(root/r['sample_path']).resolve() for r in rows]
        if any(not path.is_relative_to(root) for path in paths):
            raise ValueError('Escaping localization source path')
        config['source_sha256'] = {r['id']: sha256(path) for r, path in zip(rows, paths)}
    out = Path(output).resolve()
    if resume:
        if read_json(out/'config.json') != config:
            raise ValueError('Resume provenance mismatch')
        done = load_records(out, rows, kind)
    else:
        out = new_output(out)
        write_json(out/'config.json', config)
        done = {}
    import torch
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    pending = [r for r in rows if r['id'] not in done]
    model = factory() if pending else None
    if cuda:
        torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_start
    load_peak = torch.cuda.max_memory_allocated() if cuda else 0
    if cache and model:
        actual = getattr(model.wrapper.model.config, '_commit_hash', None)
        loaded_path = Path(getattr(model.wrapper.model.config, '_name_or_path', '')).resolve()
        if actual != revision['revision'] and not (loaded_path.parent.name == 'snapshots' and loaded_path.name == revision['revision']):
            raise ValueError('Loaded model revision differs from offline snapshot')
    tick, code = time.perf_counter(), 1
    failures = 0
    try:
        for r in pending:
            telemetry = dict(processed_image_dims=None, visual_token_count=None)
            wrapper = getattr(model, 'wrapper', None)
            original = wrapper.model if wrapper else None
            if wrapper:
                wrapper.model = ObservedModel(original, wrapper.processor, telemetry)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                path = r['path'] if kind == 'probe' else str(Path(media_root)/r['sample_path'])
                result = model(path, 'image', r['artifact'])
                if kind == 'probe':
                    if not math.isfinite(result['q']) or not 0 <= result['q'] <= 1:
                        raise ValueError('Nonfinite/out-of-range q')
                    result['status'] = 'ok'
            except Exception as exc:
                result = dict(status='invalid', error=f'{type(exc).__name__}: {exc}', raw_text=None)
            finally:
                if wrapper:
                    wrapper.model = original
                if cuda:
                    torch.cuda.synchronize()
            failures += result['status'] == 'invalid'
            write_json(out/'records'/(digest(r['id'])+'.json'), dict(result, item=r, telemetry=dict(telemetry,
                latency_ms=(time.perf_counter()-start)*1000,
                peak_vram_bytes=torch.cuda.max_memory_allocated() if cuda else 0)))
        code = 0
    finally:
        write_json(out/('attempt_'+uuid.uuid4().hex+'.json'), dict(exit_code=code,
            wall_seconds=time.perf_counter()-tick, load_seconds=load_seconds, load_peak_vram_bytes=load_peak,
            failed_N=failures, pending_N=len(pending), skipped_N=len(done)))
    return config


def main():
    from .verify import load_verifier
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('manifest', 'output', 'cache-dir', 'split'):
        p.add_argument('--'+k, required=True)
    p.add_argument('--rule')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    run(a.manifest, a.output, lambda: load_verifier(a.cache_dir), a.split, a.rule, a.resume, cache=a.cache_dir)


if __name__ == '__main__':
    main()
