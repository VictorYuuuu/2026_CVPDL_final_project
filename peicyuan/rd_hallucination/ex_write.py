"""EX offline, batch-one writer and blind prose mapper (separate processes)."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import time
import uuid

from .common import canonical, write_json
from .m3_common import read_json, sha256
from .ex_region import (CONDITIONS, REGIONS, MAPPER_SYSTEM, WRITER_SYSTEM,
                        checked, digest, seal, load_bundle, mapper_prompt)


def normalized_regions(names):
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError('Expected a list of region strings')
    return [r for r in REGIONS if r in names], sum(n not in REGIONS for n in names)


def parse_line(text):
    """Score the last terminal span; remove every span from mapper prose.

    R3 also accepts exact unbracketed names on the last nonblank line, only
    when the Regions marker starts that line. Bracketed R2 behavior is unchanged.

    A malformed span extends to the next marker or end of its line. It cannot
    establish set equality, so multiple spans including one are a conflict.
    """
    markers = list(re.finditer(r'\bRegions[ \t]*:', text, re.I))
    spans, sets, prose = [], [], []
    cursor = 0
    for i, marker in enumerate(markers):
        stop = text.find('\n', marker.end())
        stop = len(text) if stop < 0 else stop
        if i+1 < len(markers):
            stop = min(stop, markers[i+1].start())
        match = re.match(r'[ \t]*(\[[^\]\r\n]*\])', text[marker.end():stop])
        end = marker.end()+match.end() if match else stop
        prose.append(text[cursor:marker.start()])
        line_start = text.rfind('\n', 0, marker.start())+1
        period = re.match(r'[ \t]*\.', text[end:stop]) if match else None
        cursor = (stop if not text[line_start:marker.start()].strip()
                  else end+period.end() if period else end)
        names = None
        bracketless = False
        try:
            if match is None:
                if text[line_start:marker.start()].strip() or text[stop:].strip():
                    raise ValueError('Unbracketed regions require the last standalone line')
                raw = text[marker.end():stop].strip()
                if raw.endswith('.'):
                    raw = raw[:-1].strip()
                names = [s.strip() for s in raw.split(',')]
                if not all(name in REGIONS for name in names):
                    raise ValueError('Unbracketed regions require nonempty exact names')
                bracketless = True
            else:
                raw = match.group(1)
                # Region names in the frozen prompt need not be quoted.
                try:
                    names = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    names = [s.strip().strip('\"\'') for s in raw[1:-1].split(',')] if raw[1:-1].strip() else []
            normalized_regions(names)
        except (ValueError, SyntaxError, TypeError):
            names = None
        spans.append((end, names, bracketless))
        sets.append(set(names) if names is not None else None)
    prose.append(text[cursor:])
    result = dict(prose='\n'.join(line.strip() for line in ''.join(prose).splitlines() if line.strip()),
                  regions=[], parse_failure=True, abstention=False, dropped_names=0, bracketless=False,
                  regions_lines=len(spans),
                  conflict=len(spans) > 1 and (any(s is None for s in sets) or any(s != sets[0] for s in sets[1:])))
    if spans:
        end, names, bracketless = spans[-1]
        if names is not None and re.fullmatch(r'\s*\.?\s*', text[end:]):
            regions, dropped = normalized_regions(names)
            result.update(regions=regions, parse_failure=False, abstention=names == [],
                          dropped_names=dropped, bracketless=bracketless)
    return result


def parse_map(text):
    result = dict(regions=[], parse_failure=True, abstention=False, dropped_names=0)
    try:
        obj = json.loads(text)
        regions, dropped = normalized_regions(obj['regions'])
        result.update(regions=regions, dropped_names=dropped, parse_failure=False,
                      abstention=obj['regions'] == [])
    except (ValueError, TypeError, KeyError):
        pass
    return result


def snapshot(cache, model, revision=None):
    """Resolve only a cached immutable HF commit, never a remote model name."""
    root = Path(cache)/('models--'+model.replace('/', '--'))
    if revision is None:
        revision = (root/'refs/main').read_text(encoding='utf-8').strip()
    if re.fullmatch(r'[0-9a-f]{40}', revision) is None:
        raise ValueError('Model revision must be a full immutable 40-hex commit')
    path = root/'snapshots'/revision
    if not path.is_dir() or not (path/'config.json').is_file():
        raise FileNotFoundError(f'Offline snapshot unavailable: {path}')
    # HF files may be symlinks to blobs; hashes cover their actual contents.
    files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
    if not any(n.endswith('.safetensors') for n in files):
        raise FileNotFoundError('No model safetensors in offline snapshot')
    return dict(model=model, revision=revision, path=str(path.resolve()), files=files)


class GenerateMeter:
    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.input_tokens = self.output_tokens = 0
        self.truncated = False

    def __getattr__(self, name):
        return getattr(self.model, name)

    def generate(self, **kwargs):
        self.calls += 1
        ids = kwargs['input_ids']
        if ids.shape[0] != 1:
            raise ValueError('EX requires batch 1')
        result = self.model.generate(**kwargs)
        sequences = result.sequences if hasattr(result, 'sequences') else result
        self.input_tokens = int(ids.shape[-1])
        self.output_tokens = int(sequences.shape[-1]-ids.shape[-1])
        eos = kwargs.get('eos_token_id', getattr(getattr(self.model, 'generation_config', None), 'eos_token_id', None))
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        self.truncated = self.output_tokens >= kwargs['max_new_tokens'] and int(sequences[0, -1]) not in eos
        return result


class Engine:
    def __init__(self, spec, cache, mode, max_new_tokens=None):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('EX inference requires exactly one visible CUDA device')
        from . import official  # read-only official import path
        from inference.runner.tf_eval import instantiate_wrapper
        if mode == 'map':
            from inference.wrappers.qwen import Qwen3TextWrapper
            from .mapper_launch import install_prompt_patch
            install_prompt_patch(Qwen3TextWrapper)
        # Same loader/settings used by verify/z_localize, with a pinned local path.
        # Registry matching uses the basename, so a snapshot's commit directory
        # cannot select the class. Select by exact ID, pin before ensure_loaded.
        self.wrapper = instantiate_wrapper(spec['model'], max_new_tokens=(max_new_tokens or 256) if mode == 'write' else 1024,
            torch_dtype='bf16', device_map='auto', gpus='0', per_gpu_max_memory_gib=None,
            flash_attn=False, cache_dir=str(cache), offline=True, video_max_frames=16,
            system_hint=WRITER_SYSTEM if mode == 'write' else MAPPER_SYSTEM,
            user_prefix=None, offload=False)
        self.wrapper.model_id = spec['path']
        self.wrapper.ensure_loaded()
        self.wrapper.generation_overrides = dict(do_sample=False)

    def __call__(self, prompt, image=None):
        import torch
        from inference.dataio.samples import TaskSample
        from inference.runner.common import _set_all_seeds
        _set_all_seeds(42)
        wrapper = self.wrapper
        original = wrapper.model
        meter = GenerateMeter(original)
        wrapper.model = meter
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            raw = wrapper.generate(TaskSample(task='ex', sample_id='ex', modality='image' if image else 'text',
                prompt=prompt, fake_path=str(image) if image else '',
                relative_fake_path=str(image) if image else ''))
            torch.cuda.synchronize()
        finally:
            wrapper.model = original
        if meter.calls != 1:
            raise ValueError(f'Expected one model call, got {meter.calls}')
        return dict(raw_text=raw, seconds=time.perf_counter()-start,
                    input_tokens=meter.input_tokens, output_tokens=meter.output_tokens,
                    truncated=meter.truncated, model_calls=meter.calls,
                    peak_cuda_bytes=int(torch.cuda.max_memory_allocated()))


def plan_rows(manifest, conditions, limit_images=None, allowed_conditions=None):
    allowed = allowed_conditions if allowed_conditions is not None else ('W1', 'W2') if manifest['examples'] else CONDITIONS
    if len(set(conditions)) != len(conditions) or not set(conditions) <= set(allowed):
        raise ValueError('Invalid conditions for split')
    paths = sorted({r['sample_path'] for r in manifest['items']})
    if limit_images is not None:
        if limit_images != 5 or manifest['split'] != 'DEV' or len(paths) < 5:
            raise ValueError('Smoke requires exactly 5 DEV images')
        paths = paths[:5]
    return [(r, c) for r in manifest['items'] if r['sample_path'] in paths for c in conditions]


def record_key(item_id, condition):
    return digest([item_id, condition])


def load_records(directory):
    directory = Path(directory)
    config = checked(directory/'config.json')
    records = {}
    for p in sorted((directory/'records').glob('*.json')):
        row = checked(p)
        key = record_key(row['item_id'], row['condition'])
        if p.stem != key or key in records or row['config_sha256'] != config['sha256']:
            raise ValueError('Record identity/config mismatch')
        records[key] = row
    expected = set(config['record_keys'])
    if set(records) - expected:
        raise ValueError('Unexpected inference records')
    return config, records


def run(mode, items_path, output, cache, media_root=None, writer=None,
        conditions=None, resume=False, limit_images=None, revision=None, factory=Engine,
        snapshot_fn=snapshot, *, bundle_loader=load_bundle, profile=None):
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    manifest, prompts = bundle_loader(items_path)
    conditions = conditions or (list(profile['conditions']) if profile else
                               ['W1', 'W2'] if manifest['examples'] else list(CONDITIONS))
    plans = plan_rows(manifest, conditions, limit_images, profile['conditions'] if profile else None)
    output = Path(output)
    model_name = 'Qwen/Qwen3-VL-8B-Instruct' if mode == 'write' else 'Qwen/Qwen3-8B'
    spec = snapshot_fn(cache, model_name, revision)
    writer_records = {}
    if mode == 'map':
        wc, writer_records = load_records(writer)
        if (wc['items_file_sha256'] != sha256(items_path) or
                set(writer_records) != set(wc['record_keys'])):
            raise ValueError('Mapper requires complete writer output on the same items')
        plans = [(r, c) for r, c in plans if record_key(r['item_id'], c) in writer_records]
        if {record_key(r['item_id'], c) for r, c in plans} != set(writer_records):
            raise ValueError('Mapper selection differs from writer selection')
    if not plans:
        raise ValueError('Empty inference plan')
    media = {}
    if mode == 'write':
        if media_root is None:
            raise ValueError('Writer requires media root')
        root = Path(media_root).resolve()
        for r, _ in plans:
            path = (root/canonical(r['sample_path'])).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Media outside root')
            media[r['sample_path']] = sha256(path)
    config = seal(dict(schema='EX-inference-r1', mode=mode, split=manifest['split'],
        examples=manifest['examples'], items_file_sha256=sha256(items_path),
        prompts_file_sha256=sha256(Path(items_path).parent/'prompts.json'),
        snapshot=spec, batch=1, max_new_tokens=(profile['max_new_tokens'] if profile else 256) if mode == 'write' else 1024,
        greedy=True, seed=42, thinking=False if mode == 'map' else None,
        conditions=conditions, limit_images=limit_images,
        record_keys=[record_key(r['item_id'], c) for r, c in plans],
        media_root=str(Path(media_root).resolve()) if media_root else None, media_sha256=media,
        writer_records_sha256={k: v['sha256'] for k, v in writer_records.items()},
        code_sha256=sha256(__file__), region_code_sha256=sha256(Path(__file__).with_name('ex_region.py')),
        **({'profile': profile} if profile else {})))
    if resume:
        previous, done = load_records(output)
        if previous != config:
            raise ValueError('Resume configuration/input/model/code changed')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/'records').mkdir()
        (output/'errors').mkdir()
        write_json(output/'config.json', config)
        done = {}
    engine = None
    for row, condition in plans:
        key = record_key(row['item_id'], condition)
        if key in done:
            continue
        if engine is None:
            engine = factory(spec, cache, mode, **(dict(max_new_tokens=profile['max_new_tokens'])
                                                   if profile and mode == 'write' else {}))
        image = None
        if mode == 'write':
            prompt = prompts['prompts'][row['item_id']][condition]
            image = Path(media_root)/row['sample_path']
            if condition in (profile['gray_conditions'] if profile else ('W1-gray',)):
                from PIL import Image
                with Image.open(image) as original:
                    size = original.size
                image = output/'gray'/f'{row["item_id"]}.png'
                image.parent.mkdir(exist_ok=True)
                if not image.exists():
                    Image.new('RGB', size, (128, 128, 128)).save(image)
                with Image.open(image) as control:
                    if control.size != size or control.convert('RGB').getextrema() != ((128, 128),)*3:
                        raise ValueError('Gray image changed')
        else:
            source = writer_records[key]
            prompt = mapper_prompt(parse_line(source['raw_text'])['prose'], row['artifact'])
        start = time.perf_counter()
        try:
            result = engine(prompt, image)
        except Exception as exc:
            write_json(output/'errors'/f'{key}-{uuid.uuid4().hex}.json', seal(dict(
                item_id=row['item_id'], condition=condition, config_sha256=config['sha256'],
                status='error', error_type=type(exc).__name__, seconds=time.perf_counter()-start)))
            raise
        parsed = parse_line(result['raw_text']) if mode == 'write' else parse_map(result['raw_text'])
        write_json(output/'records'/f'{key}.json', seal(dict(result, parsed=parsed, status='ok',
            item_id=row['item_id'], condition=condition, config_sha256=config['sha256'],
            prompt=prompt, image_sha256=sha256(image) if image else None)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for mode in ('write', 'map'):
        cmd = sub.add_parser(mode)
        for name in ('items', 'output', 'cache'):
            cmd.add_argument('--'+name, required=True)
        cmd.add_argument('--media-root', required=mode == 'write')
        cmd.add_argument('--writer', required=mode == 'map')
        cmd.add_argument('--conditions', nargs='+', choices=CONDITIONS)
        cmd.add_argument('--limit-images', type=int)
        cmd.add_argument('--revision', help='Full cached HF commit (default: freeze cached refs/main)')
        cmd.add_argument('--resume', action='store_true')
    a = p.parse_args()
    run(a.command, a.items, a.output, a.cache, a.media_root, a.writer,
        a.conditions, a.resume, a.limit_images, a.revision)


if __name__ == '__main__':
    main()
