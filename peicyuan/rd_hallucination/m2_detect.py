"""M2 sampled Type-B detection launcher (frozen spec step 1, M2 item 1).

Runs the OFFICIAL ``inference.cli.run_detection`` unchanged, except that
Qwen3VLWrapper generation is forced to ``do_sample=True, temperature=T, top_p=P``.

Why a property and not ``wrapper.generation_overrides = {...}``: the official runner
resets ``wrapper.generation_overrides = {}`` before EVERY item
(TriDF/3_Benchmark/inference/runner/common.py:175) and ``Qwen3VLWrapper.generate``
only merges that dict into its greedy defaults (``do_sample=False, temperature=0.0``,
qwen.py:344-347) at qwen.py:349-350. A plain attribute would therefore be wiped.
We install a data-descriptor on the wrapper CLASS: assignments are stored (so the
official reset keeps working) but reads always return ``{**assigned, **sampling}``.

Also tags each written detection record with ``m2_sampling`` (by wrapping
``inference.runner.common.write_json_atomic``) and writes a run-config JSON OUTSIDE the
official output tree (``<output-root>/../m2_config/``) so the mapper/validate/convert
scanners never see it.

Modes:
  python -B -m rd_hallucination.m2_detect run  --sample-index I --seed S [--temperature T]
        [--top-p P] [--top-k K] -- <official run_detection args, without --seed>
  python -B -m rd_hallucination.m2_detect plan --manifest M --run R --cache-dir C --n N ...
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import shlex
import sys
import time
from pathlib import Path

from .common import OFFICIAL, OFFICIAL_COMMIT

sys.dont_write_bytecode = True

MODEL_DIR = 'Qwen3-VL-8B-Instruct'  # official models/<sanitized model id> directory
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_SEED_BASE = 1000
SEED_STRIDE = 1000  # per-item retries use seed+attempt (<=2), so strides never collide


class SamplingPatchError(RuntimeError):
    """Official code no longer matches what the override relies on; do not start."""


def sampling_kwargs(temperature, top_p, top_k=None):
    if not temperature or temperature <= 0:
        raise ValueError('temperature must be > 0 for sampling')
    if not 0 < top_p <= 1:
        raise ValueError('top_p must be in (0, 1]')
    kwargs = {'do_sample': True, 'temperature': float(temperature), 'top_p': float(top_p)}
    if top_k is not None:
        kwargs['top_k'] = int(top_k)
    return kwargs


def install_sampling(wrapper_class, kwargs):
    """Force `kwargs` into generation_overrides on every read. Returns an undo callable."""
    source = inspect.getsource(wrapper_class.generate)
    if 'gen_kwargs.update(self.generation_overrides)' not in source or '"do_sample": False' not in source:
        raise SamplingPatchError(
            f'{wrapper_class.__name__}.generate no longer merges generation_overrides over greedy defaults '
            f'(verified at official commit {OFFICIAL_COMMIT})')
    if isinstance(inspect.getattr_static(wrapper_class, 'generation_overrides', None), property):
        raise SamplingPatchError('generation_overrides is already a property; use a fresh process')
    forced = dict(kwargs)

    def getter(self):
        merged = dict(self.__dict__.get('_m2_assigned_overrides') or {})
        merged.update(forced)  # sampling settings always win, including over runner resets
        return merged

    def setter(self, value):
        self.__dict__['_m2_assigned_overrides'] = dict(value or {})

    wrapper_class.generation_overrides = property(getter, setter)

    def undo():
        del wrapper_class.generation_overrides
    return undo


def install_record_tagging(common_module, tag):
    """Add `m2_sampling` to every detection record dict written by the official runner.

    The same dict object is later put in the task summary, so one in-place mutation
    covers both the per-sample file and the summary.
    """
    original = common_module.write_json_atomic

    def tagged(payload, path, *a, **kw):
        if isinstance(payload, dict) and 'response' in payload and 'sample' in payload:
            payload['m2_sampling'] = dict(tag)
        return original(payload, path, *a, **kw)
    common_module.write_json_atomic = tagged

    def undo():
        common_module.write_json_atomic = original
    return undo


def split_official(argv):
    if '--' not in argv:
        raise SystemExit('Official run_detection args must follow a literal "--"')
    i = argv.index('--')
    return argv[:i], argv[i + 1:]


def _official_value(official, flag):
    for i, v in enumerate(official):
        if v == flag and i + 1 < len(official):
            return official[i + 1]
    return None


def _official_values(official, flag):
    out = []
    for v in official[official.index(flag) + 1:] if flag in official else []:
        if v.startswith('--'):
            break
        out.append(v)
    return out


def write_run_config(official, tag, settings):
    out_root = _official_value(official, '--output-root')
    if out_root is None:
        raise SystemExit('--output-root is required in the official args')
    out_root = Path(out_root).resolve()
    tasks = '+'.join(_official_values(official, '--only-tasks')) or 'all'
    path = out_root.parent / 'm2_config' / f'{out_root.name}__{tasks}.json'
    config = dict(settings, official_args=official, model=_official_value(official, '--models'),
                  max_new_tokens=_official_value(official, '--max-new-tokens'),
                  video_max_frames=_official_value(official, '--video-max-frames'),
                  official_commit=OFFICIAL_COMMIT, written_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  note='sampling forced via class-level generation_overrides property (rd_hallucination.m2_detect)')
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old.get('sampling') != tag:
            raise SystemExit(f'{path} exists with different sampling settings; use a NEW run directory')
        return path  # resume with identical settings
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return path


def run(argv):
    p = argparse.ArgumentParser(prog='m2_detect run')
    p.add_argument('--sample-index', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--temperature', type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument('--top-p', type=float, default=DEFAULT_TOP_P)
    p.add_argument('--top-k', type=int, default=None,
                   help='default: not set, i.e. the model generation_config top_k applies (recorded as null)')
    mine, official = split_official(argv)
    a = p.parse_args(mine)
    if '--seed' in official:
        raise SystemExit('Pass --seed before "--" (it is re-injected into the official args)')
    kwargs = sampling_kwargs(a.temperature, a.top_p, a.top_k)
    tag = dict(sample_index=a.sample_index, seed=a.seed, **kwargs, top_k_explicit=a.top_k is not None,
               launcher='rd_hallucination.m2_detect')
    config_path = write_run_config(official, tag, dict(sampling=tag))
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    qwen = importlib.import_module('inference.wrappers.qwen')
    common = importlib.import_module('inference.runner.common')
    undo_sampling = install_sampling(qwen.Qwen3VLWrapper, kwargs)
    undo_tag = install_record_tagging(common, tag)
    print(f'[M2] sampling {json.dumps(tag)}; config {config_path}', flush=True)
    sys.argv = ['run_detection', *official, '--seed', str(a.seed)]
    try:
        cli = importlib.import_module('inference.cli.run_detection')
        cli.main()
    finally:
        undo_tag()
        undo_sampling()


def sample_seed(index, seed_base=DEFAULT_SEED_BASE):
    return seed_base + SEED_STRIDE * index


def _replace_flag(args, flag, value):
    args = list(args)
    i = args.index(flag)
    args[i + 1] = str(value)
    return args


def _drop_flag(args, flag):
    args = list(args)
    i = args.index(flag)
    del args[i:i + 2]
    return args


def plan_commands(*, manifest, run_dir, cache_dir, n, batch=None, temperature=DEFAULT_TEMPERATURE,
                  top_p=DEFAULT_TOP_P, top_k=None, gpus='0', seed_base=DEFAULT_SEED_BASE, only_sample=None,
                  stages=('detect', 'mapper')):
    """Step-0 planner reused: layout <run>/s{i}/B/<batch>/... and <run>/s{i}/mapB/<batch>/..."""
    from .pipeline import commands
    run_dir = Path(run_dir).resolve()
    result = []
    for i in range(n):
        if only_sample is not None and i != only_sample:
            continue
        seed = sample_seed(i, seed_base)
        root = run_dir / f's{i}'
        if 'detect' in stages:
            for cmd in commands('detection', manifest=manifest, run=root / 'B', batch=batch, cache_dir=cache_dir):
                mod = cmd.index('-m') + 1
                if cmd[mod] != 'inference.cli.run_detection':
                    raise ValueError('Unexpected detection planner output')
                official = _replace_flag(_drop_flag(cmd[mod + 1:], '--seed'), '--gpus', gpus)
                mine = ['--sample-index', i, '--seed', seed, '--temperature', temperature, '--top-p', top_p]
                if top_k is not None:
                    mine += ['--top-k', top_k]
                result.append(dict(sample=i, seed=seed, stage='detect', cmd=[
                    *cmd[:mod], 'rd_hallucination.m2_detect', 'run', *map(str, mine), '--', *official]))
        if 'mapper' in stages:
            config = json.loads((Path(manifest) / 'manifest_config.json').read_text(encoding='utf-8'))
            batches = ('main', 'realvideo') if batch in (None, 'all') else (batch,)
            batches = tuple(b for b in batches if config.get('batches', {'main': config['tasks']}).get(b))
            for b in batches:
                for cmd in commands('mapper', input_root=root / 'B' / b / 'models' / MODEL_DIR, output=root / 'mapB', batch=b, cache_dir=cache_dir):
                    result.append(dict(sample=i, seed=seed, stage='mapper', batch=b, cmd=cmd))
    return result


def plan_main(argv):
    p = argparse.ArgumentParser(prog='m2_detect plan', description='Print the commands for N sampled runs')
    p.add_argument('--manifest', required=True)
    p.add_argument('--run', required=True, help='M2 run root; sample i goes to <run>/s{i}/')
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--batch', choices=('main', 'realvideo', 'all'))
    p.add_argument('--temperature', type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument('--top-p', type=float, default=DEFAULT_TOP_P)
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--gpus', default='0', help='CUDA ids as seen AFTER CUDA_VISIBLE_DEVICES (default 0)')
    p.add_argument('--seed-base', type=int, default=DEFAULT_SEED_BASE)
    p.add_argument('--only-sample', type=int, default=None, help='print only this sample index (one GPU per index)')
    p.add_argument('--stage', choices=('detect', 'mapper', 'both'), default='both')
    a = p.parse_args(argv)
    if a.n < 1:
        p.error('--n must be >= 1')
    stages = ('detect', 'mapper') if a.stage == 'both' else (a.stage,)
    for item in plan_commands(manifest=a.manifest, run_dir=a.run, cache_dir=a.cache_dir, n=a.n, batch=a.batch,
                              temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, gpus=a.gpus,
                              seed_base=a.seed_base, only_sample=a.only_sample, stages=stages):
        print(f"# sample {item['sample']} seed {item['seed']} {item['stage']} {item.get('batch', '')}".rstrip())
        print(shlex.join(item['cmd']))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ('run', 'plan'):
        raise SystemExit(__doc__)
    (run if argv[0] == 'run' else plan_main)(argv[1:])


if __name__ == '__main__':
    main()
