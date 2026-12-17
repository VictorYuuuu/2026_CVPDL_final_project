"""Offline revision enforcement for the unmodified official M4 loaders.

download.log is JSON, containing immutable revisions and a SHA256 inventory of
every snapshot file. This module never downloads or rewrites cache references.
"""
import argparse
import os
from pathlib import Path
import re

from .common import canonical, write_json
from .m3_common import read_json, sha256

EXTERNAL_IDS = ('OpenGVLab/InternVL3_5-8B', 'XiaomiMiMo/MiMo-VL-7B-SFT')
MAPPER_ID = 'Qwen/Qwen3-8B'


def preflight(log, model_id, cache_dir, resolver=None, localizer=None):
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('M4 preflight requires HF_HUB_OFFLINE=1')
    payload = read_json(log)
    if payload.get('schema') != 'M4-revisions-v1':
        raise ValueError('Unknown download log schema')
    entry = payload['models'][model_id]
    revision, files = entry['revision'], entry['files_sha256']
    if not re.fullmatch(r'[0-9a-f]{40}', revision) or 'config.json' not in files:
        raise ValueError('Immutable revision and complete file inventory required')
    if not any(f.endswith(('.safetensors', '.bin')) for f in files):
        raise ValueError('Weight inventory missing')
    if not any('tokenizer' in f or 'vocab' in f for f in files):
        raise ValueError('Tokenizer inventory missing')
    if localizer is None:
        from .common import OFFICIAL
        import sys
        if str(OFFICIAL) not in sys.path:
            sys.path.insert(0, str(OFFICIAL))
        from inference.runner.common import maybe_localize
        localizer = maybe_localize
    resolved_id = localizer(model_id, str(cache_dir))
    # Official maybe_localize gives these directories precedence over HF cache.
    # A shadow directory cannot establish a HF commit identity: fail closed.
    if resolved_id != model_id:
        raise ValueError('Official loader would use a shadow local model directory; revision cannot be established')
    if resolver is None:
        from transformers.utils.hub import cached_file
        resolver = cached_file
    paths = {}
    for filename, expected_hash in sorted(files.items()):
        canonical(filename)
        # No explicit revision here: exactly the official loader's default main
        # resolution, with the same cache and offline environment.
        path = resolver(resolved_id, filename, cache_dir=str(cache_dir), local_files_only=True)
        if not path:
            raise ValueError('Missing cached file: '+filename)
        path = Path(path).absolute()  # do not resolve symlinks into blobs/
        if not any(p.name == revision and p.parent.name == 'snapshots' for p in path.parents):
            raise ValueError('Wrong cached revision: '+filename)
        if sha256(path) != expected_hash:
            raise ValueError('Cached snapshot file hash mismatch: '+filename)
        paths[filename] = str(path)
    config_path = Path(paths['config.json'])
    snapshot = config_path.parent
    actual_files = {str(p.relative_to(snapshot)).replace('\\', '/') for p in snapshot.rglob('*') if p.is_file()}
    if actual_files != set(files):
        raise ValueError('Snapshot file inventory differs from download.log')
    for filename in ('config.json', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json'):
        if filename not in paths:
            continue
        config = read_json(paths[filename])
        for value in config.get('auto_map', {}).values():
            for ref in value if isinstance(value, list) else [value]:
                if ref and '--' in ref:
                    raise ValueError('Cross-repository remote code requires a separate frozen revision; stop')
                if ref and ref.split('.')[0]+'.py' not in files:
                    raise ValueError('Remote code missing from frozen snapshot inventory')
    return dict(model_id=model_id, resolved_id=resolved_id, revision=revision,
                weights_revision=revision, config_code_revision=revision, tokenizer_processor_revision=revision,
                files=paths, log_sha256=sha256(log))


def assert_loaded(wrapper, resolved):
    if wrapper.model_id != resolved['resolved_id']:
        raise ValueError('Loaded wrapper model identity differs from preflight')
    config = wrapper.model.config
    commit = getattr(config, '_commit_hash', None)
    if commit != resolved['revision']:
        # A snapshot path in config is the allowed equivalent. Never accept an
        # unversioned model id or merely infer a commit from refs/main here.
        path = Path(str(getattr(config, '_name_or_path', '')))
        if commit is not None or not any(p.name == resolved['revision'] and p.parent.name == 'snapshots'
                                         for p in (path, *path.parents)):
            raise ValueError('Post-load model.config revision differs from download.log')
    for obj in (getattr(wrapper, 'tokenizer', None), getattr(wrapper, 'processor', None)):
        if obj is None:
            continue
        loaded_hash = getattr(obj, '_commit_hash', None) or (getattr(obj, 'init_kwargs', {}) or {}).get('_commit_hash')
        if loaded_hash is not None and loaded_hash != resolved['revision']:
            raise ValueError('Post-load tokenizer/processor revision differs from download.log')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download-log', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    write_json(a.output, preflight(a.download_log, a.model_id, a.cache_dir))


if __name__ == '__main__':
    main()
