"""Strict file IO and canonical identity contracts."""
import csv
import json
from pathlib import Path, PurePosixPath

def resolve_root(package_dir):
    """Find the nearest enclosing checkout with the official benchmark directory."""
    package_dir = Path(package_dir).resolve()
    for ancestor in package_dir.parents:
        if (ancestor / 'TriDF' / '3_Benchmark').is_dir():
            return ancestor
    raise FileNotFoundError(
        f'Cannot locate repository root above package directory {package_dir}: '
        'no ancestor contains TriDF/3_Benchmark'
    )


ROOT = resolve_root(Path(__file__).resolve().parent)
OFFICIAL = ROOT / 'TriDF' / '3_Benchmark'
BATCHES = ('main', 'realvideo')
OFFICIAL_COMMIT = 'f041a19c4b292f83233a72b48e3241b4867c7ad7'
MAPPER_DESCRIPTION = 'mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens'


def batch_of(record):
    sample = record.get('sample') or {}
    meta = sample.get('media_meta') or {}
    values = [v for v in (record.get('batch'), sample.get('batch'), meta.get('source_batch')) if v is not None]
    if any(v not in BATCHES for v in values) or len(set(values)) > 1:
        raise ValueError(f'Invalid/conflicting batch tags: {values}')
    return values[0] if values else 'main'


def crosswalk_identity(row):
    return batch_of(row), str(row['task']), str(row['runner_sample_id'])


def record_path(record):
    sample = record.get('sample') or {}
    return canonical((sample.get('media_meta') or {}).get('source_relative_path') or sample.get('relative_fake_path', ''))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def canonical(path):
    value = str(path).strip().replace('\\', '/')
    parts = PurePosixPath(value).parts
    if not value or value.startswith('/') or ':' in value or '..' in parts:
        raise ValueError(f'Unsafe relative sample path: {value!r}')
    return str(PurePosixPath(value))


def modality(task):
    if task.startswith('img_'):
        return 'image'
    if task.startswith('vid_'):
        return 'video'
    raise ValueError(f'Unsupported visual task: {task}')


def assert_same_sets(**populations):
    """A1: compare canonical identities, reject duplicates as well as differences."""
    reference = None
    for name, values in populations.items():
        values = [(v[0], canonical(v[1])) if isinstance(v, tuple) else ('main', canonical(v)) for v in values]
        if len(values) != len(set(values)):
            raise ValueError(f'{name}: duplicate sample paths')
        current = set(values)
        if reference is None:
            reference = current
        elif reference != current:
            raise ValueError(f'{name}: missing={sorted(reference-current)}, extra={sorted(current-reference)}')


def records(path, batch=None):
    """Read a JSON array/object, JSONL, or official per-sample run tree.

    Aggregate arrays in a directory are ignored to avoid counting summaries twice.
    A directly supplied array file is supported. Malformed files fail closed.
    """
    path = Path(path)
    if path.is_dir():
        result = []
        for file in sorted(path.rglob('*')):
            if file.suffix not in ('.json', '.jsonl') or file.name.startswith('summary__') or file.name.endswith('_input.jsonl'):
                continue
            if file.suffix == '.json':
                payload = json.loads(file.read_text(encoding='utf-8'))
                if isinstance(payload, list):
                    continue
            result.extend(records(file))
        return tag_batch(result, batch)
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
    payload = payload if isinstance(payload, list) else [payload]
    if not all(isinstance(row, dict) for row in payload):
        raise ValueError(f'Non-object record in {path}')
    return tag_batch(payload, batch)


def tag_batch(rows, batch):
    if batch is None:
        return rows
    if batch not in BATCHES:
        raise ValueError(f'Unknown batch: {batch}')
    result = []
    for row in rows:
        tagged = dict(row, batch=batch)
        # Do not silently override an existing explicit tag, including main.
        if 'batch' in row and row['batch'] != batch:
            raise ValueError('Explicit input batch conflicts with record batch')
        batch_of(tagged)
        result.append(tagged)
    return result


def input_spec(value):
    """CLI input is BATCH=PATH; untagged legacy paths mean main."""
    prefix, separator, path = str(value).partition('=')
    if separator and prefix in BATCHES:
        return prefix, Path(path)
    return None, Path(value)


def input_records(inputs):
    inputs = [inputs] if isinstance(inputs, (str, Path)) else inputs
    result = []
    for value in inputs:
        batch, path = input_spec(value)
        result.extend(records(path, batch))
    return result


def identity(record):
    sample = record.get('sample', {})
    meta = sample.get('media_meta') or {}
    task = meta.get('source_sample_task') or sample.get('task')
    sid = meta.get('source_sample_id') or sample.get('sample_id')
    if not task or sid is None:
        raise ValueError('Missing task/sample ID')
    return batch_of(record), str(task), str(sid)


def index_records(rows):
    result = {}
    for row in rows:
        key = identity(row)
        if key in result:
            raise ValueError(f'Duplicate batch/task/sample ID: {key}')
        result[key] = row
    return result
