"""CPU-only M3 contracts, fixed scoring population, and cluster resampling."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

from .common import canonical, crosswalk_identity, read_csv
from .metrics import sample_scores
from .validate import ACCEPTABLE


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def new_output(path):
    path = Path(path).resolve()
    if any(p.name.lower() in ('tridf', 'baseline_data') for p in (path, *path.parents)):
        raise ValueError('Output inside TriDF or baseline_data is forbidden')
    if path.exists():
        raise FileExistsError(f'Use a new output directory: {path}')
    return path


def sample_index(samples):
    result = {}
    paths = set()
    for sample in samples:
        key = crosswalk_identity(sample)
        path = canonical(sample['sample_path'])
        if key in result or (key[0], path) in paths:
            raise ValueError('Duplicate sample identity/path')
        if len(sample['mapped_artifacts']) != len(set(sample['mapped_artifacts'])):
            raise ValueError('Duplicate sample artifacts')
        result[key] = sample
        paths.add((key[0], path))
    return result


def scoring(sample):
    """R5 membership is determined exclusively from the baseline."""
    return (sample['label'] == 'fake' and sample['validation_status'] in ACCEPTABLE
            and sample['gt_status'] == 'matched' and bool(sample['gt_artifacts']))


def groups_for(samples, csv):
    _, rows = read_csv(csv)
    lookup = {}
    for row in rows:
        path = canonical(row['sample_path'])
        if path in lookup or not row.get('group_id', '').strip():
            raise ValueError('Duplicate split path or empty group_id')
        lookup[path] = row
    result = {}
    for key, sample in sample_index(samples).items():
        row = lookup.get(canonical(sample['sample_path']))
        if row is None or any(row[f] != sample[f] for f in ('task', 'label')):
            raise ValueError(f'Split path/task/label mismatch: {key}')
        result[key] = row['group_id']
    return result


def resample_clusters(rows, group, rng, group_universe=None):
    clusters = defaultdict(list)
    for row in rows:
        clusters[group(row)].append(row)
    keys = sorted(set(group_universe) if group_universe is not None else clusters)
    if not set(clusters) <= set(keys):
        raise ValueError('Rows outside bootstrap group universe')
    return [row for _ in keys for row in clusters[rng.choice(keys)]] if keys else []


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * p
    lo = int(pos)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (pos - lo)


def bootstrap(rows, statistic, group, n=2000, seed=42, group_universe=None):
    if n < 1:
        raise ValueError('bootstrap repetitions must be positive')
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        value = statistic(resample_clusters(rows, group, rng, group_universe))
        if value is not None:
            if not math.isfinite(value):
                raise ValueError('Nonfinite bootstrap statistic')
            values.append(value)
    return dict(estimate=statistic(rows), ci95=[percentile(values, .025), percentile(values, .975)],
                valid_replicates=len(values), replicates=n,
                groups_N=len(set(group_universe)) if group_universe is not None else len({group(r) for r in rows}),
                represented_groups_N=len({group(r) for r in rows}), seed=seed)


def policy_scores(samples, kept):
    rows = []
    for key, sample in sample_index(samples).items():
        if not scoring(sample):
            continue
        predicted = set(kept[key]) & set(sample['evaluation_artifacts'])
        scores = sample_scores(predicted, sample['gt_artifacts'], sample['prediction'] == 'Likely Authentic')
        rows.append(dict(key=key, **scores))
    return rows


def macro(rows):
    return {m: mean(r[m] for r in rows) if rows else None for m in ('Cover', 'CHAIR', 'F0.5')}
