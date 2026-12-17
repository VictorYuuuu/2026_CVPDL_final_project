"""Deterministic stratified response selection and mapper agreement."""
import argparse
import random
from collections import defaultdict
from pathlib import Path
from .common import (MAPPER_DESCRIPTION, crosswalk_identity, identity, index_records, input_records,
                     record_path, read_csv, write_csv, write_json)
from .official import ARTIFACTS
from .validate import ACCEPTABLE, classify


def stratified(rows, n, seed=42, by_label=False):
    indexed = index_records(rows)
    if n < 1 or len(indexed) < n:
        raise ValueError(f'Requested {n} samples from population {len(indexed)}')
    strata = defaultdict(list)
    for key, row in sorted(indexed.items()):
        sample = row['sample']
        label = (sample.get('media_meta') or {}).get('source_label') or sample.get('label')
        if by_label and label not in ('fake', 'real'):
            raise ValueError('Audit stratification requires fake/real labels')
        strata[(key[0], key[1], label if by_label else '')].append(row)
    if n < len(strata):
        raise ValueError('Sample size cannot cover every stratum')
    rng = random.Random(seed)
    for bucket in strata.values():
        rng.shuffle(bucket)
    # Minimum one per nonempty stratum, then proportional largest deficit.
    quotas = {s: 1 for s in strata}
    for _ in range(n - len(strata)):
        candidates = [s for s in strata if quotas[s] < len(strata[s])]
        chosen = max(candidates, key=lambda s: (n * len(strata[s]) / len(rows) - quotas[s], s))
        quotas[chosen] += 1
    selected = [r for s in sorted(strata) for r in strata[s][:quotas[s]]]
    rng.shuffle(selected)
    return selected


def agreement(first, second):
    a, b = index_records(first), index_records(second)
    if not a or set(a) != set(b):
        raise ValueError('Repeatability runs must have identical nonempty identity sets')
    cells, changes, excluded = [], [], []
    response_identical = 0
    for key in sorted(a):
        if record_path(a[key]) != record_path(b[key]):
            raise ValueError(f'Repeatability path/identity mismatch: {key}')
        sa, pa, _ = classify(a[key].get('response'))
        sb, pb, _ = classify(b[key].get('response'))
        response_identical += a[key].get('response') == b[key].get('response')
        if sa not in ACCEPTABLE or sb not in ACCEPTABLE:
            excluded.append(dict(batch=key[0], task=key[1], runner_sample_id=key[2],
                                 sample_path=record_path(a[key]), first_status=sa, second_status=sb))
            continue
        for art in ARTIFACTS:
            cell = dict(batch=key[0], task=key[1], runner_sample_id=key[2], sample_path=record_path(a[key]), artifact=art,
                        first=pa.get(art, False), second=pb.get(art, False),
                        agree=pa.get(art, False) == pb.get(art, False))
            cells.append(cell)
            if not cell['agree']:
                changes.append(cell)
    compared = len(a) - len(excluded)
    return dict(mapper_configuration=MAPPER_DESCRIPTION, N=len(a), N_compared=compared, N_excluded=len(excluded),
                excluded_invalid=excluded, response_identical_N=response_identical,
                artifact_N=len(ARTIFACTS), cells_N=len(cells),
                agreement=sum(c['agree'] for c in cells) / len(cells) if cells else None,
                per_artifact={art: sum(c['agree'] for c in cells if c['artifact'] == art) / compared
                              if compared else None for art in ARTIFACTS},
                disagreements=changes, cells=cells)


def materialize_selection(rows, output, n=100, seed=42, by_label=False):
    """Official mapper-compatible task tree, with immutable selection metadata."""
    selected = stratified(rows, n, seed, by_label)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    plan = []
    for row in selected:
        batch, task, sid = identity(row)
        # Official IDs usually consist of digits or real-<digits>; never allow
        # record-controlled paths to escape the output tree.
        if any(c in task + sid for c in '/\\:') or task in ('.', '..') or sid in ('.', '..'):
            raise ValueError('Unsafe task/sample ID for materialization')
        plan.append((output / batch / task / (sid + '.json'), dict(row, batch=batch)))
    output.mkdir(parents=True)
    for path, row in plan:
        write_json(path, row)
    write_csv(output / 'selection.csv',
              [dict(batch=identity(r)[0], task=identity(r)[1], runner_sample_id=identity(r)[2],
                    sample_path=record_path(r), seed=seed, N=n,
                    stratum_label=r['sample'].get('label', '') if by_label else '') for r in selected],
              ['batch', 'task', 'runner_sample_id', 'sample_path', 'seed', 'N', 'stratum_label'])
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--input', required=True, action='append', help='Repeat BATCH=PATH for each run')
    s.add_argument('--n', type=int, default=100)
    s.add_argument('--seed', type=int, default=42)
    s.add_argument('--by-label', action='store_true')
    s.add_argument('--output', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--first', required=True, action='append', help='Repeat BATCH=PATH for each run')
    c.add_argument('--second', required=True, action='append', help='Repeat BATCH=PATH for each run')
    c.add_argument('--output', required=True)
    c.add_argument('--selection', help='selection.csv from sample; filter first run, require second run to match')
    a = p.parse_args()
    if a.action == 'sample':
        materialize_selection(input_records(a.input), a.output, a.n, a.seed, a.by_label)
    else:
        first, second = input_records(a.first), input_records(a.second)
        if a.selection:
            _, selection = read_csv(a.selection)
            keys = {crosswalk_identity(r) for r in selection}
            if not keys or len(keys) != len(selection):
                raise ValueError('Empty/duplicate selection identities')
            first = [r for r in first if identity(r) in keys]
            if set(index_records(first)) != keys or set(index_records(second)) != keys:
                raise ValueError('Selected identities absent from first run or differ in second run')
            selected_paths = {crosswalk_identity(r): r['sample_path'] for r in selection}
            if any(record_path(r) != selected_paths[identity(r)] for r in first + second):
                raise ValueError('Selected path/identity pairs differ from comparison inputs')
        report = agreement(first, second)
        write_json(a.output, report)
        print({k: v for k, v in report.items() if k not in ('cells', 'disagreements', 'per_artifact')})


if __name__ == '__main__':
    main()
