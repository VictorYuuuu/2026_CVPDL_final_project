"""R4/R5 paired comparison with strict populations and group plus row intervals.

Also supports recomputing M2 results without changing historical result files.
"""
import argparse
import math
from statistics import mean

from .common import crosswalk_identity, read_csv, write_json
from .m3_common import bootstrap, groups_for, percentile, read_json, sample_index, scoring
from .validate import ACCEPTABLE


def load(path):
    if str(path).endswith('.json'):
        rows = read_json(path)
    else:
        _, rows = read_csv(path)
        for row in rows:
            for name in ('mapped_artifacts', 'gt_artifacts', 'evaluation_artifacts'):
                if name in row:
                    row[name] = read_array(row[name])
            for name in ('Cover', 'CHAIR', 'F0.5', 'detection_correct'):
                value = row.get(name)
                row[name] = (None if value in ('', 'None', 'N/A', None) else
                             1. if value == 'True' else 0. if value == 'False' else float(value))
    return rows


def read_array(value):
    import json
    return json.loads(value)


def compare(baseline, policy, groups_csv, n=10000):
    base, changed = sample_index(baseline), sample_index(policy)
    if set(base) != set(changed):
        raise ValueError('Population assertion: sample identity sets differ')
    for key in base:
        b, p = base[key], changed[key]
        if any(b[f] != p[f] for f in ('sample_path', 'task', 'label', 'gt_status', 'gt_artifacts')):
            raise ValueError('Population assertion: source paths/GT/labels differ')
        if (b['validation_status'] in ACCEPTABLE) != (p['validation_status'] in ACCEPTABLE):
            raise ValueError('Population assertion: baseline acceptance mask changed')
        if scoring(b) != scoring(p):
            raise ValueError('Population assertion: R5 membership changed')
    groups = groups_for(baseline, groups_csv)
    def evaluate(metric, selected):
        pairs = []
        for key in selected:
            x, y = base[key].get(metric), changed[key].get(metric)
            if x is None or y is None:
                raise ValueError('Population assertion: missing paired metric')
            if not math.isfinite(float(x)) or not math.isfinite(float(y)):
                raise ValueError('Nonfinite paired metric')
            pairs.append(dict(key=key, baseline=float(x), policy=float(y), delta=float(y)-float(x)))
        statistic = lambda rows: mean(r['delta'] for r in rows) if rows else None
        return dict(N=len(pairs), baseline=mean(r['baseline'] for r in pairs) if pairs else None,
                    policy=mean(r['policy'] for r in pairs) if pairs else None,
                    group=bootstrap(pairs, statistic, lambda r: groups[r['key']], n, 0, group_universe=groups.values()),
                    row=bootstrap(pairs, statistic, lambda r: r['key'], n, 0))
    def view(keys):
        primary = [k for k in keys if scoring(base[k])]
        e1 = [k for k in primary if base[k]['prediction'] == 'Likely Manipulated']
        # E1 uses the baseline detector-positive population for paired comparison.
        return dict(R5={m: evaluate(m, primary) for m in ('Cover', 'CHAIR', 'F0.5')},
                    E1={m: evaluate(m, e1) for m in ('Cover', 'CHAIR', 'F0.5')},
                    Acc=evaluate('detection_correct', keys),
                    R5_keys=[list(k) for k in primary])
    overall = view(sorted(base))
    chair, cover = overall['R5']['CHAIR']['group'], overall['R5']['Cover']['group']
    success = (chair['ci95'][1] is not None and chair['ci95'][1] < 0
               and cover['estimate'] is not None and cover['estimate'] >= -.02 - 1e-12)
    return dict(population_asserted=True, samples_N=len(base), groups_N=len(set(groups.values())),
                overall=overall, by_task={t: view([k for k in sorted(base) if k[1] == t]) for t in sorted({k[1] for k in base})},
                val_success=success, delta_convention='policy minus baseline',
                official_cal_score='Report separate converter/cal_score outputs; these paired metrics use fixed R5/E1 populations.')


def randomization_report(baseline, target, random_policies, groups_csv):
    """100 fixed-seed policies, evaluated on split-specific matched deletions."""
    if set(random_policies) != set(range(100)):
        raise ValueError('Randomization requires exactly seeds 0..99')
    base, selected = sample_index(baseline), sample_index(target)
    results = []
    for seed, rows in sorted(random_policies.items()):
        policy = sample_index(rows)
        # Reuse the strict population assertion; tiny bootstrap is only a check,
        # never represented as an inferential interval for randomization.
        compare(baseline, rows, groups_csv, n=1)
        if set(policy) != set(selected):
            raise ValueError('Random/target population mismatch')
        for key, b in base.items():
            original = set(b['mapped_artifacts'])
            if not set(policy[key]['mapped_artifacts']) <= original:
                raise ValueError('Random policy added claims')
            if len(policy[key]['mapped_artifacts']) != len(selected[key]['mapped_artifacts']):
                raise ValueError('Random deletion must match target count in every sample')
        scores = {m: mean(policy[k][m] for k in base if scoring(base[k])) for m in ('Cover','CHAIR','F0.5')}
        results.append(dict(seed=seed, **scores))
    return dict(seeds=results, summary={m: dict(mean=mean(r[m] for r in results),
                   randomization_range=[percentile([r[m] for r in results], .025), percentile([r[m] for r in results], .975)])
                   for m in ('Cover','CHAIR','F0.5')}, interpretation='Randomization range; not a bootstrap confidence interval')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'policy', 'groups', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--assert-population', action='store_true', help='Assertion is always enforced, including without this flag')
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--random-policy', action='append', default=[], metavar='SEED=PATH',
                   help='Supply all 100 evaluated per_sample files to report the val randomization range')
    a = p.parse_args()
    base, policy = load(a.baseline), load(a.policy)
    report = compare(base, policy, a.groups, a.bootstrap)
    if a.random_policy:
        random_rows = {}
        for spec in a.random_policy:
            seed, path = spec.split('=', 1)
            seed = int(seed)
            if seed in random_rows:
                raise ValueError('Duplicate random seed')
            random_rows[seed] = load(path)
        report['random_matched'] = randomization_report(base, policy, random_rows, a.groups)
    write_json(a.output, report)


if __name__ == '__main__':
    main()
