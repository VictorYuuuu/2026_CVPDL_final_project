"""Paired comparison: step-0 greedy baseline vs M2 aggregate, on the same image population.

Usage: python m2_compare.py BASE_per_sample.csv M2_per_sample.csv OUT.json
Matches rows by (task, sample_path). Image rows only. Paired bootstrap (10,000 resamples, seed 0)
over samples for: Acc (all), Acc real, Acc fake, and macro Cover / CHAIR / F0.5 over fake rows
whose metric value is present in both runs.
"""
import csv, json, random, sys
from collections import defaultdict


def load(path):
    with open(path, encoding='utf-8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['modality'] == 'image']
    return {(r['task'], r['sample_path']): r for r in rows}


def num(x):
    if x in (None, '', 'None', 'nan'):
        return None
    if x in ('True', 'False'):
        return 1.0 if x == 'True' else 0.0
    return float(x)


def boot(pairs, n=10000, seed=0):
    """pairs: list of (base, m2). Returns mean base, mean m2, delta, 95% CI of delta, P(delta<=0)."""
    if not pairs:
        return None
    rng = random.Random(seed)
    k = len(pairs)
    d = [m - b for b, m in pairs]
    obs = sum(d) / k
    ds = []
    for _ in range(n):
        s = sum(d[rng.randrange(k)] for _ in range(k)) / k
        ds.append(s)
    ds.sort()
    return dict(N=k, base=sum(b for b, _ in pairs) / k, m2=sum(m for _, m in pairs) / k, delta=obs,
                ci95=[ds[int(0.025 * n)], ds[int(0.975 * n) - 1]],
                frac_boot_le0=sum(1 for x in ds if x <= 0) / n, frac_boot_ge0=sum(1 for x in ds if x >= 0) / n)


def main(base_path, m2_path, out_path):
    B, M = load(base_path), load(m2_path)
    keys = sorted(set(B) & set(M))
    res = dict(base=base_path, m2=m2_path, N_base=len(B), N_m2=len(M), N_matched=len(keys),
               only_base=sorted(map(list, set(B) - set(M)))[:20], only_m2=sorted(map(list, set(M) - set(B)))[:20])

    def pairs(metric, filt):
        out = []
        for k in keys:
            b, m = B[k], M[k]
            if not filt(b):
                continue
            x, y = num(b.get(metric)), num(m.get(metric))
            if x is None or y is None:
                continue
            out.append((x, y))
        return out

    groups = {'all': lambda r: True, 'real': lambda r: r['label'] == 'real', 'fake': lambda r: r['label'] == 'fake'}
    res['overall'] = {}
    for g, f in groups.items():
        res['overall'][f'Acc_{g}'] = boot(pairs('detection_correct', f))
    for metric in ('Cover', 'CHAIR', 'Hal', 'F0.5'):
        res['overall'][metric + '_fake'] = boot(pairs(metric, groups['fake']))
    tasks = sorted({k[0] for k in keys})
    res['by_task'] = {}
    for t in tasks:
        ft = lambda r, t=t: r['task'] == t
        d = {'Acc_all': boot(pairs('detection_correct', ft))}
        for lab in ('real', 'fake'):
            d[f'Acc_{lab}'] = boot(pairs('detection_correct', lambda r, t=t, lab=lab: r['task'] == t and r['label'] == lab))
        for metric in ('Cover', 'CHAIR', 'F0.5'):
            d[metric + '_fake'] = boot(pairs(metric, lambda r, t=t: r['task'] == t and r['label'] == 'fake'), n=2000)
        res['by_task'][t] = d
    # verdict transition table
    trans = defaultdict(int)
    for k in keys:
        trans[f"{B[k]['label']}: base {'ok' if num(B[k]['detection_correct']) else 'wrong'} -> m2 {'ok' if num(M[k]['detection_correct']) else 'wrong'}"] += 1
    res['transitions'] = dict(sorted(trans.items()))
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ('N_base', 'N_m2', 'N_matched', 'overall', 'transitions')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
