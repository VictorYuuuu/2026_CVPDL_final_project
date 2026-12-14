"""M2 vs step-0 paired deltas with group_id cluster bootstrap on the R5 population defined by the BASELINE
(fake, baseline accepted mapper, GT non-empty; M2 value required present). Usage:
python m2_group_bootstrap.py BASE_per_sample.csv M2_per_sample.csv val.csv OUT.json"""
import csv, json, random, sys
from collections import defaultdict
B = {(r['task'], r['sample_path']): r for r in csv.DictReader(open(sys.argv[1], encoding='utf-8')) if r['modality'] == 'image'}
M = {(r['task'], r['sample_path']): r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8')) if r['modality'] == 'image'}
G = {r['sample_path']: r['group_id'] for r in csv.DictReader(open(sys.argv[3], encoding='utf-8'))}
ok = lambda r: r['validation_status'] in ('valid', 'valid-equivalent')
f = lambda x: None if x in ('', 'None', None) else float(x)
out = {}
for metric in ('Cover', 'CHAIR', 'F0.5'):
    keys = [k for k, b in B.items() if b['label'] == 'fake' and ok(b) and f(b[metric]) is not None]
    missing = [k for k in keys if f(M[k][metric]) is None]
    keys = [k for k in keys if k not in missing]
    groups = defaultdict(list)
    for k in keys:
        groups[G[k[1]]].append(f(M[k][metric]) - f(B[k][metric]))
    gl = list(groups.values()); rng = random.Random(0); ds = []
    for _ in range(10000):
        s = [rng.choice(gl) for _ in gl]; flat = [x for g in s for x in g]; ds.append(sum(flat) / len(flat))
    ds.sort()
    out[metric] = dict(N=len(keys), m2_missing_N=len(missing), groups_N=len(gl),
                       base=sum(f(B[k][metric]) for k in keys) / len(keys), m2=sum(f(M[k][metric]) for k in keys) / len(keys),
                       delta=sum(x for g in gl for x in g) / len(keys), group_ci95=[ds[250], ds[9749]])
json.dump(out, open(sys.argv[4], 'w'), indent=1)
for k, v in out.items(): print(k, v)
