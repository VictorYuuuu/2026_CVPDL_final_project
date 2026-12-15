"""Independent check (own prior code, no features): why is the region prior's DEV score identical at every training size?"""
import json, sys, numpy as np
from collections import Counter, defaultdict
from rd_hallucination.h_extract import checked, IMAGE_ARTIFACTS as ART
from rd_hallucination.ex_region import gt_index, gt_regions, REGIONS
m = checked(sys.argv[1]); gt = gt_index(sys.argv[2]); items = json.load(open(sys.argv[3], encoding='utf-8'))['items']
def rows(s): return [(r['group_id'], r['task'], a, [x in g for x in REGIONS]) for r in m['sets'][s] if r['label'] == 'fake' for a in ART for st, g in [gt_regions(gt[r['sample_path']][a])] if st == 'scorable']
F = rows('FIT'); gs = np.unique([r[0] for r in F]); print('fit items', len(F), 'groups', len(gs))
def prior(T):
    Y = np.array([r[3] for r in T], float); base = Y.mean(0); P = {}
    for t, a in {(r['task'], r['artifact']) for r in items}:
        A = np.array([r[2] == a for r in T]); C = A & np.array([r[1] == t for r in T])
        pa = (Y[A].sum(0)+2*base)/(A.sum()+2); P[t, a] = ((Y[C].sum(0)+5*pa)/(C.sum()+5), int(C.sum()))
    return P
def pred(P): return {k: frozenset(np.flatnonzero(p > .5)) or frozenset([int(p.argmax())]) for k, (p, n) in P.items()}
def score(S): return np.mean([len(S[r['task'], r['artifact']] & {REGIONS.index(x) for x in r['gt_regions']})/len(S[r['task'], r['artifact']] | {REGIONS.index(x) for x in r['gt_regions']}) for r in items])
full = prior(F); S0 = pred(full); w = Counter((r['task'], r['artifact']) for r in items)
for q in (.02, .05, .1, .25, .5, .75, 1):
    for s in range(3 if q < 1 else 1):
        g = set(np.random.default_rng(100+s).permutation(gs)[:round(q*len(gs))]); S = pred(prior([r for r in F if r[0] in g]))
        print(q, s, f'{score(S):.4f}', 'cells changed', sum(S[k] != S0[k] for k in S0), 'of', len(S0), 'DEV items in them', sum(w[k] for k in S0 if S[k] != S0[k]))
d = defaultdict(Counter)
for r in F: d[r[1], r[2]][tuple(r[3])] += 1
for k in sorted(S0, key=lambda k: -w[k]): print(k, 'DEV', w[k], 'FIT', sum(d[k].values()), 'distinct lists', len(d[k]), 'top share', round(d[k].most_common(1)[0][1]/sum(d[k].values()), 2), 'nearest .5:', round(float(np.abs(full[k][0]-.5).min()), 2))
