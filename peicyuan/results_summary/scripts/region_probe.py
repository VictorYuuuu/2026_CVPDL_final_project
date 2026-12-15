"""v2 = v1 + POST-HOC generator controls (prior_gen, within-generator cells), added after seeing v1.
Exploratory: do Qwen hidden states predict WHERE a GT-present artifact is (12 GT regions)?
FIT fakes train, DEV fakes evaluate (groups disjoint). val/test are never opened. C=0.1 fixed, nothing selected.
Items: (fake image, quality artifact present in GT with a region list). Declared before running:
 primary = item-level mean AP over regions and mean within-cell AUROC (artifact x task x region, >=5 pos & >=5 neg);
 prior   = region rate by artifact x task (shrunk to artifact, m=5), no image;
 own     = probe on layer-24 state of that artifact's own question (+ artifact/task one-hot);
 wrong   = same probe but every item uses the 'Unrecognizable Text' question state of the same image
           (if wrong ~= own, the signal is image content such as visible body parts, not the artifact)."""
import ast, csv, glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from rd_hallucination.h_extract import load_features, IMAGE_ARTIFACTS as ART, TASKS
R = ['Back','Background','Cervical Region','Ear','Eyes Region','Lower Limb','Midface','Nasal/Oral Region','Object','Trunk/Torso','Upper Head','Upper Limb']
H, GT, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
mem = H/'membership_full'/'membership.json'
def items(split):
    z, _, _ = load_features(H/f'features_{split}', mem, split)
    fake = {s: i for i, s in enumerate(z['ids']) if z['label'][i] == 1}
    rows = []
    for f in sorted(glob.glob(GT+'/img_*.csv')):
        for r in csv.DictReader(open(f, encoding='utf-8-sig')):
            i = fake.get(r['sample_path'].strip())
            if i is None: continue
            for k, a in enumerate(ART):
                v = (r[a] or '').strip()
                if v.startswith('[') and ast.literal_eval(v):
                    L = ast.literal_eval(v); assert set(L) <= set(R), L
                    rows.append((i, k, [x in L for x in R]))
    i, k = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    oh = np.hstack([np.eye(len(ART))[k], np.array([[t == u for u in TASKS] for t in z['task'][i]], float)])
    wrong = ART.index('Unrecognizable Text')
    return dict(path=z['ids'][i], i=i, k=k, Y=np.array([r[2] for r in rows], int), task=z['task'][i], group=z['group'][i], oh=oh,
                own=z['art_last'][i, k].astype(np.float32), wrong=z['art_last'][i, wrong].astype(np.float32))
tr, te = items('FIT'), items('DEV')
assert not set(tr['group']) & set(te['group'])
def prior():
    P = np.zeros((len(te['i']), len(R)))
    for n, (k, t) in enumerate(zip(te['k'], te['task'])):
        a = tr['k'] == k; pa = (tr['Y'][a].sum(0)+tr['Y'].mean(0)*2)/(a.sum()+2)
        c = a & (tr['task'] == t); P[n] = (tr['Y'][c].sum(0)+5*pa)/(c.sum()+5)
    return P
def probe(key):
    X, Xt = (np.hstack([d[key], d['oh']]) if key else d['oh'] for d in (tr, te))
    s = StandardScaler().fit(X); X, Xt = s.transform(X), s.transform(Xt)
    return np.stack([LogisticRegression(C=.1, max_iter=5000).fit(X, tr['Y'][:, j]).predict_proba(Xt)[:, 1] for j in range(len(R))], 1)
gen = {}
for sp in ('train',): gen.update({r['sample_path']: r['generator'] for r in csv.DictReader(open(sys.argv[4], encoding='utf-8-sig'))})
for d in (tr, te): d['gen'] = np.array([gen[p] for p in d['path']])
def prior_gen():
    P = prior()
    for n, (k, t, g) in enumerate(zip(te['k'], te['task'], te['gen'])):
        c = (tr['k'] == k) & (tr['task'] == t) & (tr['gen'] == g); P[n] = (tr['Y'][c].sum(0)+5*P[n])/(c.sum()+5)
    return P
S = dict(prior=prior(), prior_gen=prior_gen(), own=probe('own'), wrong=probe('wrong'))
Y = te['Y']; varied = np.array([0 < y.sum() < len(R) for y in Y])
per = {m: dict(AP=np.array([average_precision_score(y, p) if v else np.nan for y, p, v in zip(Y, P, varied)]),
               top1=np.array([y[p.argmax()] for y, p in zip(Y, P)], float),
               jaccard=np.array([(y & (p > .5)).sum()/max((y | (p > .5)).sum(), 1) for y, p in zip(Y, P)])) for m, P in S.items()}
cells = [(ix, j, (ART[k], t, R[j])) for k in sorted(set(te['k'])) for t in TASKS for j in range(len(R))
         for ix in [np.flatnonzero((te['k'] == k) & (te['task'] == t))] if Y[ix, j].sum() >= 5 and (1-Y[ix, j]).sum() >= 5]
def stats(w):
    o = {}
    for m, P in S.items():
        for n, v in per[m].items():
            g = ~np.isnan(v); o[m, n] = (w[g]*v[g]).sum()/w[g].sum()
        c = [roc_auc_score(Y[ix, j], P[ix, j], sample_weight=w[ix]) for ix, j, _ in cells if w[ix][Y[ix, j] == 1].sum() and w[ix][Y[ix, j] == 0].sum()]
        o[m, 'cell_AUROC'] = np.mean(c) if c else np.nan
    return o
point = stats(np.ones(len(Y))); G = sorted(set(te['group'])); rng = np.random.default_rng(0); B = []
gi = np.array([G.index(g) for g in te['group']])
for _ in range(2000): B.append(stats(np.bincount(rng.integers(len(G), size=len(G)), minlength=len(G))[gi].astype(float)))
ci = lambda f: [float(x) for x in np.nanpercentile([f(b) for b in B], [2.5, 97.5])]
res = dict(N_train_items=len(tr['i']), N_dev_items=len(Y), dev_images=len(set(te['i'])), dev_groups=len(G), cells=len(cells),
    items_by_artifact={ART[k]: int((te['k'] == k).sum()) for k in sorted(set(te['k']))})
for n in ('AP', 'top1', 'jaccard', 'cell_AUROC'):
    res[n] = {m: [float(point[m, n])]+ci(lambda b: b[m, n]) for m in S}
    for a, c in (('own', 'prior'), ('wrong', 'prior'), ('own', 'wrong'), ('own', 'prior_gen')):
        res[n][f'{a}-{c}'] = [float(point[a, n]-point[c, n])]+ci(lambda b: b[a, n]-b[c, n])
res['cells_detail'] = [dict(cell=list(c), N=len(ix), pos=int(Y[ix, j].sum()), generators=len(set(te['gen'][ix])), **{m: float(roc_auc_score(Y[ix, j], S[m][ix, j])) for m in S}) for ix, j, c in cells]
gc = [(ix, j) for k in sorted(set(te['k'])) for t in TASKS for g in sorted(set(te['gen'])) for j in range(len(R)) for ix in [np.flatnonzero((te['k'] == k) & (te['task'] == t) & (te['gen'] == g))] if Y[ix, j].sum() >= 3 and (1-Y[ix, j]).sum() >= 3]
res['within_generator_min3'] = dict(cells=len(gc), **{m: float(np.mean([roc_auc_score(Y[ix, j], S[m][ix, j]) for ix, j in gc])) if gc else None for m in S})
res['by_artifact_AP'] = {ART[k]: {m: float(np.nanmean(per[m]['AP'][te['k'] == k])) for m in S} for k in sorted(set(te['k'])) if (te['k'] == k).sum() >= 10}
out.mkdir(parents=True, exist_ok=False); (out/'result.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
