"""Exploratory, DEV only (val/test never opened). Declared before running, nothing selected on the result:
Q1 combination. stack (PRIMARY) = pooled LR on [logit prior, logit head], weights learned from 5-fold group out-of-fold
   predictions inside the training images only; avg = plain mean of the two logits (nothing fitted). Both vs the no-image prior.
Q2 was holding DEV out the reason? 'back' = 10 group folds of DEV, each predicted by a model trained on FIT + the other 9 folds;
   'curve' = 25/50/75% of FIT groups, 3 seeds. Same DEV images scored everywhere.
Region task: 253 EX items, Jaccard, p>.5 with argmax fallback. Category task: DEV fakes with nonempty GT (16 image artifacts),
   mean F0.5 of list (p>.5) given MQT verdict fake, else empty list; also verdict accuracy. Head recipes unchanged (C=.1)."""
import csv, json, sys, os
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from rd_hallucination.h_extract import load_features, IMAGE_ARTIFACTS as ART, TASKS
from rd_hallucination.h_icb import lr
from rd_hallucination.bi_analyze import mqt_x
from rd_hallucination.ex_region import gt_index, gt_regions, REGIONS
from rd_hallucination.metrics import sample_scores
from rd_hallucination import official
from inference.cal_score import parse_bool_truth
H, GTR, EXI, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
mem = H/'membership_full'/'membership.json'
zs = [load_features(H/f'features_{s}', mem, s)[0] for s in ('FIT', 'DEV')]
z = {k: np.concatenate([a[k] for a in zs]) for k in ('ids', 'task', 'group', 'label', 'art_last', 'det_last')}
nF = len(zs[0]['ids']); N = len(z['ids']); FIT, DEV = np.arange(nF), np.arange(nF, N)
assert not set(z['group'][FIT]) & set(z['group'][DEV])
XA = z['art_last'].astype(np.float32); XM = mqt_x(z); fake = z['label'] == 1; grp = z['group'].astype(str)
T1 = np.array([[t == u for u in TASKS] for t in z['task']], np.float32)
gt = gt_index(GTR); YC = np.zeros((N, 16), int); it = []
for i in np.flatnonzero(fake):
    row = gt[str(z['ids'][i])]
    for k, a in enumerate(ART):
        YC[i, k] = int(parse_bool_truth(row[a])); st, reg = gt_regions(row[a])
        if st == 'scorable': it.append((i, k, [r in reg for r in REGIONS]))
I = np.array([x[0] for x in it]); K = np.array([x[1] for x in it]); YR = np.array([x[2] for x in it], int)
XR = np.hstack([XA[I, K], np.eye(16, dtype=np.float32)[K], T1[I]])
want = {(r['sample_path'], r['artifact']) for r in json.load(open(EXI, encoding='utf-8'))['items']}
ev = np.array([(str(z['ids'][i]), ART[k]) in want for i, k in zip(I, K)]); assert ev.sum() == len(want) == 253
lg = lambda p: np.log(np.clip(p, 1e-3, 1-1e-3)/(1-np.clip(p, 1e-3, 1-1e-3)))
def region(tr, te):
    a, b = np.isin(I, tr), np.flatnonzero(np.isin(I, te)); P = np.zeros((len(b), 12))
    for n, j in enumerate(b):
        c = a & (K == K[j]); pa = (YR[c].sum(0)+2*YR[a].mean(0))/(c.sum()+2)
        c &= z['task'][I] == z['task'][I[j]]; P[n] = (YR[c].sum(0)+5*pa)/(c.sum()+5)
    hd = np.stack([lr(XR[a], YR[a, r]).decision_function(XR[b]) if 0 < YR[a, r].sum() < a.sum() else np.full(len(b), -9.) for r in range(12)], 1)
    return b, lg(P), hd
def category(tr, te):
    f = tr[fake[tr]]; pc = (YC[f].sum(0)+1)/(len(f)+2)
    P = np.array([(YC[g].sum(0)+5*pc)/(len(g)+5) for i in te for g in [f[z['task'][f] == z['task'][i]]]])
    hd = lr(XA[tr].reshape(-1, XA.shape[-1]), YC[tr].ravel()).decision_function(XA[te].reshape(-1, XA.shape[-1])).reshape(-1, 16)
    top = np.array([np.isin(np.arange(16), np.argsort(-YC[f[z['task'][f] == z['task'][i]]].sum(0), kind='stable')[:5]) for i in te])
    return P_l(P), hd, lr(XM[tr], z['label'][tr]).decision_function(XM[te]), top
P_l = lg
def stackfit(p, h, y): return LogisticRegression(C=1e3, max_iter=5000).fit(np.stack([p.ravel(), h.ravel()], 1), y.ravel())
def ap(m, p, h): return m.decision_function(np.stack([p.ravel(), h.ravel()], 1)).reshape(p.shape)
def job(name, tr, te, stack):
    b, rp, rh = region(tr, te); cp, ch, mq, top = category(tr, te)
    o = dict(name=name, te=te, b=b, R=dict(prior=rp, head=rh, avg=(rp+rh)/2), C=dict(prior=cp, head=ch, avg=(cp+ch)/2, top5=np.where(top, 1., -1.)), mq=mq)
    if stack:
        A, B = [], []
        for u, v in GroupKFold(5).split(tr, groups=grp[tr]):
            b2, p, h = region(tr[u], tr[v]); A.append((p, h, YR[b2])); w = tr[v][fake[tr[v]]]
            p, h, _, _ = category(tr[u], w); B.append((p, h, YC[w]))
        mr, mc = (stackfit(*[np.concatenate(x) for x in zip(*Q)]) for Q in (A, B))
        o['R']['stack'], o['C']['stack'] = ap(mr, rp, rh), ap(mc, cp, ch)
        o['w'] = dict(region=mr.coef_[0].tolist()+mr.intercept_.tolist(), category=mc.coef_[0].tolist()+mc.intercept_.tolist())
    return o
jobs = [('FIT', FIT, DEV, True)]
ug = np.unique(grp[DEV]); np.random.default_rng(0).shuffle(ug)
for f in range(10):
    m = np.isin(grp[DEV], ug[f::10]); jobs.append(('back', np.concatenate([FIT, DEV[~m]]), DEV[m], True))
uf = np.unique(grp[FIT])
for q in (.25, .5, .75):
    for s in range(3):
        g = np.random.default_rng(100+s).permutation(uf)[:round(q*len(uf))]; jobs.append((f'curve{int(q*100)}_s{s}', FIT[np.isin(grp[FIT], g)], DEV, False))
res = Parallel(n_jobs=8, verbose=5)(delayed(job)(*j) for j in jobs)
evi = np.flatnonzero(ev); cf = DEV[fake[DEV] & (YC[DEV].sum(1) > 0)]; S = {}
def jac(s, y):
    p = s > 0
    if not p.any(): p = np.arange(12) == s.argmax()
    return (p & (y == 1)).sum()/(p | (y == 1)).sum()
W = {}
for name in dict.fromkeys(r['name'] for r in res):
    rr = [r for r in res if r['name'] == name]
    for m in rr[0]['R']:
        full = {j: s for r in rr for j, s in zip(r['b'], r['R'][m])}; S[name, 'region', m] = np.array([jac(full[j], YR[j]) for j in evi])
    mq = {i: q for r in rr for i, q in zip(r['te'], r['mq'])}; S[name, 'acc', 'MQT'] = np.array([(mq[i] > 0) == fake[i] for i in DEV], float)
    for m in rr[0]['C']:
        full = {i: s for r in rr for i, s in zip(r['te'], r['C'][m])}
        S[name, 'category', m] = np.array([sample_scores(set(np.flatnonzero(full[i] > 0)) if mq[i] > 0 else set(), set(np.flatnonzero(YC[i])))['F0.5'] for i in cf])
    if 'w' in rr[0]: W[name] = [r['w'] for r in rr]
G = {'region': grp[I[evi]], 'category': grp[cf], 'acc': grp[DEV]}; G = {k: np.unique(v, return_inverse=True)[1] for k, v in G.items()}
def ci(v, t, n=2000):
    g = G[t]; n_g = g.max()+1; D = np.random.default_rng(0).integers(n_g, size=(n, n_g)); w = np.stack([np.bincount(d, minlength=n_g)[g] for d in D])
    return [float(v.mean())]+[float(x) for x in np.percentile(w@v/w.sum(1), [2.5, 97.5])]
rep = dict(train_images={n: int(np.mean([len(j[1]) for j in jobs if j[0] == n])) for n in dict.fromkeys(j[0] for j in jobs)},
    N=dict(region=len(evi), category=len(cf), acc=len(DEV)), weights=W, score={'|'.join(k): ci(v, k[1]) for k, v in S.items()}, diff={})
for s in ('FIT', 'back'):
    for t in ('region', 'category'):
        for a, b in (('head', 'prior'), ('avg', 'prior'), ('stack', 'prior'), ('stack', 'head'))+((('stack', 'top5'), ('head', 'top5')) if t == 'category' else ()):
            rep['diff'][f'{s}|{t}|{a}-{b}'] = ci(S[s, t, a]-S[s, t, b], t)
for (n, t, m) in S:
    if n == 'back': rep['diff'][f'back-FIT|{t}|{m}'] = ci(S['back', t, m]-S['FIT', t, m], t)
OUT.mkdir(parents=True, exist_ok=False); (OUT/'result.json').write_text(json.dumps(rep, indent=1)); 
for k in ('train_images', 'N', 'weights'): print(k, rep[k])
for k in ('score', 'diff'):
    for n, v in rep[k].items(): print(k, n, *[f'{x:.3f}' for x in v])
print('DONE')
