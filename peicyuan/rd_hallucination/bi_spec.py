"""Spec v1 port, attributed to rd_pengyuan/spec_metrics.py.

Source: e9825f8c09713d856485dd6486abe9117321e2fe (Wu Pengyuan).
The seven upstream functions below preserve its arithmetic, unknown-label
handling, paired-real union and ratio-of-sums memorization definition. BI adds
only shared group draws and JSON-safe uncertainty summaries below the port.
Inputs to BI are explicitly projected to the 16 IMAGE_ARTIFACTS categories.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def eligible(Y, fake):
    return np.asarray(fake, bool) & ((np.asarray(Y) == 1).sum(1) > 0)


def _paper(c, yb, beta=0.5):
    hit, npred, ngt = (c & yb).sum(1), c.sum(1), yb.sum(1)
    cover = hit / ngt
    chair = np.where(npred > 0, 1 - hit / np.maximum(npred, 1), 1.0)
    p, b2 = 1 - chair, beta ** 2
    den = b2 * p + cover
    f = np.where(den > 0, (1 + b2) * p * cover / np.where(den > 0, den, 1), 0.0)
    return {"Cover": cover, "CHAIR": chair, "Hal": (chair > 0).astype(float), "F0.5": f}


def spec_items(claim, Y, fake, group, verdict=None):
    claim, Y, fake = np.asarray(claim, bool), np.asarray(Y), np.asarray(fake, bool)
    e = np.flatnonzero(eligible(Y, fake))
    yb, c = Y[e] == 1, claim[e]
    it = {f"A_{k}": (e, v) for k, v in _paper(c, yb).items()}
    npred, fab = c.sum(1), (c & ~yb).sum(1)
    it["fabrication_rate"] = (e, (fab > 0).astype(float))
    it["empty_rate"] = (e, (npred == 0).astype(float))
    it["fabrications_per_fake"] = (e, fab.astype(float))
    n_all = claim.sum(1)
    if verdict is not None:
        v = np.asarray(verdict, bool)
        it.update({f"B_{k}": (e, x) for k, x in _paper(c & v[e][:, None], yb).items()})
        ve = v[e]
        it["miss_rate"] = (e, (~ve).astype(float))
        it["judged_fake_empty"] = (e, (ve & (npred == 0)).astype(float))
        it["judged_fake_fabricated"] = (e, (ve & (fab > 0)).astype(float))
        it["contradiction_rate"] = (np.arange(len(fake)),
                                    ((~v & (n_all > 0)) | (v & (n_all == 0))).astype(float))
        vi = np.flatnonzero(v)
        it["unnamed_fake_verdicts"] = (vi, (n_all[vi] == 0).astype(float))
    r = np.flatnonzero(~fake)
    it["real_halluc_rate"] = (r, (n_all[r] > 0).astype(float))
    it["claims_per_real"] = (r, n_all[r].astype(float))
    rs = {}
    for i in r:
        rs[group[i]] = rs.get(group[i], False) | claim[i]
    p = np.array([i for i in e if group[i] in rs], int)
    hits = np.array([(claim[i] & (Y[i] == 1)).sum() for i in p], float)
    own = np.array([(claim[i] & (Y[i] == 1) & ~rs[group[i]]).sum() for i in p], float)
    ngt = np.array([(Y[i] == 1).sum() for i in p], float)
    it["grounded_cover"] = (p, own / ngt)
    it["memorization_share"] = (p, hits - own, hits)
    return it


def aggregate(items, w=None):
    out = {}
    for k, v in items.items():
        ww = np.ones(len(v[0])) if w is None else np.asarray(w, float)[v[0]]
        num = (ww * v[1]).sum()
        den = (ww * v[2]).sum() if len(v) == 3 else ww.sum()
        out[k] = float(num / den) if den > 0 else float("nan")
    return out


def gip_cells(Y, fake, task, gen, min_n=5):
    Y, f = np.asarray(Y), np.flatnonzero(np.asarray(fake, bool))
    task, gen = np.asarray(task), np.asarray(gen)
    cells = []
    for t, g in sorted(set(zip(task[f], gen[f]))):
        m = f[(task[f] == t) & (gen[f] == g)]
        for k in range(Y.shape[1]):
            if (Y[m, k] == 1).sum() >= min_n and (Y[m, k] == 0).sum() >= min_n:
                cells.append((m, k))
    return cells


def gip(score, Y, cells, w=None):
    score, Y = np.asarray(score, float), np.asarray(Y)
    aucs = []
    for m, k in cells:
        y, ww = Y[m, k], (np.ones(len(m)) if w is None else np.asarray(w, float)[m])
        if ww[y == 1].sum() > 0 and ww[y == 0].sum() > 0:
            aucs.append(roc_auc_score(y, score[m, k], sample_weight=ww))
    return float(np.mean(aucs)) if aucs else float("nan")


def spec_report(claim, score, Y, fake, group, task, gen, verdict=None):
    out = aggregate(spec_items(claim, Y, fake, group, verdict))
    cells = gip_cells(Y, fake, task, gen)
    out["GIP"], out["GIP_cells"] = gip(score, Y, cells), len(cells)
    return out


def group_weights(groups, n=2000, seed=0):
    """One reusable draw matrix for all arms, output metrics and Spec items."""
    if n < 1 or not len(groups):
        raise ValueError('Positive bootstrap count and nonempty groups required')
    names, gi = np.unique(np.asarray(groups, str), return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=n)
    return draws[:, gi].astype(float)


def interval(estimate, values, N, denominator=None):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    ok = estimate is not None and np.isfinite(estimate)
    return dict(estimate=float(estimate) if ok else None,
                ci95=np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None],
                N=int(N), denominator=None if denominator is None else float(denominator),
                reason=None if ok else 'empty eligible population or zero denominator',
                valid_replicates=len(finite), replicates=len(values), seed=0)


def item_bootstrap(items, weights):
    """Weight precomputed items; never reconstruct paired-real unions per draw."""
    return {k: np.array([aggregate({k: item}, w)[k] for w in weights])
            for k, item in items.items()}
