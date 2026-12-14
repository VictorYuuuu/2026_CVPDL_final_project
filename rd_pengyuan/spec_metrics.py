"""TriDF 可解釋性 Spec v1 指標（吳朋員，2026-12-14）。

符號：N 張圖、K 個偽影（影像 K=16）。
  claim   (N,K) bool   回答者說出的偽影清單
  score   (N,K) float  每個偽影的連續分數（GIP 用；只有文字回答時用 claim.astype(float)）
  Y       (N,K) int    偽造圖的偽影標註 1/0；真圖那幾列不使用
  fake    (N,)  bool   是否為偽造圖
  group   (N,)         組別：偽造圖和它的真圖來源同組
  task, gen (N,)       任務、生成器
  verdict (N,)  bool   回答者判定為偽造（Type-B）；None 表示 Type-A（已告知是偽造）
  w       (N,)  float  樣本權重（分組 bootstrap 用；預設全 1）

論文指標照官方 cal_score.py：只算 |Y|>0 的偽造圖；沒說任何偽影 CHAIR=1；Type-B 判成真 CHAIR=1。
Type-B 時本 Spec 規定：判成真就不列偽影（清單為空）。
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def eligible(Y, fake):
    """論文指標的分母：至少有一個標註偽影的偽造圖。"""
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
    """逐張的量。回傳 {名稱: (索引, 值)} 或 {名稱: (索引, 分子, 分母)}；aggregate() 取（加權）平均。"""
    claim, Y, fake = np.asarray(claim, bool), np.asarray(Y), np.asarray(fake, bool)
    e = np.flatnonzero(eligible(Y, fake))
    yb, c = Y[e] == 1, claim[e]
    it = {f"A_{k}": (e, v) for k, v in _paper(c, yb).items()}            # 論文指標，Type-A
    npred, fab = c.sum(1), (c & ~yb).sum(1)
    it["fabrication_rate"] = (e, (fab > 0).astype(float))                  # 捏造率：說出標註沒有的偽影
    it["empty_rate"] = (e, (npred == 0).astype(float))                     # 空答率：一個偽影都沒說
    it["fabrications_per_fake"] = (e, fab.astype(float))                   # 每張偽造圖捏造幾種
    n_all = claim.sum(1)
    if verdict is not None:
        v = np.asarray(verdict, bool)
        it.update({f"B_{k}": (e, x) for k, x in _paper(c & v[e][:, None], yb).items()})   # 論文指標，Type-B
        ve = v[e]
        it["miss_rate"] = (e, (~ve).astype(float))                         # 漏判率：偽造判成真
        it["judged_fake_empty"] = (e, (ve & (npred == 0)).astype(float))   # 判偽但說不出偽影
        it["judged_fake_fabricated"] = (e, (ve & (fab > 0)).astype(float)) # 判偽且有捏造
        it["contradiction_rate"] = (np.arange(len(fake)),                  # 判真卻列偽影，或判偽卻說不出
                                    ((~v & (n_all > 0)) | (v & (n_all == 0))).astype(float))
        vi = np.flatnonzero(v)
        it["unnamed_fake_verdicts"] = (vi, (n_all[vi] == 0).astype(float))
    r = np.flatnonzero(~fake)
    it["real_halluc_rate"] = (r, (n_all[r] > 0).astype(float))            # 真圖幻覺率
    it["claims_per_real"] = (r, n_all[r].astype(float))                    # 每張真圖宣稱幾種
    rs = {}                                                                # 每組真圖說過的偽影（聯集）
    for i in r:
        rs[group[i]] = rs.get(group[i], False) | claim[i]
    p = np.array([i for i in e if group[i] in rs], int)                    # 有配對真圖的偽造圖
    hits = np.array([(claim[i] & (Y[i] == 1)).sum() for i in p], float)
    own = np.array([(claim[i] & (Y[i] == 1) & ~rs[group[i]]).sum() for i in p], float)
    ngt = np.array([(Y[i] == 1).sum() for i in p], float)
    it["grounded_cover"] = (p, own / ngt)                                  # 配對扎根 Cover
    it["memorization_share"] = (p, hits - own, hits)                       # 背答案比例：說中的偽影裡同組真圖也說了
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
    """GIP 用的格子：同任務 × 同生成器 × 同一偽影，偽造圖中有、無標註各至少 min_n 張。"""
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
    """GIP：各格內「有／無該偽影」的 AUROC 平均。不看圖的回答（分數與影像無關）保證 0.5。"""
    score, Y = np.asarray(score, float), np.asarray(Y)
    aucs = []
    for m, k in cells:
        y, ww = Y[m, k], (np.ones(len(m)) if w is None else np.asarray(w, float)[m])
        if ww[y == 1].sum() > 0 and ww[y == 0].sum() > 0:
            aucs.append(roc_auc_score(y, score[m, k], sample_weight=ww))
    return float(np.mean(aucs)) if aucs else float("nan")


def spec_report(claim, score, Y, fake, group, task, gen, verdict=None):
    """一次算完所有指標（點估計）。"""
    out = aggregate(spec_items(claim, Y, fake, group, verdict))
    cells = gip_cells(Y, fake, task, gen)
    out["GIP"], out["GIP_cells"] = gip(score, Y, cells), len(cells)
    return out
