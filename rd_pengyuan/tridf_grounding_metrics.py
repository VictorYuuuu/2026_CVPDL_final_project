# TriDF 解釋指標：配對扎根 Cover、真圖幻覺率、GIP（N 張圖、K 個偽影，影像 K=16）
# claim (N,K) bool：模型有沒有說出第 k 個偽影
# score (N,K) float：第 k 個偽影的連續分數（GIP 用；只有文字回答就用 claim）
# Y (N,K) int：偽造圖的偽影標註 1/0（真圖那幾列不會用到）
# fake (N,) bool；group (N,)：組別，偽造圖和它的真圖來源同組；task、gen (N,)：任務、生成器
import numpy as np
from sklearn.metrics import roc_auc_score


def grounded_cover(claim, Y, fake, group):
    """偽造圖說了、同組真圖都沒說、且標註有的偽影數 / 標註有的偽影數；只算有配對真圖的偽造圖"""
    claim, fake = np.asarray(claim, bool), np.asarray(fake, bool)
    real_said = {}
    for i in np.flatnonzero(~fake):
        real_said[group[i]] = real_said.get(group[i], False) | claim[i]
    v = [(claim[i] & ~real_said[group[i]] & (Y[i] == 1)).sum() / (Y[i] == 1).sum()
         for i in np.flatnonzero(fake) if group[i] in real_said and (Y[i] == 1).any()]
    return float(np.mean(v)), len(v)  # 值、有配對的偽造圖數


def real_halluc_rate(claim, fake):
    """真圖上說出任何偽影的比例（越低越好）"""
    claim, fake = np.asarray(claim, bool), np.asarray(fake, bool)
    return float(claim[~fake].any(1).mean())


def gip(score, Y, fake, task, gen, min_n=5):
    """同任務、同生成器、同一偽影的偽造圖之間，標註有/無的 AUROC 各格平均；有、無各至少 min_n 張的格才算"""
    f = np.flatnonzero(np.asarray(fake, bool))
    task, gen = np.asarray(task), np.asarray(gen)
    aucs = []
    for t, g in set(zip(task[f], gen[f])):
        m = f[(task[f] == t) & (gen[f] == g)]
        for k in range(Y.shape[1]):
            y = Y[m, k]
            if (y == 1).sum() >= min_n and (y == 0).sum() >= min_n:
                aucs.append(roc_auc_score(y, score[m, k]))
    return float(np.mean(aucs)), len(aucs)  # 值、用到的格數
