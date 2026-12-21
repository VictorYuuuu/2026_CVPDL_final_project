#!/usr/bin/env python
"""各層掃描：train＋val 分組五折交叉驗證準確率（只用 train＋val，不碰 test）。

這是方法凍結、test 評估完成之後才做的事後分析，只用來說明不同層的影響，沒有拿來選層；
正式方法仍是偵測題第 30 層＋偽影題第 24 層（`ablation_cv.py`、`image_eval.py --mode cv`）。
分類器與折法和 ablation_cv.py 相同：StratifiedGroupKFold(5, shuffle, random_state=0)，
依 任務|真假 分層、依 group_id 分組；標準化＋邏輯迴歸 C=0.1。

  python layer_sweep_cv.py --route A --out runs/layer_sweep_cv_A.json     # 只用 CPU，約 2 分鐘

輸出的列：
  qwen_zero_shot     Qwen 偵測題的答案機率直接讀出（不訓練）
  task_onehot_only   只用任務類別，不看影像
  det_L*             只讀偵測題的第 L 層
  art_L*             16 個偽影題第 L 層的平均
  det+art_L*         兩者合併
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import image_eval as E


def load(route):
    """和 image_eval.load 相同的 train＋val 樣本，但保留抽取時存下的每一層。"""
    det = pd.read_csv(E.LAB_DET)
    det = det[det.sample_path.str.startswith("img") & det.split.isin(E.SPLITS["trainval"])]
    keep = set(det.sample_path)
    if route == "B":
        m = pd.read_csv(E.MANIFEST, dtype=str)
        keep -= set(m.loc[m.excluded == "1", "sample_path"])
    P, layers = collections.defaultdict(list), None
    for f in sorted((E.H / f"runs/hidden/bf16_{route}").glob("img_*.npz")):
        z = np.load(f, allow_pickle=False)
        mk = np.array([r in keep for r in z["rel"]])
        if not mk.any():
            continue
        layers, al = z["layers"].tolist(), z["art_last"][mk]
        P["rel"].append(z["rel"][mk])
        P["det_lp"].append(z["det_lp"][mk])
        P["det"].append(z["det_last"][mk].astype(np.float32))
        P["art"].append(np.stack([al[:, :, j].astype(np.float32).mean(1) for j in range(len(layers))], 1))
    Z = {k: np.concatenate(v) for k, v in P.items()}
    assert len(set(Z["rel"])) == len(Z["rel"]) == len(keep), (len(Z["rel"]), len(keep))
    d = det.set_index("sample_path").loc[Z["rel"]]
    Z["y"], Z["task"], Z["grp"] = d.label.to_numpy().astype(int), d.task.to_numpy(), d.group_id.to_numpy()
    return Z, layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="A", choices=["A", "B"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Z, layers = load(a.route)
    y, n = Z["y"], len(Z["y"])
    strat = np.array([f"{t}|{v}" for t, v in zip(Z["task"], y)])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(strat, strat, Z["grp"]))
    onehot = (Z["task"][:, None] == np.array(E.TASKS)[None, :]).astype(np.float32)

    def row(s):
        ok = int(((s > 0).astype(int) == y).sum())
        return {"acc": ok / n, "n_correct": ok}

    def cv(X):
        s = np.zeros(n)
        for tr, te in folds:
            s[te] = E.lr(X[tr], y[tr])(X[te])
        return row(s)

    rows = {"qwen_zero_shot": row(Z["det_lp"][:, 1] - Z["det_lp"][:, 0]), "task_onehot_only": cv(onehot)}
    for i, L in enumerate(layers):
        d, m = Z["det"][:, i], Z["art"][:, i]
        rows[f"det_L{L}"], rows[f"art_L{L}"], rows[f"det+art_L{L}"] = cv(d), cv(m), cv(np.hstack([d, m]))
    out = {"note": "post-hoc, train+val grouped 5-fold CV; not used for selecting layers",
           "route": a.route, "n": n, "layers": layers, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, v in rows.items():
        print(f"  {k}: {v['acc']:.4f}（{v['n_correct']}／{n}）")


if __name__ == "__main__":
    main()
