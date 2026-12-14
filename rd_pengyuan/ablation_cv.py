#!/usr/bin/env python
"""README 第 1 節的消融數字：train＋val 分組五折交叉驗證準確率（只用 train＋val，不碰 test）。

直接沿用 image_eval.py 的資料載入、分類器與折法（StratifiedGroupKFold(5, shuffle, random_state=0)，
依 任務|真假 分層、依 group_id 分組），所以最後一列和 `image_eval.py --mode cv` 的 MQT 相同。

  python ablation_cv.py --route A
"""
import argparse

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import image_eval as E

VARIANTS = {
    "只讀偵測題（第 24 層，R3）": lambda Z: Z["d24"],
    "只讀偵測題（第 30 層）": lambda Z: Z["d30"],
    "多題讀出（偵測題第 30 層＋偽影題第 24 層平均）": lambda Z: np.hstack([Z["d30"], Z["a24"].mean(1)]),
    "多題讀出＋任務類別": E.mqt_x,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", default="A", choices=["A", "B"])
    a = ap.parse_args()
    Z, _ = E.load(a.route, "trainval")
    strat = np.array([f"{t}|{y}" for t, y in zip(Z["task"], Z["y"])])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(strat, strat, Z["grp"]))
    print(f"route {a.route}  n={len(Z['y'])}")
    for name, fx in VARIANTS.items():
        X, s = fx(Z), np.zeros(len(Z["y"]))
        for tr, te in folds:
            s[te] = E.lr(X[tr], Z["y"][tr])(X[te])
        ok = int(((s > 0).astype(int) == Z["y"]).sum())
        print(f"  {name}: {ok / len(s):.4f}（{ok}／{len(s)}）")


if __name__ == "__main__":
    main()
