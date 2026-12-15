#!/usr/bin/env python
"""影片／音訊：多題讀出＋任務類別（吳朋員）與可解釋性 Spec v1 評估。

  python av_eval.py --modality video --mode cv --out runs/video_cv.json
        # train+val 分組五折：在候選層中選一層（依多題讀出＋任務類別的準確率），並算開發數字
  python av_eval.py --modality video --mode final --layer 24 --protocol <日期附註> --out runs/video_final.json
        # train+val 訓練、test_id 與 test_ood 評估；只能跑一次

特徵由 extract_av.py 產生：$TRIDF_HOME/runs/hidden/{vid,aud}_bf16/<task>.npz
訓練與評估方法和影像相同（image_eval.py 的 LR、bootstrap、Spec 評估），只差：
  - 偽影標註取自官方 2_GT_Final/<task>.csv，用官方 cal_score.parse_bool_truth 判定（影片的值可能是區域清單）
  - 任務類別換成該模態的任務；同一層同時用於偵測題與偽影題
  - 影片：官方清單中的靜態圖（jpg／png）由 extract_av.py --only-still 另外抽成 <task>.still.npz，這裡填回主檔；
    主要結果用完整官方清單，另列「只看影片」（排除靜態圖）的結果，模型相同、只是評估的樣本不同
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_eval as E  # noqa: E402  共用 lr、paired AUROC、分組 bootstrap、evaluate（Spec v1）

H = E.H
GT = H / "TriDF/2_GT_Final"
sys.path.insert(0, str(H / "TriDF/3_Benchmark"))
from inference.cal_score import parse_bool_truth  # noqa: E402  官方評分器的標註判定
SAMPLES = H / "splits/v1/samples.csv"
MOD = {"video": dict(tag="vid_bf16", prefix="vid_", cand=[18, 24, 30]),    # v1.3 §5：第 18、24、30 層
       "audio": dict(tag="aud_bf16", prefix="aud_", cand=[14, 19, 23])}    # v1.3 §5：相對深度 50%、67%、83%（共 28 層）
STILL = (".jpg", ".jpeg", ".png")


def is_still(rel):
    return Path(str(rel)).suffix.lower() in STILL


def merge_still(z, fs):
    """把 extract_av.py --only-still 的靜態圖特徵填回主檔（主檔裡這些列是失敗列：主流程讀不了單張圖）。"""
    if not fs.exists():
        return 0
    s = np.load(fs, allow_pickle=False)
    assert s["layers"].tolist() == z["layers"].tolist() and s["artifacts"].tolist() == z["artifacts"].tolist(), fs
    pos = {r: i for i, r in enumerate(z["rel"].tolist())}
    for j, r in enumerate(s["rel"].tolist()):
        i = pos[r]
        assert is_still(r) and not z["ok"][i], r
        for k in ("det_lp", "art_lp", "det_last", "art_last", "ok"):
            z[k][i] = s[k][j]
    return len(s["rel"])


def load(modality, which, layers):
    cfg = MOD[modality]
    S = pd.read_csv(SAMPLES)
    S = S[S.sample_path.str.startswith(cfg["prefix"]) & ((S.label == "fake") | (S.eval_real == 1))
          & S.split.isin(E.SPLITS[which])].set_index("sample_path")
    P, arts, tasks = {}, None, []
    for f in sorted((H / "runs/hidden" / cfg["tag"]).glob(cfg["prefix"] + "*.npz")):
        if ".limit" in f.name or ".part" in f.name or ".still" in f.name:
            continue
        z = dict(np.load(f, allow_pickle=False))
        merge_still(z, f.with_name(f.stem + ".still.npz"))
        tasks.append(f.stem)
        inS, ok = np.isin(z["rel"], S.index), z["ok"].astype(bool)   # 官方 Type-B 樣本 ∩ 該切分
        m = inS & ok
        L, a = z["layers"].tolist(), z["artifacts"].tolist()
        assert arts is None or arts == a
        arts = a
        blk = {"rel": z["rel"][m], "det_lp": z["det_lp"][m], "art_lp": z["art_lp"][m]}
        for l in layers:
            blk[f"d{l}"] = z["det_last"][m][:, L.index(l)].astype(np.float32)
            blk[f"a{l}"] = z["art_last"][m][:, :, L.index(l)].astype(np.float32)
        blk["n_fail"] = np.array([int((inS & ~ok).sum())])
        blk["all_rel"] = z["rel"]
        for k, v in blk.items():
            P.setdefault(k, []).append(v)
    Z = {k: np.concatenate(v) for k, v in P.items()}
    n_fail, all_rel = int(Z.pop("n_fail").sum()), set(Z.pop("all_rel"))
    assert len(set(Z["rel"])) == len(Z["rel"])
    not_official = len(set(S.index) - all_rel)   # 切分表有、但不在官方 Type-B 清單（影片：568 個真實影片）
    d = S.loc[Z["rel"]]
    Z["y"] = (d.label == "fake").to_numpy().astype(int)
    Z["task"], Z["grp"], Z["gen"] = d.task.to_numpy(), d.group_id.to_numpy(), d.generator.to_numpy()
    Z["still"] = np.array([is_still(r) for r in Z["rel"]], bool)
    A = {}
    for t in tasks:
        g = pd.read_csv(GT / f"{t}.csv", dtype=str, keep_default_na=False)
        assert list(g.columns[2:]) == arts, t
        for _, r in g.iterrows():
            A[r.sample_path] = [int(parse_bool_truth(r[x])) for x in arts]
    Z["Y"] = np.array([A.get(r, [0] * len(arts)) if y == 1 else [-1] * len(arts) for r, y in zip(Z["rel"], Z["y"])])
    info = {"n": int(len(Z["y"])), "n_fake": int(Z["y"].sum()), "n_still": int(Z["still"].sum()),
            "n_still_fake": int((Z["still"] & (Z["y"] == 1)).sum()), "n_fail_excluded": n_fail,
            "split_rows_not_in_official_typeb": not_official,
            "fakes_without_gt": int(sum(1 for r, y in zip(Z["rel"], Z["y"]) if y == 1 and r not in A))}
    return Z, arts, sorted(set(Z["task"])), info


def fit_predict(Ztr, Ztes, L, tasks, heads=True):
    d, a = f"d{L}", f"a{L}"
    X = lambda Z: np.hstack([Z[d], Z[a].mean(1), (Z["task"][:, None] == np.array(tasks)[None, :]).astype(np.float32)])  # noqa: E731
    f_r3, f_mqt = E.lr(Ztr[d], Ztr["y"]), E.lr(X(Ztr), Ztr["y"])
    fk, Yc = Ztr["y"] == 1, np.where(Ztr["Y"] < 0, 0, Ztr["Y"])
    K, D = Yc.shape[1], Ztr[a].shape[-1]

    def concept(fake_only):
        rows = np.flatnonzero(fk) if fake_only else np.arange(len(Ztr["y"]))
        f = E.lr(Ztr[a][rows].reshape(-1, D), Yc[rows].reshape(-1))
        return lambda Z: f(Z[a].reshape(-1, D)).reshape(len(Z["y"]), -1)

    f_icb, f_r3art = (concept(False), concept(True)) if heads else (None, None)
    top2_k = np.argsort(-Yc[fk].mean(0), kind="stable")[:2]
    top5_k = {t: np.argsort(-Yc[fk & (Ztr["task"] == t)].mean(0), kind="stable")[:5]
              for t in tasks if (fk & (Ztr["task"] == t)).any()}
    outs = []
    for Zte in Ztes:
        n = len(Zte["y"])
        o = {"S_R2": Zte["det_lp"][:, 1] - Zte["det_lp"][:, 0], "C_R2": Zte["art_lp"][:, :, 0] - Zte["art_lp"][:, :, 1],
             "S_R3": f_r3(Zte[d]), "S_MQT": f_mqt(X(Zte))}
        if heads:
            o["C_ICB"], o["C_R3art"] = f_icb(Zte), f_r3art(Zte)
            top2, top5 = np.zeros((n, K), bool), np.zeros((n, K), bool)
            top2[:, top2_k] = True
            for t, ks in top5_k.items():
                te_t = np.flatnonzero(Zte["task"] == t)
                if len(te_t):
                    top5[np.ix_(te_t, ks)] = True
            o["fixed_top2"], o["fixed_task_top5"] = top2, top5
        outs.append(o)
    return outs


def oof(Z, L, tasks, heads):
    strat = np.array([f"{t}|{y}" for t, y in zip(Z["task"], Z["y"])])
    o = None
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(strat, strat, Z["grp"]):
        p = fit_predict(E.sub(Z, tr), [E.sub(Z, te)], L, tasks, heads)[0]
        if o is None:
            o = {k: np.zeros((len(Z["y"]),) + v.shape[1:], v.dtype) for k, v in p.items()}
        for k, v in p.items():
            o[k][te] = v
    return o


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["video", "audio"], required=True)
    ap.add_argument("--mode", choices=["cv", "final"], required=True)
    ap.add_argument("--layer", type=int, default=None, help="final 必填：CV 選出、寫在日期附註裡的層")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, cand = Path(a.out), MOD[a.modality]["cand"]
    me = Path(__file__).resolve()
    meta = {"modality": a.modality, "mode": a.mode, "start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "code_sha256": {p.name: sha(p) for p in [me, me.with_name("image_eval.py"), me.with_name("spec_metrics.py")]},
            "candidates": cand}
    if a.mode == "final":
        assert a.layer in cand and a.protocol, "final 需要 --layer（候選層之一）與 --protocol"
        assert not out.exists(), f"{out} 已存在：test 只能評一次"
        meta["protocol_sha256"], meta["layer"] = sha(a.protocol), a.layer
    res = {"meta": meta}
    if a.mode == "cv":
        Z, arts, tasks, info = load(a.modality, "trainval", cand)
        E.TASKS = tasks
        res["info"], res["artifacts"], res["layer_scan"] = info, arts, {}
        for L in cand:  # 選層：只看多題讀出＋任務類別的 CV 準確率（同分再看配對 AUROC）
            o = oof(Z, L, tasks, heads=False)
            _, gi = np.unique(Z["grp"], return_inverse=True)
            r = {}
            for m, s in [("MQT", o["S_MQT"]), ("R3", o["S_R3"]), ("Qwen_R2", o["S_R2"])]:
                r[m] = {"accuracy": float(((s > 0) == (Z["y"] == 1)).mean()),
                        "paired_auroc": E.paired_auroc(E.paired_records(s, Z["y"], Z["task"], gi))}
            res["layer_scan"][L] = r
            print(f"[{a.modality} cv] L{L} " + " ".join(f"{m}={v['accuracy']:.4f}/{v['paired_auroc']:.4f}" for m, v in r.items()),
                  flush=True)
        best = max(cand, key=lambda L: (res["layer_scan"][L]["MQT"]["accuracy"], res["layer_scan"][L]["MQT"]["paired_auroc"]))
        res["selected_layer"] = best
        o = oof(Z, best, tasks, heads=True)
        res["cv"] = E.evaluate(Z, o)
        if Z["still"].any():  # 只看影片：同一組 out-of-fold 分數，只評非靜態圖的樣本
            v = np.flatnonzero(~Z["still"])
            res["cv_video_only"] = E.evaluate(E.sub(Z, v), {k: x[v] for k, x in o.items()})
        for k in [k for k in ("cv", "cv_video_only") if k in res]:
            d = res[k]["detection"]
            print(f"[{a.modality} {k}] selected L{best} n={res[k]['n']}: " + " ".join(f"{m}={d[m]['accuracy']:.4f}" for m in
                  ["Qwen_R2", "R3", "ICB", "MQT"]), flush=True)
    else:
        Ztr, arts, tasks, info = load(a.modality, "trainval", [a.layer])
        E.TASKS = tasks
        res["info"], res["artifacts"] = {"trainval": info}, arts
        names = ["test_id", "test_ood"]
        loaded = [load(a.modality, s, [a.layer]) for s in names]
        for s, (_, _, _, inf) in zip(names, loaded):
            res["info"][s] = inf
        outs = fit_predict(Ztr, [x[0] for x in loaded], a.layer, tasks, heads=True)
        for s, (Zte, *_), o in zip(names, loaded, outs):
            res[s] = E.evaluate(Zte, o)
            np.savez(out.with_name(out.stem + f"_{s}_scores.npz"), rel=Zte["rel"], y=Zte["y"], task=Zte["task"], **o)
            keys = [s]
            if Zte["still"].any():  # 只看影片：同一個模型，只評非靜態圖的樣本
                v = np.flatnonzero(~Zte["still"])
                res[s + "_video_only"] = E.evaluate(E.sub(Zte, v), {k: x[v] for k, x in o.items()})
                keys.append(s + "_video_only")
            for k in keys:
                d = res[k]["detection"]
                print(f"[{a.modality} {k}] n={res[k]['n']} " + " ".join(f"{m}={d[m]['accuracy']:.4f}" for m in
                      ["Qwen_R2", "R3", "ICB", "MQT"]), flush=True)
    res["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x" if a.mode == "final" else "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))


if __name__ == "__main__":
    main()
