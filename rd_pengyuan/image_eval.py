#!/usr/bin/env python
"""影像：多題讀出＋任務類別（吳朋員）與可解釋性 Spec v1 評估。

  python image_eval.py --mode dev   --out runs/image_dev.json     # train 訓練、val 評估（流程檢查）
  python image_eval.py --mode cv    --out runs/image_cv.json      # train+val 分組五折交叉驗證（開發數字）
  python image_eval.py --mode final --out runs/image_final.json --protocol <凍結附錄>
                                                                  # train+val 訓練、test_id 評估；只能跑一次

特徵由 extract_hidden.py 產生（Qwen3-VL-8B-Instruct，bf16；每張圖 1 個偵測題＋16 個偽影是非題）：
  $TRIDF_HOME/runs/hidden/bf16_{A,B}/img_*.npz   A＝原始檔（和團隊 baseline 相同），B＝格式統一版
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_metrics as SM  # noqa: E402

H = Path(os.environ.get("TRIDF_HOME", Path.home() / "tridf"))
LAB_DET = H / "labels/labels_detection_test_idtest_oodtrainval.csv"
LAB_ART = H / "labels/labels_artifact_test_idtest_oodtrainval.csv"
SAMPLES = H / "splits/v1/samples.csv"
MANIFEST = H / "TriDF_norm/manifest.csv"
SPLITS = {"train": ["train"], "val": ["val"], "trainval": ["train", "val"],
          "test_id": ["test_id", "test_id+test_ood"], "test_ood": ["test_ood", "test_id+test_ood"]}
TASKS = ["img_editing", "img_face_swapping", "img_facial_attribute", "img_generation", "img_id_preserving_generation"]
C, L_DET, L_ART = 0.1, 30, 24      # 多題讀出＋任務類別：偵測題第 30 層、16 個偽影題第 24 層平均、任務 one-hot；LR C=0.1
L_R3 = {"A": 24, "B": 30}          # 參考用 R3（只讀偵測題）：v1.2 協議在 val 上選定的層
NB, SEED = 1000, 0                 # 分組 bootstrap
DIFFS_DET = [("MQT", "Qwen_R2"), ("MQT", "R3"), ("MQT", "ICB")]
DIFFS_SPEC = [("ICB", "Qwen_R2"), ("ICB", "R3"), ("MQT_ICB", "Qwen_R2")]
sp = lambda x: np.logaddexp(0, x)  # noqa: E731


def load(route, which):
    det = pd.read_csv(LAB_DET)
    det = det[det.sample_path.str.startswith("img") & det.split.isin(SPLITS[which])]
    keep = set(det.sample_path)
    if route == "B":
        m = pd.read_csv(MANIFEST, dtype=str)
        keep -= set(m.loc[m.excluded == "1", "sample_path"])
    P, arts = collections.defaultdict(list), None
    for f in sorted((H / f"runs/hidden/bf16_{route}").glob("img_*.npz")):
        z = np.load(f, allow_pickle=False)
        m = np.array([r in keep for r in z["rel"]])
        if not m.any():
            continue
        L, arts = z["layers"].tolist(), z["artifacts"].tolist()
        dl = z["det_last"][m]
        P["rel"].append(z["rel"][m]); P["det_lp"].append(z["det_lp"][m]); P["art_lp"].append(z["art_lp"][m])
        P["d24"].append(dl[:, L.index(24)].astype(np.float32)); P["d30"].append(dl[:, L.index(30)].astype(np.float32))
        P["a24"].append(z["art_last"][m][:, :, L.index(L_ART)].astype(np.float32))
    Z = {k: np.concatenate(v) for k, v in P.items()}
    assert len(set(Z["rel"])) == len(Z["rel"]) == len(keep), (len(Z["rel"]), len(keep))
    d = det.set_index("sample_path").loc[Z["rel"]]
    Z["y"], Z["task"], Z["grp"] = d.label.to_numpy().astype(int), d.task.to_numpy(), d.group_id.to_numpy()
    gen = pd.read_csv(SAMPLES, usecols=["sample_path", "generator"]).set_index("sample_path").generator
    Z["gen"] = gen.loc[Z["rel"]].to_numpy()
    a = pd.read_csv(LAB_ART)
    A = dict(zip(zip(a.sample_path, a.artifact), a.label))
    Z["Y"] = np.array([[A[(r, x)] for x in arts] if y == 1 else [-1] * len(arts) for r, y in zip(Z["rel"], Z["y"])])
    return Z, arts


def sub(Z, idx):
    n = len(Z["y"])
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in Z.items()}


def lr(X, y, c=C):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=c, max_iter=5000).fit(sc.transform(X), y)
    return lambda X2: m.decision_function(sc.transform(X2))


def mqt_x(Z):
    """多題讀出＋任務類別的輸入：偵測題隱藏狀態、16 個偽影題隱藏狀態的平均、任務類別。"""
    onehot = (Z["task"][:, None] == np.array(TASKS)[None, :]).astype(np.float32)
    return np.hstack([Z["d30"], Z["a24"].mean(1), onehot])


def concept_head(Ztr, fake_only=False):
    """16 個偽影共用的概念頭（ICB）；fake_only=True 是只用偽造圖訓練的 R3 偽影頭。"""
    rows = np.flatnonzero(Ztr["y"] == 1) if fake_only else np.arange(len(Ztr["y"]))
    Yc = np.where(Ztr["Y"] < 0, 0, Ztr["Y"])          # 真圖：全部偽影都沒有
    D = Ztr["a24"].shape[-1]
    f = lr(Ztr["a24"][rows].reshape(-1, D), Yc[rows].reshape(-1))
    return lambda Z: f(Z["a24"].reshape(-1, D)).reshape(len(Z["y"]), -1)


def fit_predict(Ztr, Ztes, route):
    """在 Ztr 上訓練一次，對 Ztes（list）每一份分別預測。"""
    r3 = f"d{L_R3[route]}"
    f_r3, f_mqt = lr(Ztr[r3], Ztr["y"]), lr(mqt_x(Ztr), Ztr["y"])
    f_icb, f_r3art = concept_head(Ztr), concept_head(Ztr, fake_only=True)
    fk, Yc = Ztr["y"] == 1, np.where(Ztr["Y"] < 0, 0, Ztr["Y"])
    K = Yc.shape[1]
    top2_k = np.argsort(-Yc[fk].mean(0), kind="stable")[:2]                       # 不看圖：最常見的 2 種
    top5_k = {t: np.argsort(-Yc[fk & (Ztr["task"] == t)].mean(0), kind="stable")[:5]  # 不看圖：依任務最常見的 5 種
              for t in TASKS if (fk & (Ztr["task"] == t)).any()}
    outs = []
    for Zte in Ztes:
        o = {"S_R2": Zte["det_lp"][:, 1] - Zte["det_lp"][:, 0],          # Qwen 偵測題：選項 1＝偽造
             "C_R2": Zte["art_lp"][:, :, 0] - Zte["art_lp"][:, :, 1],    # Qwen 偽影題：選項 0＝是
             "S_R3": f_r3(Zte[r3]), "S_MQT": f_mqt(mqt_x(Zte)), "C_ICB": f_icb(Zte), "C_R3art": f_r3art(Zte)}
        n = len(Zte["y"])
        top2, top5 = np.zeros((n, K), bool), np.zeros((n, K), bool)
        top2[:, top2_k] = True
        for t, ks in top5_k.items():
            te_t = np.flatnonzero(Zte["task"] == t)
            if len(te_t):
                top5[np.ix_(te_t, ks)] = True
        o["fixed_top2"], o["fixed_task_top5"] = top2, top5
        outs.append(o)
    return outs


def detectors(o):
    return {"Qwen_R2": (o["S_R2"], 0.0), "R3": (o["S_R3"], 0.0),
            "ICB": (sp(o["C_ICB"]).sum(1), np.log(2)),               # noisy-OR：1-exp(-Σsoftplus) > 0.5
            "MQT": (o["S_MQT"], 0.0)}


def answerers(o):
    n = len(o["S_R2"]); always = np.ones(n, bool)
    icb_v = sp(o["C_ICB"]).sum(1) > np.log(2)
    return {"fixed_top2": (o["fixed_top2"], o["fixed_top2"].astype(float), always),
            "fixed_task_top5": (o["fixed_task_top5"], o["fixed_task_top5"].astype(float), always),
            "Qwen_R2": (o["C_R2"] > 0, o["C_R2"], o["S_R2"] > 0),
            "R3": (o["C_R3art"] > 0, o["C_R3art"], o["S_R3"] > 0),
            "ICB": (o["C_ICB"] > 0, o["C_ICB"], icb_v),
            "MQT_ICB": (o["C_ICB"] > 0, o["C_ICB"], o["S_MQT"] > 0)}  # 新方法判真假＋ICB 列偽影


def paired_records(score, y, task, gi):
    rec = {}
    for t in sorted(set(task)):
        m = task == t
        by = collections.defaultdict(lambda: ([], []))
        for s, yy, g in zip(score[m], y[m], gi[m]):
            by[g][0 if yy == 1 else 1].append(s)
        G, W, N = [], [], []
        for g, (f, r) in by.items():
            if f and r:
                f, r = np.asarray(f, float), np.asarray(r, float)
                G.append(g); N.append(f.size * r.size)
                W.append((f[:, None] > r[None, :]).sum() + 0.5 * (f[:, None] == r[None, :]).sum())
        rec[t] = (np.array(G, int), np.array(W, float), np.array(N, float))
    return rec


def paired_auroc(rec, gw=None):
    v = []
    for G, W, N in rec.values():
        ww = np.ones(len(G)) if gw is None else gw[G]
        if (ww * N).sum() > 0:
            v.append((ww * W).sum() / (ww * N).sum())
    return float(np.mean(v))


def ci(a):
    a = np.asarray(a, float)
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def evaluate(Z, o):
    y, T = Z["y"], Z["task"]
    _, gi = np.unique(Z["grp"], return_inverse=True)
    G = gi.max() + 1
    draws = np.random.default_rng(SEED).multinomial(G, np.full(G, 1 / G), size=NB).astype(float)
    res = {"n": int(len(y)), "n_fake": int(y.sum()), "detection": {}, "spec": {}, "ci": {}}
    D = detectors(o); corr, rec = {}, {}
    for m, (s, thr) in D.items():
        v = s > thr; corr[m] = (v == (y == 1)).astype(float)
        rec[m] = paired_records(s, y, T, gi)
        res["detection"][m] = {"accuracy": float(corr[m].mean()), "fake_acc": float(v[y == 1].mean()),
                               "real_acc": float((~v)[y == 0].mean()), "paired_auroc": paired_auroc(rec[m]),
                               "per_task_acc": {t: float(corr[m][T == t].mean()) for t in TASKS if (T == t).any()},
                               "n_correct": int(corr[m].sum())}
    acc_b = {m: draws[:, gi] @ corr[m] / draws[:, gi].sum(1) for m in D}
    auc_b = {m: np.array([paired_auroc(rec[m], draws[b]) for b in range(NB)]) for m in D}
    for m in D:
        res["ci"][f"accuracy:{m}"] = ci(acc_b[m]); res["ci"][f"paired_auroc:{m}"] = ci(auc_b[m])
    for a, b in DIFFS_DET:
        res["detection"][f"{a}-{b}"] = {"accuracy": res["detection"][a]["accuracy"] - res["detection"][b]["accuracy"],
                                        "paired_auroc": res["detection"][a]["paired_auroc"] - res["detection"][b]["paired_auroc"]}
        res["ci"][f"accuracy:{a}-{b}"] = ci(acc_b[a] - acc_b[b]); res["ci"][f"paired_auroc:{a}-{b}"] = ci(auc_b[a] - auc_b[b])
    cells = SM.gip_cells(Z["Y"], y == 1, T, Z["gen"])
    items, need = {}, sorted({x for p in DIFFS_SPEC for x in p})
    for nm, (cl, sc, vd) in answerers(o).items():
        items[nm] = SM.spec_items(cl, Z["Y"], y == 1, Z["grp"], verdict=vd)
        res["spec"][nm] = SM.aggregate(items[nm])
        res["spec"][nm]["GIP"], res["spec"][nm]["GIP_cells"] = SM.gip(sc, Z["Y"], cells), len(cells)
    boot = {nm: [] for nm in need}
    scores = {nm: answerers(o)[nm][1] for nm in need}
    for b in range(NB):
        w = draws[b][gi]
        for nm in need:
            r = SM.aggregate(items[nm], w)
            r["GIP"] = SM.gip(scores[nm], Z["Y"], cells, w) if nm != "MQT_ICB" else np.nan
            boot[nm].append(r)
    for a, b in DIFFS_SPEC:
        for k in res["spec"][a]:
            if k == "GIP_cells":
                continue
            ka = "ICB" if (k == "GIP" and a == "MQT_ICB") else a          # 新方法的 GIP 就是 ICB 的 GIP
            va = np.array([r[k] for r in boot[ka]]); vb = np.array([r[k] for r in boot[b]])
            res["ci"][f"spec:{k}:{a}-{b}"] = ci(va - vb)
            res["spec"].setdefault(f"{a}-{b}", {})[k] = res["spec"][a][k] - res["spec"][b][k]
    return res


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "cv", "final"], required=True)
    ap.add_argument("--routes", nargs="+", default=["A", "B"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", help="final 模式必填：凍結的評估附錄（記錄雜湊）")
    a = ap.parse_args()
    out = Path(a.out)
    meta = {"mode": a.mode, "start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "code_sha256": {Path(f).name: sha(f) for f in [__file__, SM.__file__]}}
    if a.mode == "final":
        if out.exists():
            sys.exit(f"{out} 已存在：test_id 只能評估一次")
        if not a.protocol or not Path(a.protocol).exists():
            sys.exit("final 模式需要 --protocol <凍結附錄>")
        meta["protocol_sha256"] = sha(a.protocol)
    res = {"meta": meta}
    for route in a.routes:
        t0 = time.time()
        if a.mode == "cv":
            Z, arts = load(route, "trainval")
            strat = np.array([f"{t}|{y}" for t, y in zip(Z["task"], Z["y"])])
            o = None
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(strat, strat, Z["grp"]):
                p = fit_predict(sub(Z, tr), [sub(Z, te)], route)[0]
                if o is None:
                    o = {k: np.zeros((len(Z["y"]),) + v.shape[1:], v.dtype) for k, v in p.items()}
                for k, v in p.items():
                    o[k][te] = v
            sets = {"cv": (Z, o)}
        else:
            Ztr, arts = load(route, "train" if a.mode == "dev" else "trainval")
            names = ["val"] if a.mode == "dev" else ["test_id", "test_ood"]
            Ztes = [load(route, s)[0] for s in names]
            sets = dict(zip(names, zip(Ztes, fit_predict(Ztr, Ztes, route))))
        res[route] = {"artifacts": arts}
        for s, (Zte, o) in sets.items():
            res[route][s] = evaluate(Zte, o)
            np.savez(out.with_name(out.stem + f"_{route}_{s}_scores.npz"), rel=Zte["rel"], y=Zte["y"], task=Zte["task"],
                     **{k: v for k, v in o.items()})
            d = res[route][s]["detection"]
            print(f"[{route} {s}] n={res[route][s]['n']} " + " ".join(f"{m}={d[m]['accuracy']:.4f}" for m in detectors(o))
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
    res["meta"]["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x" if a.mode == "final" else "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
