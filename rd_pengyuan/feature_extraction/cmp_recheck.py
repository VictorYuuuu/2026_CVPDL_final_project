"""比對兩份 extract_av.py 輸出的同一批樣本（依 rel 對齊）：新版程式重抽的幾支影片 vs 主流程的結果。
  python cmp_recheck.py <重抽.npz> <主流程.npz>
逐位元相同才印 bitwise_equal=True；否則印最大絕對差。"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
pos = {r: i for i, r in enumerate(b["rel"].tolist())}
idx = [pos[r] for r in a["rel"].tolist()]
print("[recheck] rel", a["rel"].tolist(), "ok", a["ok"].tolist(), b["ok"][idx].tolist(), flush=True)
for k in ("det_lp", "art_lp", "det_last", "det_media", "art_last", "n_media"):
    x, y = a[k], b[k][idx]
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    print(f"[recheck] {k}: bitwise_equal={np.array_equal(x, y)} max|diff|={np.nanmax(d):.4g}", flush=True)
