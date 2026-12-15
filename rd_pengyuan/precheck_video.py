#!/usr/bin/env python
"""影片特徵讀入檢查：只數筆數、檢查有限值，不算任何指標。

  python precheck_video.py                # 抽取中也可跑：確認已完成的任務能正確讀入（靜態圖填回、標註對得上）
  python precheck_video.py --require-all  # 全部抽完後：9 個任務都在、各集合筆數等於 v1.3a §1，否則回傳 2
"""
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import av_eval as A  # noqa: E402  直接用 av_eval.load，讀法和正式評估完全相同

EXPECT = {"trainval": 2411, "test_id": 892, "test_ood": 286}   # v1.3a §1
N_TASKS = 9                                                     # extract_av.py 的影片任務數
LAYERS = A.MOD["video"]["cand"]

req = "--require-all" in sys.argv
d = A.H / "runs/hidden" / A.MOD["video"]["tag"]
main = sorted(f.name for f in d.glob("vid_*.npz") if not any(s in f.name for s in (".limit", ".part", ".still")))
part = sorted(f.name for f in d.glob("vid_*.part.npz"))
print(f"[pre] 主檔 {len(main)}/{N_TASKS}：{[m[4:-4] for m in main]}；未完成 {[p[4:-9] for p in part]}", flush=True)
ok = len(main) == N_TASKS and not part
for s, n_exp in EXPECT.items():
    Z, arts, tasks, info = A.load("video", s, LAYERS)
    bad = sum(int((~np.isfinite(Z[k])).sum()) for k in Z if k[:1] in "da" and k[1:].isdigit())
    bad += int((~np.isfinite(Z["det_lp"])).sum() + (~np.isfinite(Z["art_lp"])).sum())
    per = collections.Counter(Z["task"])
    print(f"[pre] {s}: n={info['n']}（應為 {n_exp}）偽造={info['n_fake']} 靜態圖={info['n_still']} "
          f"失敗排除={info['n_fail_excluded']} 偽造缺標註={info['fakes_without_gt']} 非有限值={bad} "
          f"偽影題={len(arts)} 任務={len(tasks)}", flush=True)
    print("       " + " ".join(f"{t[4:]}={per[t]}" for t in sorted(per)), flush=True)
    ok &= info["n"] == n_exp and info["n_fail_excluded"] == 0 and info["fakes_without_gt"] == 0 and bad == 0
    if s == "trainval":
        ok &= len(tasks) == N_TASKS
print(f"[pre] {'全部通過' if ok else '未全部通過'}", flush=True)
sys.exit(0 if (ok or not req) else 2)
