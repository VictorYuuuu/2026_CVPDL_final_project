#!/usr/bin/env python
"""影片結果整理成 Markdown 表（README／簡報用）：對照論文表 3、偵測、可解釋性、全部樣本的 R2 準確率。

  python video_tables.py results/video_cv.json results/video_final.json > results/video_tables.md
分數檔 results/video_final_test_{id,ood}_scores.npz 和 final JSON 放在同一個資料夾。
所有數字都從全精度四捨五入一次（ROUND_HALF_UP，例如 70/224＝0.3125 → 0.313）。
"""
import json
import sys
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

PAPER = {"論文 Qwen3-VL-8B（表 3）": [0.4330, 0.0308, 0.9536, 0.9995, 0.0515],
         "論文 Gemini 2.5-Pro（表 3）": [0.5984, 0.1857, 0.7536, 0.9311, 0.2133]}
BOYI_TEST_ID = 0.49          # 團隊 baseline（柏毅 PR #2）影片 test_id Type-B 準確率
CLOCK_AHEAD_S = 28981        # .112 時鐘比臺灣時間快的秒數（2026-12-15 量測）
B = ["B_Cover", "B_CHAIR", "B_Hal", "B_F0.5"]
SPEC = [("B_Cover", "論文 Cover ↑"), ("B_CHAIR", "論文 CHAIR ↓"), ("B_Hal", "論文 Hal ↓"), ("B_F0.5", "論文 F0.5 ↑"),
        ("grounded_cover", "配對扎根 Cover ↑"), ("real_halluc_rate", "真圖幻覺率 ↓"), ("GIP", "GIP ↑")]
NAME = {"test_id": "test_id", "test_ood": "test_ood", "test_id_video_only": "test_id（只看影片）",
        "test_ood_video_only": "test_ood（只看影片）"}
METHODS = [("Qwen_R2", "Qwen 直接讀出（R2）"), ("R3", "只讀偵測題（R3）"), ("ICB", "概念瓶頸（ICB）"),
           ("MQT", "多題讀出＋任務類別")]

cvp, fp = Path(sys.argv[1]), Path(sys.argv[2])
cv, fin = json.load(open(cvp)), json.load(open(fp))


def rnd(x, k=3, sign=False):  # 全精度四捨五入一次
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP)
    return f"{q:+.{k}f}" if sign else f"{q:.{k}f}"


f3 = lambda x: rnd(x, 3)  # noqa: E731
f4 = lambda x: rnd(x, 4)  # noqa: E731


def ci(c):  # 和 README 相同寫法：a～b；邊界四捨五入成 0.000 時多顯示一位
    k = 4 if min(abs(c[0]), abs(c[1])) < 0.0005 else 3
    return f"{rnd(c[0], k)}～{rnd(c[1], k)}"


def sig(c):  # v1.3 判讀用語
    w, ex = c[1] - c[0], c[0] > 0 or c[1] < 0
    return ("顯著" if w <= 0.20 else "顯著但不精確") if ex else ("差異未達顯著" if w <= 0.20 else "無法判定")


out = []
p = out.append
sets = [k for k in NAME if k in fin]

# 1. 全部樣本的 R2 準確率（R2 不需訓練，逐筆判定與集合無關，可用計數合併）
zi = np.load(fp.with_name(fp.stem + "_test_id_scores.npz"), allow_pickle=False)
zo = np.load(fp.with_name(fp.stem + "_test_ood_scores.npz"), allow_pickle=False)
r2_ok = lambda z: (z["S_R2"] > 0) == (z["y"] == 1)  # noqa: E731
fo = zo["y"] == 1
assert set(zo["rel"][~fo].tolist()) <= set(zi["rel"].tolist()), "test_ood 的真實樣本應與 test_id 共用"
c_tv = cv["cv"]["detection"]["Qwen_R2"]["n_correct"]
n_tv = cv["cv"]["n"]
c_all = c_tv + int(r2_ok(zi).sum()) + int(r2_ok(zo)[fo].sum())
n_all = n_tv + len(zi["y"]) + int(fo.sum())

# 2. 對照論文表 3
p("### 對照論文表 3（影片 Type-B；論文是全部樣本、生成文字後由外部 LLM 對應偽影；樣本不同，只當參考）\n")
p("| 列 | 樣本數 | 準確率 | Cover ↑ | CHAIR ↓ | Hal ↓ | F0.5 ↑ |")
p("|---|---:|---:|---:|---:|---:|---:|")
for k, v in PAPER.items():
    p(f"| {k} | 全部 3,480 | " + " | ".join(f4(x) for x in v) + " |")
p(f"| Qwen 直接讀出（R2），全部樣本（計數合併） | {n_all:,} | {f4(c_all / n_all)}（{c_all:,}） | — | — | — | — |")
cs = cv["cv"]["spec"]["Qwen_R2"]
p(f"| Qwen 直接讀出（R2），train＋val | {n_tv:,} | {f4(cv['cv']['detection']['Qwen_R2']['accuracy'])} | "
  + " | ".join(f4(cs[m]) for m in B) + " |")
for s in ("test_id", "test_ood"):
    d = fin[s]
    for who, dk, sk in [("Qwen 直接讀出（R2）", "Qwen_R2", "Qwen_R2"), ("**本方法**", "MQT", "MQT_ICB")]:
        p(f"| {who}，{s} | {d['n']} | {f4(d['detection'][dk]['accuracy'])} | "
          + " | ".join(f4(d['spec'][sk][m]) for m in B) + " |")
p(f"| 團隊 baseline（柏毅 PR #2），test_id | 892 | {BOYI_TEST_ID:.2f} | — | — | — | — |")
p("\n本方法＝多題讀出＋任務類別判真假，ICB 列偽影（和第 3 節影像表的最後一列相同）。")

# 3. 偵測
p("\n### 偵測（Type-B 準確率；括號內為答對數）\n")
p("| 集合 | n（偽造） | " + " | ".join(lab for _, lab in METHODS) + " |")
p("|---|---:|" + "---:|" * len(METHODS))
for s in sets:
    D = fin[s]["detection"]
    p(f"| {NAME[s]} | {fin[s]['n']}（{fin[s]['n_fake']}） | "
      + " | ".join(("**" if m == "MQT" else "") + f"{f3(D[m]['accuracy'])}（{D[m]['n_correct']}）"
                   + ("**" if m == "MQT" else "") for m, _ in METHODS) + " |")

p("\n偽造／真實準確率：" + "；".join(
    f"{NAME[s]} 多題讀出＋任務類別 {f3(fin[s]['detection']['MQT']['fake_acc'])}／{f3(fin[s]['detection']['MQT']['real_acc'])}、"
    f"R2 {f3(fin[s]['detection']['Qwen_R2']['fake_acc'])}／{f3(fin[s]['detection']['Qwen_R2']['real_acc'])}"
    for s in ("test_id", "test_ood")) + "。")

p("\n**多題讀出＋任務類別和其他讀出的差**（分組 bootstrap 1,000 次 95% CI）\n")
p("| 集合 | 多題讀出＋任務類別 − | 準確率差（95% CI） | 判讀 | 配對 AUROC（多題讀出＋任務類別／對照） |")
p("|---|---|---:|---|---:|")
for s in sets:
    D, C = fin[s]["detection"], fin[s]["ci"]
    for m, lab in METHODS[:3]:
        k = f"MQT-{m}"
        p(f"| {NAME[s]} | {lab} | {rnd(D[k]['accuracy'], 3, True)}（{ci(C['accuracy:' + k])}） | "
          f"{sig(C['accuracy:' + k])} | {f3(D['MQT']['paired_auroc'])}／{f3(D[m]['paired_auroc'])} |")


# 4. 可解釋性
def spec_table(s):
    d = fin[s]
    S, C = d["spec"], d["ci"]
    p(f"**{NAME[s]}**（n＝{d['n']}，偽造 {d['n_fake']}）\n")
    p("| 指標 | Qwen 直接讀出（R2） | 本方法 | 差（95% CI） | 判讀 |")
    p("|---|---:|---:|---:|---|")
    for m, lab in SPEC:
        c = C.get(f"spec:{m}:MQT_ICB-Qwen_R2")
        p(f"| {lab} | {f3(S['Qwen_R2'][m])} | {f3(S['MQT_ICB'][m])} | {rnd(S['MQT_ICB-Qwen_R2'][m], 3, True)}"
          + (f"（{ci(c)}） | {sig(c)} |" if c else " | — |"))
    p("")


p("\n### 可解釋性：本方法對 Qwen 直接讀出（R2）\n")
for s in ("test_id", "test_ood"):
    spec_table(s)
vo = [s for s in sets if s.endswith("_video_only")]
if vo:
    p("<details><summary>只看影片（排除靜態圖）的解釋表</summary>\n")
    for s in vo:
        spec_table(s)
    p("</details>\n")

st = fin["meta"]["start"]
try:
    tw = (datetime.fromisoformat(st) - timedelta(seconds=CLOCK_AHEAD_S)).strftime("%Y-%m-%d %H:%M")
    st = f"{st}（.112 時鐘；臺灣時間約 {tw}）"
except ValueError:
    st = f"{st}（.112 時鐘）"
p(f"選出的層：第 {cv['selected_layer']} 層；final 開始 {st}；protocol sha256 {fin['meta']['protocol_sha256'][:8]}…")
print("\n".join(out))
