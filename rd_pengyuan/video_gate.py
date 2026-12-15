#!/usr/bin/env python
"""v1.3b §2 步驟 1 的基準檢查；通過才自動寫入並凍結 v1.3c 附註（選出的層＋雜湊），之後才能跑 final。

  python video_gate.py results/video_cv.json protocol/
    回傳 0：通過，已寫 protocol/eval_protocol_v1.3c_note.md（唯讀）、雜湊清單追加一行、results/video_selected_layer.txt
    回傳 3：同模型直接讀答案（Qwen_R2）在 train＋val 的準確率和論文差距 > 0.10，寫 results/video_gate_STOP.txt，不跑 final
只讀交叉驗證結果，不碰任何 test 資料。
"""
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

PAPER_QWEN = {"accuracy": 0.4330, "B_Cover": 0.0308, "B_CHAIR": 0.9536, "B_Hal": 0.9995, "B_F0.5": 0.0515}  # 論文表 3 影片 Type-B
TOL = 0.10                     # v1.3b §2
CLOCK_AHEAD_S = 28981          # 2026-12-15 量到 .112 時鐘比臺灣時間快約 8 小時 3 分
D = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def short(h):
    return f"{h[:8]}…{h[-4:]}"


cvp, P = Path(sys.argv[1]), Path(sys.argv[2])
O = cvp.parent
cv = json.load(open(cvp))
info, L, scan = cv["info"], int(cv["selected_layer"]), cv["layer_scan"]
det, sp = cv["cv"]["detection"]["Qwen_R2"], cv["cv"]["spec"]["Qwen_R2"]
acc, gap = det["accuracy"], det["accuracy"] - PAPER_QWEN["accuracy"]
line = (f"Qwen_R2 train+val 準確率 {acc:.4f}（{det['n_correct']}/{cv['cv']['n']}），論文 0.4330，差 {gap:+.4f}")
print(f"[gate] {line}", flush=True)
if abs(gap) > TOL:
    (O / "video_gate_STOP.txt").write_text(f"{line}：超過 ±{TOL:.2f}，依 v1.3b §2 停止，不跑 final。\n")
    print("[gate] STOP：依 v1.3b §2 停止，不跑 final", flush=True)
    sys.exit(3)

now = datetime.datetime.now()
tw = now - datetime.timedelta(seconds=CLOCK_AHEAD_S)
prot = {n: sha(P / n) for n in ("eval_protocol_v1.3a_note.md", "eval_protocol_v1.3b_note.md")}
code = {n: sha(D / n) for n in ("av_eval.py", "image_eval.py", "spec_metrics.py", "extract_av.py",
                                "precheck_video.py", "video_gate.py", "run_video_eval.sh")}
vo = cv.get("cv_video_only")
rows = "\n".join(
    f"| {l} | {scan[str(l)]['MQT']['accuracy']:.4f}／{scan[str(l)]['MQT']['paired_auroc']:.4f} "
    f"| {scan[str(l)]['R3']['accuracy']:.4f}／{scan[str(l)]['R3']['paired_auroc']:.4f} "
    f"| {scan[str(l)]['Qwen_R2']['accuracy']:.4f}／{scan[str(l)]['Qwen_R2']['paired_auroc']:.4f} |"
    for l in cv["meta"]["candidates"])
note = f"""# 評估規則 v1.3c 附註（凍結版）：影片的基準檢查與選出的層

- **凍結時間**：.112 時鐘 {now:%Y-%m-%d %H:%M:%S}（這台時鐘比臺灣時間快約 8 小時 3 分；換算臺灣時間約 {tw:%Y-%m-%d %H:%M} +0800）。
  由 video_gate.py 在交叉驗證結束後自動寫入。到此為止沒有算過任何影片 test 數字。
- **依據**：v1.3 §5、v1.3a（sha256 {short(prot['eval_protocol_v1.3a_note.md'])}）、v1.3b（sha256 {short(prot['eval_protocol_v1.3b_note.md'])}）。
  本附註只記錄規則執行的結果，不改任何規則。

## 1. 基準檢查（v1.3b §2 步驟 1）

- train＋val {info['n']} 筆：偽造 {info['n_fake']}、靜態圖 {info['n_still']}、因抽取失敗排除 {info['n_fail_excluded']}。
- 同模型直接讀答案（Qwen_R2）準確率 **{acc:.4f}**（{det['n_correct']}/{cv['cv']['n']}）；論文表 3 影片 Qwen3-VL-8B 為 0.4330；
  差 **{gap:+.4f}**，在 ±{TOL:.2f} 內 → 通過，進行步驟 2。
- 論文指標（只並列，不當停止條件）：Cover {sp['B_Cover']:.4f}、CHAIR {sp['B_CHAIR']:.4f}、Hal {sp['B_Hal']:.4f}、F0.5 {sp['B_F0.5']:.4f}；
  論文為 0.0308、0.9536、0.9995、0.0515。
- 只看影片（排除靜態圖）：""" + (f"n={vo['n']}，Qwen_R2 準確率 {vo['detection']['Qwen_R2']['accuracy']:.4f}。" if vo else "無。") + f"""

## 2. 選層（v1.3 §5：完整 train＋val 分組五折，看多題讀出＋任務類別的準確率，同分看配對 AUROC）

| 層 | 多題讀出＋任務類別 準確率／配對 AUROC | 單題讀出（R3） | Qwen_R2 |
|---|---|---|---|
{rows}

- **選出第 {L} 層**。偵測題與偽影題都用這一層（v1.3 §5）。

## 3. 接著只跑一次

- `av_eval.py --modality video --mode final --layer {L} --protocol protocol/eval_protocol_v1.3c_note.md --out results/video_final.json`
- train＋val 訓練；test_id（892 筆）、test_ood（286 筆）各評一次；另列只看影片（v1.3a）。比較與參考列依 v1.3b §3。

## 4. 雜湊（sha256）

- 交叉驗證結果 results/video_cv.json：{short(sha(cvp))}
- 特徵檔：results/video_features.sha256（{short(sha(O / 'video_features.sha256'))}）
""" + "\n".join(f"- {n}：{short(h)}" for n, h in code.items()) + "\n"

out = P / "eval_protocol_v1.3c_note.md"
assert not out.exists(), f"{out} 已存在"
out.write_text(note)
os.chmod(out, 0o444)
h = sha(out)
lst = P / "eval_protocol_v1.sha256"
os.chmod(lst, 0o644)
with open(lst, "a") as f:
    f.write(f"{h}  {out.name}  frozen {tw:%Y-%m-%d %H:%M:%S} +0800 (.112 clock {now:%Y-%m-%d %H:%M:%S})\n")
os.chmod(lst, 0o444)
(O / "video_selected_layer.txt").write_text(f"{L}\n")
print(f"[gate] v1.3c 已凍結 sha256 {h}；選出第 {L} 層", flush=True)
