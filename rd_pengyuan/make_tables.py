#!/usr/bin/env python
"""由 image_eval.py／av_eval.py 的結果 JSON 產生 README 的 markdown 表格。
數字一律從全精度只進位一次（四捨五入到小數 3 位）；差值先用全精度相減再進位，
所以可能和表中顯示值相減差 0.001。

  python make_tables.py results/image_final.json > results/image_tables.md
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal

NAMES = {"Qwen_R2": "Qwen 直接讀出（R2）", "R3": "只讀偵測題（R3）", "ICB": "概念瓶頸（ICB）",
         "MQT": "**多題讀出＋任務類別**", "fixed_top2": "不看圖：固定 2 種", "fixed_task_top5": "不看圖：依任務前 5 種",
         "MQT_ICB": "**多題讀出＋任務類別判真假＋ICB 列偽影**"}


def r3(x):
    return str(Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def verdict(lo, hi):
    w, has0 = hi - lo, lo <= 0 <= hi
    if not has0:
        return "顯著" if w <= 0.20 else "顯著但不精確"
    return "差異未達顯著" if w <= 0.20 else "無法判定"


def ci(c):
    """信賴區間端點；非零但進位後會變 0.000 的端點改顯示 4 位，避免看起來像包含 0。"""
    f = lambda x: (f"{x:.4f}" if x != 0 and abs(x) < 0.0005 else r3(x))  # noqa: E731
    return f"{f(c[0])}～{f(c[1])}"


def detection(d, title):
    D, C = d["detection"], d["ci"]
    print(f"\n**{title}**（n＝{d['n']}，偽造 {d['n_fake']}）\n")
    print("| 方法 | Type-B 準確率 | 答對 | 95% CI | 配對 AUROC | 偽造／真實準確率 |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in ["Qwen_R2", "R3", "ICB", "MQT"]:
        v = D[m]
        print(f"| {NAMES[m]} | {r3(v['accuracy'])} | {v['n_correct']}／{d['n']} | {ci(C['accuracy:' + m])} | "
              f"{r3(v['paired_auroc'])} | {r3(v['fake_acc'])}／{r3(v['real_acc'])} |")
    print("\n| 比較 | 準確率差 | 95% CI | 判讀 |")
    print("|---|---:|---:|---|")
    for k in ["MQT-Qwen_R2", "MQT-R3", "MQT-ICB"]:
        a, b = k.split("-", 1)
        c = C["accuracy:" + k]
        print(f"| {NAMES[a].strip('*')} − {NAMES[b]} | {'+' if D[k]['accuracy'] >= 0 else ''}{r3(D[k]['accuracy'])} | {ci(c)} | {verdict(*c)} |")


def spec(d, title):
    S, C = d["spec"], d["ci"]
    print(f"\n**{title}**\n")
    print("| 回答者 | Cover↑ | CHAIR↓ | Hal↓ | F0.5↑ | 捏造率↓ | 配對扎根 Cover↑ | 真圖幻覺率↓ | GIP↑ | 背答案比例↓ | 矛盾率↓ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in ["fixed_top2", "fixed_task_top5", "Qwen_R2", "R3", "ICB", "MQT_ICB"]:
        s = S[m]
        print(f"| {NAMES[m]} | {r3(s['B_Cover'])} | {r3(s['B_CHAIR'])} | {r3(s['B_Hal'])} | {r3(s['B_F0.5'])} | "
              f"{r3(s['fabrication_rate'])} | {r3(s['grounded_cover'])} | {r3(s['real_halluc_rate'])} | {r3(s['GIP'])} | "
              f"{r3(s['memorization_share'])} | {r3(s['contradiction_rate'])} |")
    print("\n| 比較 | 指標 | 差 | 95% CI | 判讀 |")
    print("|---|---|---:|---:|---|")
    for p in ["ICB-Qwen_R2", "ICB-R3", "MQT_ICB-Qwen_R2"]:
        a, b = p.split("-", 1)
        ks = [("fabrication_rate", "捏造率"), ("real_halluc_rate", "真圖幻覺率"), ("grounded_cover", "配對扎根 Cover"),
              ("GIP", "GIP"), ("B_F0.5", "F0.5（Type-B）")]
        if a == "MQT_ICB":  # S1–S4 用回答者原本的偽影清單，和 ICB 完全相同；只列受判決影響的 Type-B 指標
            ks = ks[-1:]
        for k, nm in ks:
            c = C[f"spec:{k}:{p}"]
            v = S[p][k]
            print(f"| {NAMES[a].strip('*')} − {NAMES[b]} | {nm} | {'+' if v >= 0 else ''}{r3(v)} | {ci(c)} | {verdict(*c)} |")


def main():
    r = json.load(open(sys.argv[1]))
    routes = [k for k in ("A", "B") if k in r]
    if routes:  # 影像
        detection(r["A"]["test_id"], "影像 test_id（原始檔）")
        spec(r["A"]["test_id"], "影像 test_id（原始檔）的解釋：論文指標（Type-B 計分）與 Spec v1")
        print("\n**其他測試集（Type-B 準確率）**\n")
        print("| 測試集 | n | Qwen R2 | R3 | ICB | 多題讀出＋任務類別 |")
        print("|---|---:|---:|---:|---:|---:|")
        for route, lab in [("A", "原始檔"), ("B", "格式統一")]:
            for s in ["test_id", "test_ood"]:
                d = r[route][s]
                if route == "A" and s == "test_id":
                    continue
                print(f"| {s}（{lab}） | {d['n']} | " + " | ".join(r3(d["detection"][m]["accuracy"]) for m in ["Qwen_R2", "R3", "ICB", "MQT"]) + " |")
    else:  # 影片／音訊
        mod = r["meta"]["modality"]
        for s in ["test_id", "test_ood"]:
            detection(r[s], f"{mod} {s}（第 {r['meta']['layer']} 層）")
            spec(r[s], f"{mod} {s} 的解釋")


if __name__ == "__main__":
    main()
