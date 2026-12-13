"""依資料切分計算 baseline 分數（TF、MC、Type-B 偵測準確率）

先用官方腳本評分（產生 details 檔），再執行：
  python score_by_split.py \
      --code ~/cvpdl_final/TriDF-code \
      --model Qwen3-VL-8B-Instruct \
      --split-dir ~/cvpdl_final/splits/v1 \
      --out ~/cvpdl_final/reports/baseline_scores

輸出：
  <out>/scores_long.csv   每個 (評分子集, 題型, 模態, 類別) 一列
  <out>/scores_table.md   和論文 Table 2、3 同樣格式的摘要表

評分子集：
  full     全部資料（應接近論文數字，用來確認流程正確）
  test_id  我們切分的 in-distribution 測試集（和 RD 比較用）
  test_ood 商用模型測試集（泛化能力）

類別依論文分 Semantic / Quality / Location，Avg 為三類平均（論文做法）。
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

SUBSETS = ["full", "test_id", "test_ood"]


def load_split(split_dir):
    """sample_path -> set of subsets it belongs to"""
    m = {}
    with open(Path(split_dir) / "samples.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m[r["sample_path"]] = set(r["split"].split("+"))
    return m


def subsets_of(path, split_map):
    out = ["full"]
    for s in ("test_id", "test_ood"):
        if s in split_map.get(path, ()):
            out.append(s)
    return out


def load_question_types(qdir):
    """(question_file, question_index) -> 'location' / 'artifact'，讀不到就回傳空 dict"""
    types = {}
    for f in Path(qdir).glob("*.json"):
        if f.name.startswith("all_questions"):
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        for i, q in enumerate(data):
            if not isinstance(q, dict):
                continue
            qt = q.get("question_type") or q.get("type") or q.get("category")
            if isinstance(qt, str):
                types[(f.name, i)] = "location" if "loc" in qt.lower() else "artifact"
    return types


def category(rec, qtypes):
    qt = rec.get("question_type") or qtypes.get((rec.get("question_file"), rec.get("question_index")))
    if qt and "loc" in str(qt).lower():
        return "location"
    at = str(rec.get("artifact_type", "unknown")).lower()
    if at in ("semantic", "quality"):
        return at
    return "location" if at == "unknown" else at


def score_perception(kind, code, model, split_map, acc):
    details = Path(code) / "runs/scoring" / f"{kind.upper()}Q_score" / f"{kind}_{model}_details.jsonl"
    qtypes = load_question_types(Path(code) / "3_Benchmark" / f"benchmark_perception_{kind}")
    n_unmatched = 0
    with open(details, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("matched") or r.get("question_file", "").startswith("all_questions"):
                continue
            path = r["sample_path"]
            if path not in split_map:
                n_unmatched += 1
            cat = category(r, qtypes)
            for sub in subsets_of(path, split_map):
                acc[(sub, kind.upper(), r["modality"], cat)].append(float(r["score"]))
    return n_unmatched, bool(qtypes)


def find_path(sample, split_map):
    for k in ("relative_fake_path", "relative_real_path", "relative_path", "sample_path"):
        v = sample.get(k)
        if isinstance(v, str) and v in split_map:
            return v
    for v in sample.values():
        if isinstance(v, str) and v in split_map:
            return v
    return None


def score_typeb(code, model, split_map, acc):
    csv_path = Path(code) / "runs/scoring/OEQ_score" / f"typeb_oeq_{model}_accuracy.csv"
    n_unmatched = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["path"] or r["file"] == "__OVERALL__" or int(r["n_evaluated"]) == 0:
                continue
            rec = json.load(open(r["path"], encoding="utf-8"))
            sample = rec["sample"]
            path = find_path(sample, split_map)
            if path is None:
                n_unmatched += 1
                subs = ["full"]
            else:
                subs = subsets_of(path, split_map)
            label = "real" if r["file"].startswith("real") else "fake"
            val = int(r["n_correct"]) / int(r["n_evaluated"])
            # 依任務分模態（vid_ 任務的真實參考圖也算影片任務），和論文按任務分組一致
            task = sample.get("task") or Path(r["path"]).parent.name
            mod = {"img": "image", "vid": "video", "aud": "audio"}.get(task[:3], sample["modality"])
            for sub in subs:
                acc[(sub, "TypeB", mod, "all")].append(val)
                acc[(sub, "TypeB", mod, label)].append(val)
    return n_unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="官方 TriDF 程式碼資料夾")
    ap.add_argument("--model", default="Qwen3-VL-8B-Instruct")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    split_map = load_split(Path(args.split_dir).expanduser())
    code = Path(args.code).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    acc = defaultdict(list)
    notes = []
    for kind in ("tf", "mc"):
        try:
            un, has_qt = score_perception(kind, code, args.model, split_map, acc)
            notes.append(f"{kind.upper()}：切分檔中找不到的樣本 {un} 題；"
                         f"{'由題目檔讀取 location 標記' if has_qt else '以 artifact_type=unknown 視為 location'}")
        except FileNotFoundError as e:
            notes.append(f"{kind.upper()}：找不到 details 檔，略過（{e.filename}）")
    try:
        un = score_typeb(code, args.model, split_map, acc)
        notes.append(f"TypeB：切分檔中找不到的樣本 {un} 筆（只計入 full）")
    except FileNotFoundError as e:
        notes.append(f"TypeB：找不到評分檔，略過（{e.filename}）")

    # 長表
    with open(out / "scores_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset", "metric", "modality", "category", "n", "score"])
        for (sub, met, mod, cat), vals in sorted(acc.items()):
            w.writerow([sub, met, mod, cat, len(vals), round(sum(vals) / len(vals), 4)])

    # 摘要表
    def mean(key):
        v = acc.get(key)
        return (sum(v) / len(v), len(v)) if v else (None, 0)

    def fmt(x, pct):
        if x is None:
            return "–"
        return f"{x * 100:.2f}%" if pct else f"{x:.2f}"

    lines = ["# Baseline 分數（Qwen3-VL-8B-Instruct，zero-shot）", ""]
    for met, pct in (("TF", True), ("MC", False)):
        lines.append(f"## {met}（{'準確率' if pct else '論文計分：選對 +1/K、選錯 −1/(M−K)'}）")
        lines.append("")
        lines.append("| subset | modality | Semantic | Quality | Location | Avg | n |")
        lines.append("|---|---|---|---|---|---|---|")
        for sub in SUBSETS:
            for mod in ("image", "video"):
                cats = [mean((sub, met, mod, c)) for c in ("semantic", "quality", "location")]
                vals = [c[0] for c in cats if c[0] is not None]
                avg = sum(vals) / len(vals) if vals else None
                n = sum(c[1] for c in cats)
                lines.append(f"| {sub} | {mod} | " + " | ".join(fmt(c[0], pct) for c in cats)
                             + f" | {fmt(avg, pct)} | {n} |")
        lines.append("")
    lines.append("## Type-B 偵測準確率")
    lines.append("")
    lines.append("| subset | modality | Acc（全部） | 假樣本 | 真實樣本 | n |")
    lines.append("|---|---|---|---|---|---|")
    for sub in SUBSETS:
        for mod in ("image", "video"):
            a, n = mean((sub, "TypeB", mod, "all"))
            fk, _ = mean((sub, "TypeB", mod, "fake"))
            rl, _ = mean((sub, "TypeB", mod, "real"))
            lines.append(f"| {sub} | {mod} | {fmt(a, False)} | {fmt(fk, False)} | {fmt(rl, False)} | {n} |")
    lines.append("")
    lines.append("## 備註")
    lines += [f"- {n}" for n in notes]
    text = "\n".join(lines) + "\n"
    (out / "scores_table.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
