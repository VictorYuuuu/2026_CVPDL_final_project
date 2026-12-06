"""TriDF \u8cc7\u6599\u5207\u5206\u8173\u672c\uff08CVPDL \u671f\u672b\u5c08\u984c\uff09

\u7528\u6cd5\uff1a
  python make_splits.py --tridf ~/cvpdl_final/data/TriDF --out ~/cvpdl_final/splits/v1

\u5207\u5206\u898f\u5247\uff1a
  1. \u4ee5 1_DATA/<task>/collect.csv \u8207 real_collect.csv \u70ba\u6e96\uff08\u4e0d\u6383\u8cc7\u6599\u593e\uff09\u3002
  2. \u5171\u7528\u540c\u4e00\u500b\u771f\u5be6\u6a94\u6848\u7684\u6a23\u672c\u4ee5 union-find \u4e32\u6210\u540c\u4e00\u7d44\uff0c\u6574\u7d44\u4e0d\u8de8 train / \u975e train\uff0c\u907f\u514d\u6d29\u6f0f\u3002
  3. --holdout commercial\uff08\u9810\u8a2d\uff09\uff1a\u7d44\u5167\u542b\u5546\u7528\u6a21\u578b\u5047\u6a23\u672c\uff082_GT_Final/typea_oeq/*_com.json\uff09
     \u7684\u7d44\u70ba\u300c\u7d14\u6e2c\u8a66\u7d44\u300d\uff0c\u5b8c\u5168\u4e0d\u9032 train/val\uff1a
       \u5546\u7528\u5047\u6a23\u672c -> test_ood\uff1b\u958b\u6e90\u5047\u6a23\u672c -> test_id\uff1b\u771f\u5be6\u6a23\u672c -> \u540c\u6642\u5217\u5728 test_id \u8207 test_ood\u3002
  4. \u5176\u9918\u7d44\u4f9d\u300c\u4efb\u52d9 \u00d7 \u7d44\u5167 generator \u7d44\u5408\u300d\u5206\u5c64\uff0c\u5207\u6210 train/val/test_id\uff08\u9810\u8a2d 70/10/20\uff09\u3002
\u6b04\u4f4d\uff1a
  split         train / val / test_id / test_ood / test_id+test_ood\uff08\u7d14\u6e2c\u8a66\u7d44\u7684\u771f\u5be6\u6a23\u672c\uff09
  eval_real     1 = \u5728 real_collect.csv \u4e2d\u3001\u8a55\u4f30\u6642\u6703\u88ab\u7576\u4f5c\u771f\u5be6\u6a23\u672c\u51fa\u984c\uff1b0 = \u5176\u4ed6
                \uff08\u771f\u5be6\u7684\u300c\u751f\u6210\u8f38\u5165\u300d\u6a94\uff0c\u4f8b\u5982 source_img\uff0c\u53ea\u70ba\u4e86\u5206\u7d44\u800c\u5217\u51fa\uff09
  is_commercial 1 = \u5546\u7528\u6a21\u578b\u5047\u6a23\u672c
\u8f38\u51fa\uff1a
  <out>/samples.csv, <out>/{train,val,test_id,test_ood}.csv
  <out>/split_summary.csv, <out>/split_report.txt
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ["train", "val", "test_id", "test_ood"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def is_fake_col(name):
    return name.lower().startswith("fake")


def is_path_col(name):
    n = name.lower()
    return n != "idx" and n != "prompt" and not is_fake_col(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tridf", required=True, help="TriDF \u8cc7\u6599\u96c6\u6839\u76ee\u9304")
    ap.add_argument("--out", required=True, help="\u8f38\u51fa\u8cc7\u6599\u593e")
    ap.add_argument("--holdout", choices=["commercial", "none"], default="commercial")
    ap.add_argument("--ratios", default="0.7,0.1,0.2", help="train,val,test_id \u6bd4\u4f8b")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.tridf).expanduser().resolve()
    data_dir = root / "1_DATA"
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    r_train, r_val, r_test = (float(x) for x in args.ratios.split(","))
    assert abs(r_train + r_val + r_test - 1) < 1e-6, "\u6bd4\u4f8b\u52a0\u7e3d\u9700\u70ba 1"

    commercial = set()
    for f in (root / "2_GT_Final" / "typea_oeq").glob("*_com.json"):
        commercial |= {x["sample_path"] for x in json.loads(f.read_text(encoding="utf-8"))}

    uf = UnionFind()
    samples = {}
    eval_reals = set()

    for task_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        task = task_dir.name
        col_file = task_dir / "collect.csv"
        real_file = task_dir / "real_collect.csv"
        if not col_file.exists():
            print(f"[\u8b66\u544a] {task} \u6c92\u6709 collect.csv\uff0c\u7565\u904e")
            continue
        for row in read_csv(col_file):
            fake_cols = [c for c in row if is_fake_col(c)]
            if len(fake_cols) != 1:
                raise ValueError(f"{task} collect.csv \u7684 fake \u6b04\u4f4d\u6578\u4e0d\u662f 1\uff1a{list(row)}")
            fake = f"{task}/{row[fake_cols[0]]}"
            samples[fake] = dict(task=task, label="fake",
                                 generator=row[fake_cols[0]].split("/")[0])
            uf.find(fake)
            for c in row:
                if is_path_col(c) and row[c]:
                    p = f"{task}/{row[c]}"
                    samples.setdefault(p, dict(task=task, label="real", generator="REAL"))
                    uf.union(fake, p)
        if real_file.exists():
            for row in read_csv(real_file):
                paths = [f"{task}/{row[c]}" for c in row if is_path_col(c) and row[c]]
                for p in paths:
                    samples.setdefault(p, dict(task=task, label="real", generator="REAL"))
                    eval_reals.add(p)
                    uf.union(paths[0], p)

    gt_fakes = set()
    for f in (root / "2_GT_Final").glob("*.csv"):
        gt_fakes |= {r["sample_path"] for r in read_csv(f)}
    missing_in_collect = gt_fakes - {p for p, s in samples.items() if s["label"] == "fake"}
    missing_commercial = commercial - set(samples)

    groups = defaultdict(list)
    for p in samples:
        groups[uf.find(p)].append(p)

    split_of_sample = {}
    rng = random.Random(args.seed)
    strata = defaultdict(list)
    test_only_groups = []
    for gid, members in groups.items():
        if args.holdout == "commercial" and any(m in commercial for m in members):
            test_only_groups.append(gid)
            for m in members:
                s = samples[m]
                if s["label"] == "real":
                    split_of_sample[m] = "test_id+test_ood"
                elif m in commercial:
                    split_of_sample[m] = "test_ood"
                else:
                    split_of_sample[m] = "test_id"
            continue
        task = samples[members[0]]["task"]
        gens = sorted({samples[m]["generator"] for m in members if samples[m]["label"] == "fake"})
        strata[(task, "+".join(gens) or "REAL_ONLY")].append(gid)

    for key in sorted(strata):
        gids = sorted(strata[key])
        rng.shuffle(gids)
        n = len(gids)
        n_test = round(n * r_test)
        n_val = round(n * r_val)
        if n >= 3:
            n_test = max(n_test, 1)
        if n_test + n_val >= n:
            n_val = max(0, n - n_test - 1)
        for i, gid in enumerate(gids):
            sp = "test_id" if i < n_test else "val" if i < n_test + n_val else "train"
            for m in groups[gid]:
                split_of_sample[m] = sp

    rows = []
    for gid, members in groups.items():
        for p in sorted(members):
            s = samples[p]
            rows.append(dict(sample_path=p, task=s["task"], label=s["label"],
                             generator=s["generator"],
                             is_commercial=int(p in commercial),
                             eval_real=int(p in eval_reals),
                             group_id=gid, split=split_of_sample[p]))
    rows.sort(key=lambda r: (r["task"], r["sample_path"]))
    fields = list(rows[0])

    def in_split(r, sp):
        return sp in r["split"].split("+")

    def write(path, rs):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rs)

    write(out / "samples.csv", rows)
    for sp in SPLITS:
        write(out / f"{sp}.csv", [r for r in rows if in_split(r, sp)])

    cnt = Counter()
    for r in rows:
        if r["label"] == "real" and not r["eval_real"]:
            continue
        for sp in SPLITS:
            if in_split(r, sp):
                cnt[(r["task"], r["generator"], sp)] += 1
    keys = sorted({(t, g) for t, g, _ in cnt})
    with open(out / "split_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "generator"] + SPLITS)
        for t, g in keys:
            w.writerow([t, g] + [cnt[(t, g, sp)] for sp in SPLITS])

    train_groups = {r["group_id"] for r in rows if r["split"] in ("train", "val")}
    test_groups = {r["group_id"] for r in rows if r["split"] not in ("train", "val")}
    leak = len(train_groups & test_groups)
    trainval_split = defaultdict(set)
    for r in rows:
        if r["split"] in ("train", "val"):
            trainval_split[r["group_id"]].add(r["split"])
    leak += sum(len(v) > 1 for v in trainval_split.values())

    lines = []
    lines.append(f"seed={args.seed} holdout={args.holdout} ratios={args.ratios}")
    lines.append(f"\u6a23\u672c\u7e3d\u6578 {len(rows)}\uff08fake {sum(r['label']=='fake' for r in rows)}\uff0c"
                 f"real {sum(r['label']=='real' for r in rows)}\uff0c"
                 f"\u5176\u4e2d\u8a55\u4f30\u7528 real {len(eval_reals)}\uff09\uff0c\u7d44\u6578 {len(groups)}")
    lines.append(f"GT \u6709\u4f46 collect.csv \u6c92\u6709\u7684\u5047\u6a23\u672c\uff1a{len(missing_in_collect)}")
    lines.append(f"\u5546\u7528\u6a23\u672c\u6e05\u55ae\u4e2d\u627e\u4e0d\u5230\u7684\uff1a{len(missing_commercial)}")
    lines.append(f"\u6d29\u6f0f\u6aa2\u67e5\uff08\u8de8 split \u7684\u7d44\u6578\uff0c\u61c9\u70ba 0\uff09\uff1a{leak}")
    lines.append("")
    lines.append(f"{'split':<10}{'fake':>8}{'commercial':>12}{'eval_real':>11}")
    for sp in SPLITS:
        rs = [r for r in rows if in_split(r, sp)]
        lines.append(f"{sp:<10}{sum(r['label']=='fake' for r in rs):>8}"
                     f"{sum(r['is_commercial'] for r in rs):>12}"
                     f"{sum(r['eval_real'] for r in rs):>11}")
    lines.append(f"\uff08\u7d14\u6e2c\u8a66\u7d44 {len(test_only_groups)} \u7d44\uff1b\u5176\u771f\u5be6\u6a23\u672c\u540c\u6642\u5217\u5728 test_id \u8207 test_ood\uff09")
    lines.append("")
    lines.append("\u5404\u4efb\u52d9\u5047\u6a23\u672c\u6578\uff1a")
    lines.append(f"  {'task':<34}" + "".join(f"{sp:>10}" for sp in SPLITS))
    for t in sorted({r["task"] for r in rows}):
        vals = [sum(1 for r in rows if r["task"] == t and r["label"] == "fake" and in_split(r, sp))
                for sp in SPLITS]
        lines.append(f"  {t:<34}" + "".join(f"{v:>10}" for v in vals))
    text = "\n".join(lines)
    (out / "split_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
