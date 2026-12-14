#!/usr/bin/env python3
"""Export the shared label tables used by every rung of the readout ladder (and the LoRA control).

labels_artifact_<splits>.csv : sample_path, task, split, group_id, artifact, label
    fake samples only (official GT exists only for fakes; cal_score.py skips reals), one row per
    (sample, image artifact), label parsed exactly like cal_score.parse_bool_truth.
labels_detection_<splits>.csv: sample_path, task, split, group_id, label (1 = fake)
    fakes + reals with eval_real == 1 (team split v1 rule).
Split / group come from the team split v1 (baseline_data/splits/v1/samples.csv).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tridf_vllm import IMAGE_ARTIFACTS, IMG_TASKS  # noqa: E402


def parse_bool_truth(value) -> bool:  # identical to 3_Benchmark/inference/cal_score.py
    if value is None:
        return False
    text = str(value).strip()
    if not text or text.lower() in {"false", "0", "none", "null"} or text in {"[]", "[ ]"}:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", type=Path, default=Path.home() / "tridf/TriDF/2_GT_Final")
    ap.add_argument("--samples", type=Path, default=Path.home() / "tridf/splits/v1/samples.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "tridf/labels")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--data-root", type=Path, default=Path.home() / "tridf/TriDF/1_DATA")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {r["sample_path"]: r for r in csv.DictReader(a.samples.open(encoding="utf-8"))}
    want = set(a.splits)
    in_split = lambda s: bool(want & set(s.split("+")))
    tag = "".join(sorted(want)) if len(want) > 2 else "".join(a.splits)

    art_rows, miss_meta, miss_cols = [], 0, set()
    for task in IMG_TASKS:
        for name in (f"{task}.csv", f"{task}_com.csv"):
            p = a.gt_root / name
            if not p.exists():
                continue
            rd = csv.DictReader(p.open(encoding="utf-8", newline=""))
            miss_cols |= set(IMAGE_ARTIFACTS) - set(rd.fieldnames or [])
            for r in rd:
                sp = (r.get("sample_path") or "").strip()
                m = meta.get(sp)
                if m is None:
                    miss_meta += 1
                    continue
                if m["label"] != "fake" or not in_split(m["split"]):
                    continue
                for art in IMAGE_ARTIFACTS:
                    if art in r:
                        art_rows.append([sp, task, m["split"], m["group_id"], art, int(parse_bool_truth(r[art])),
                                         int((a.data_root / sp).exists())])
    det_rows = [[sp, m["task"], m["split"], m["group_id"], int(m["label"] == "fake"), int((a.data_root / sp).exists())]
                for sp, m in meta.items()
                if m["task"] in IMG_TASKS and in_split(m["split"])
                and (m["label"] == "fake" or m["eval_real"] == "1")]
    fa = a.out / f"labels_artifact_{tag}.csv"
    fd = a.out / f"labels_detection_{tag}.csv"
    with fa.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["sample_path", "task", "split", "group_id", "artifact", "label", "exists"]); w.writerows(art_rows)
    with fd.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h); w.writerow(["sample_path", "task", "split", "group_id", "label", "exists"]); w.writerows(det_rows)
    n_fake = len({r[0] for r in art_rows})
    print(f"[labels] {fa.name}: {len(art_rows)} rows over {n_fake} fake samples; positives={sum(r[5] for r in art_rows)}")
    print(f"[labels] {fd.name}: {len(det_rows)} rows ({sum(r[4] for r in det_rows)} fake); "
          f"missing files: {sum(1 - r[5] for r in det_rows)} (by task: "
          f"{ {t: sum(1 - r[5] for r in det_rows if r[1] == t) for t in IMG_TASKS} })")
    print(f"[labels] GT rows without split entry: {miss_meta}; image artifacts missing from GT columns: {sorted(miss_cols)}")


if __name__ == "__main__":
    main()
