"""Audit media coverage and compare evaluation manifests against TriDF v1."""

import argparse
import json
from collections import Counter
from pathlib import Path

from prepare_rd_images import read_split


def prediction_keys(path):
    if path.is_dir():
        records = [record for file in sorted(path.glob("img_*.json"))
                   for record in json.loads(file.read_text(encoding="utf-8"))]
    else:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    keys = []
    for record in records:
        sample = record.get("sample", record)
        path_value = sample.get("relative_path") or sample.get("relative_fake_path") or sample.get("sample_path") or sample["sample_id"]
        keys.append((sample["task"], path_value))
    return Counter(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-split", choices=("val", "test_id", "test_ood"), default="val")
    parser.add_argument("--predictions", action="append", nargs=2, metavar=("NAME", "PATH"), default=[])
    args = parser.parse_args()

    report = {"splits": {}, "comparisons": {}}
    expected = {}
    for split in ("train", "val", "test_id", "test_ood"):
        rows, missing = read_split(args.split_dir / f"{split}.csv", args.data_root)
        expected[split] = {(row["task"], row["relative_path"]) for row in rows}
        report["splits"][split] = {"images": len(rows), "missing": missing}
        print(f"{split}: {len(rows)} images, {len(missing)} missing", flush=True)

    target = expected[args.compare_split]
    for name, raw_path in args.predictions:
        counts = prediction_keys(Path(raw_path))
        present = counts.keys()
        difference = {
            "matched": len(present & target), "missing": sorted(target - present),
            "extra": sorted(present - target), "duplicates": sorted(key for key, count in counts.items() if count > 1),
        }
        difference["exact_match"] = not any(difference[key] for key in ("missing", "extra", "duplicates"))
        report["comparisons"][name] = difference
        print(f"{name}: {difference['matched']}/{len(target)} paths match; exact={difference['exact_match']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(report["splits"][split]["missing"] for split in ("train", args.compare_split)):
        parser.exit(1, "Required images are missing from the official split.\n")
    if any(not comparison["exact_match"] for comparison in report["comparisons"].values()):
        parser.exit(2, "At least one supplied prediction set differs from the official split.\n")


if __name__ == "__main__":
    main()
