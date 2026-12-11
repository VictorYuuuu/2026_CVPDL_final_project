"""Validate TriDF v1 image files and build RD train/validation manifests."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path, PurePosixPath


def read_split(csv_path, data_root, tasks=None):
    samples = []
    missing = []
    seen = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            task, label = row["task"], row["label"]
            if not task.startswith("img_") or (tasks and task not in tasks):
                continue
            if label == "real" and row["eval_real"] != "1":
                continue
            sample_path = row["sample_path"]
            relative = PurePosixPath(sample_path)
            if (
                label not in {"real", "fake"}
                or not relative.parts
                or relative.parts[0] != task
                or ".." in relative.parts
                or "\\" in sample_path
                or sample_path in seen
            ):
                raise ValueError(f"Invalid or duplicate sample in {csv_path}: {sample_path}")
            seen.add(sample_path)
            media = data_root.joinpath(*relative.parts)
            if not media.is_file() or media.stat().st_size == 0:
                missing.append(sample_path)
            samples.append({
                "task": task,
                "sample_id": sample_path,
                "relative_path": sample_path,
                "label": label,
            })
    if not samples:
        raise ValueError(f"No eligible image samples in {csv_path}")
    return samples, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True, help="baseline_data/splits/v1")
    parser.add_argument("--data-root", type=Path, required=True, help="Unpacked TriDF 1_DATA directory")
    parser.add_argument("--out", type=Path, required=True, help="New directory for both manifests")
    parser.add_argument("--tasks", nargs="+", help="Image tasks to include in both splits")
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Data directory does not exist: {args.data_root}")

    manifests = {}
    invalid = False
    try:
        for split, filename in (("train", "train.jsonl"), ("val", "validation.jsonl")):
            samples, missing = read_split(args.split_dir / f"{split}.csv", args.data_root, args.tasks)
            counts = Counter(sample["label"] for sample in samples)
            print(f"{split}: {len(samples)} images ({counts['real']} real, {counts['fake']} fake)")
            if missing:
                invalid = True
                print(f"  {len(missing)} missing or empty files. First five:")
                for path in missing[:5]:
                    print(f"  {path}")
            manifests[filename] = samples
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    if invalid:
        parser.exit(1, "Manifests were not written. Check --data-root and extract the missing media.\n")

    try:
        args.out.mkdir(parents=True, exist_ok=False)
        for filename, samples in manifests.items():
            with (args.out / filename).open("w", encoding="utf-8") as handle:
                for sample in samples:
                    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    except OSError as error:
        parser.error(str(error))
    print(f"Wrote train.jsonl and validation.jsonl to {args.out}")


if __name__ == "__main__":
    main()
