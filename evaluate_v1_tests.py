"""Prepare official v1 test manifests and score a single frozen RD fit."""

import argparse
import json
from pathlib import Path

from prepare_rd_images import read_split
from run_rd_images import metrics


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def key(row):
    return row["task"], row["sample_id"]


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    expected = {"train": 1507, "test_id": 672, "test_ood": 266}
    if args.predictions is None:
        if args.split_dir is None or args.data_root is None:
            parser.error("Preparing manifests requires --split-dir and --data-root")
        splits = {}
        for split, size in expected.items():
            rows, missing = read_split(args.split_dir / f"{split}.csv", args.data_root)
            if len(rows) != size or missing:
                parser.error(f"{split}: {len(rows)}/{size} rows, {len(missing)} missing images")
            splits[split] = {key(row): row for row in rows}
        test = splits["test_id"].copy()
        for identifier, row in splits["test_ood"].items():
            if identifier in test and test[identifier] != row:
                parser.error(f"Mismatched shared test image: {identifier}")
            test[identifier] = row
        if test.keys() & splits["train"].keys():
            parser.error("Train and test contain a common image")
        args.manifests.mkdir(parents=True, exist_ok=False)
        for split, rows in splits.items():
            write(args.manifests / f"{split}.jsonl", rows.values())
        # run_rd_ensemble uses this filename for its evaluation input.
        write(args.manifests / "validation.jsonl", test.values())
        print(f"Prepared {len(test)} distinct test images across ID and OOD", flush=True)
        return

    rows = load(args.predictions)
    by_key = {key(row): row for row in rows}
    union = load(args.manifests / "validation.jsonl")
    if len(by_key) != len(rows) or by_key.keys() != {key(row) for row in union}:
        parser.error("Predictions must match all official test images exactly once")
    for split in ("test_id", "test_ood"):
        samples = load(args.manifests / f"{split}.jsonl")
        selected = [by_key[key(row)] for row in samples]
        to_label = {"Likely Manipulated": "fake", "Likely Authentic": "real"}
        predictions = [to_label[row["response"]] for row in selected]
        result = metrics(samples, predictions)
        write(args.predictions.parent / f"{split}.jsonl", selected)
        (args.predictions.parent / f"{split}-metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(split, result["overall"], flush=True)


if __name__ == "__main__":
    main()
