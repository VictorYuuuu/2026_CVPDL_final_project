"""Score TriDF Type-B predictions against a fixed sample list."""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sample_key(row):
    return row["task"], str(row["sample_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--official-output", action="store_true",
                        help="Read task summaries from the official model output directory")
    args = parser.parse_args()

    benchmark = Path(__file__).resolve().parent / "TriDF" / "3_Benchmark"
    if not benchmark.is_dir():
        benchmark = Path(__file__).resolve().parent.parent / "TriDF" / "3_Benchmark"
    if not benchmark.is_dir():
        parser.error("Clone the pinned TriDF repository as described in README.md")
    sys.path.insert(0, str(benchmark))
    from inference.eval_accuracy import expected_from_label, get_prediction

    samples = read_jsonl(args.manifest)
    labels = {sample_key(row): row["label"] for row in samples}
    if not labels or len(labels) != len(samples) or set(labels.values()) - {"real", "fake"}:
        parser.error("Expected unique samples with real/fake labels")

    if args.official_output:
        records = []
        for task in sorted({task for task, _ in labels}):
            summary = args.predictions / f"{task}.json"
            if summary.is_file():
                records.extend(
                    {**row["sample"], "response": row.get("response")}
                    for row in json.loads(summary.read_text(encoding="utf-8"))
                    if sample_key(row["sample"]) in labels
                )
    else:
        records = read_jsonl(args.predictions)

    predictions = {sample_key(row): get_prediction(row) for row in records}
    if len(predictions) != len(records):
        parser.error("Duplicate prediction IDs")
    if predictions.keys() - labels.keys():
        parser.error("Predictions contain samples outside the manifest")

    totals = Counter()
    correct = Counter()
    for key, label in labels.items():
        categories = ("overall", key[0], label)
        totals.update(categories)
        if predictions.get(key) == expected_from_label(label):
            correct.update(categories)

    print(f"Missing predictions: {len(labels.keys() - predictions.keys())}")
    print(f"Invalid responses: {sum(value is None for value in predictions.values())}")
    for category in sorted(totals, key=lambda category: (category != "overall", category)):
        count = totals[category]
        print(f"{category}: {correct[category]}/{count} ({correct[category] / count:.2%})")


if __name__ == "__main__":
    main()
