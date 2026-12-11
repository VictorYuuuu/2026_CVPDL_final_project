"""Evaluate fixed-weight fusions of existing RD validation logits."""

import argparse
import json
from pathlib import Path

from run_rd_images import metrics


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.experiment
    val = load(root / "manifests-four/validation.jsonl")
    keys = [(row["task"], row["sample_id"]) for row in val]
    if len(set(keys)) != len(keys) or not keys:
        parser.error("Expected nonempty validation with unique keys")
    paths = ("results-ensemble/clip.jsonl", "results-ensemble/pixels.jsonl", "results-siglip/siglip.jsonl")
    scores = []
    for path in paths:
        rows = load(root / path)
        by_key = {(row["task"], row["sample_id"]): row["fake_logit"] for row in rows}
        if len(by_key) != len(rows) or set(by_key) != set(keys):
            parser.error(f"Predictions do not match validation: {path}")
        scores.append(by_key)

    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    versions = {
        "clip_pixels_reference": (0.5, 0.5, 0),
        "three_equal": (1 / 3, 1 / 3, 1 / 3),
        "pixels_majority": (0.25, 0.5, 0.25),
        "clip_pixels_lean": (0.4, 0.5, 0.1),
    }
    for name, weights in versions.items():
        logits = [sum(weight * model[key] for weight, model in zip(weights, scores)) for key in keys]
        predictions = ["fake" if logit > 0 else "real" for logit in logits]
        report[name] = metrics(val, predictions)
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for (task, sample_id), label, logit in zip(keys, predictions, logits):
                handle.write(json.dumps({"task": task, "sample_id": sample_id, "prediction": label, "fake_logit": logit}) + "\n")
        print(name, report[name]["overall"], "real", report[name]["real"]["correct"], "fake", report[name]["fake"]["correct"])
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
