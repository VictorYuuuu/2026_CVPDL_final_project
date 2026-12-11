"""Run or rescore official TriDF inference on an exact validation manifest."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


def sample_key(sample):
    row = sample if isinstance(sample, dict) else vars(sample)
    return row["task"], row["relative_fake_path"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cached", type=Path, help="Existing official model task summaries")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    expected = {(row["task"], row["relative_path"]): row["label"] for row in rows}
    if not expected or len(expected) != len(rows):
        parser.error("Expected a nonempty manifest with unique task/path pairs")

    model = "Qwen/Qwen3-VL-8B-Instruct"
    score_input = args.out / "predictions"
    args.out.mkdir(parents=True, exist_ok=False)
    if args.cached:
        source = args.cached
    else:
        from inference.cli import run_detection

        load_samples = run_detection.load_detection_samples

        def load_validation(*positional, **keywords):
            official = load_samples(*positional, **keywords)
            selected = {task: [sample for sample in samples if sample_key(sample) in expected]
                        for task, samples in official.items()}
            matched = [sample_key(sample) for samples in selected.values() for sample in samples]
            if len(matched) != len(expected) or set(matched) != expected.keys():
                raise ValueError(f"Official loader did not match validation: {len(matched)}/{len(expected)}")
            return selected

        inference_out = args.out / "inference"
        command = ["run_detection", "--benchmark-root", str(args.data_root.resolve()),
                   "--output-root", str(inference_out.resolve()), "--models", model,
                   "--collect-name", "collect.csv", "--cache-dir", str(Path("models").resolve()),
                   "--preview-policy", "skip", "--offline", "--seed", "42", "--max-new-tokens", "256",
                   "--video-max-frames", "16", "--only-tasks", *sorted({task for task, _ in expected})]
        with patch.object(sys, "argv", command), patch.object(run_detection, "load_detection_samples", load_validation):
            run_detection.main()
        source = inference_out / "models" / model.split("/")[-1]

    score_input.mkdir()
    matched = set()
    for task in sorted({task for task, _ in expected}):
        records = json.loads((source / f"{task}.json").read_text(encoding="utf-8"))
        selected = []
        for record in records:
            sample = record["sample"]
            key = sample_key(sample)
            if key in expected:
                if key in matched or sample["label"] != expected[key]:
                    raise ValueError(f"Duplicate prediction or label mismatch: {key}")
                matched.add(key)
                selected.append(record)
        (score_input / f"{task}.json").write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
    if matched != expected.keys():
        raise ValueError(f"Matched {len(matched)}/{len(expected)} predictions. Missing: {sorted(expected.keys() - matched)[:5]}")
    subprocess.run([sys.executable, "-m", "inference.eval_accuracy", str(score_input),
                    "--strict", "-o", str(args.out / "accuracy.csv")], check=True)


if __name__ == "__main__":
    main()
