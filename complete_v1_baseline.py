"""Score a v1 image manifest with official predictions and fresh missing rows."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def key(sample):
    return sample["task"], sample["relative_fake_path"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    expected = {(row["task"], row["relative_path"]): row for row in rows}
    if not expected or len(rows) != len(expected):
        parser.error("Expected a nonempty manifest with unique task/path pairs")
    merged = {}

    def ingest(directory):
        for task in sorted({task for task, _ in expected}):
            file = directory / f"{task}.json"
            if not file.is_file():
                continue
            seen = set()
            for record in json.loads(file.read_text(encoding="utf-8")):
                sample = record["sample"]
                identifier = key(sample)
                if identifier in expected:
                    if identifier in seen or sample["label"] != expected[identifier]["label"]:
                        raise ValueError(f"Repeated row or label mismatch in {file}: {identifier}")
                    seen.add(identifier)
                    merged.setdefault(identifier, record)

    for directory in args.predictions:
        ingest(directory)
    missing = expected.keys() - merged.keys()
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Matched {len(merged)}/{len(expected)} official predictions; running {len(missing)} remaining", flush=True)
    script = Path(__file__).with_name("run_baseline_validation.py")
    if missing:
        manifest = args.out / "missing.jsonl"
        manifest.write_text("".join(json.dumps(expected[item]) + "\n" for item in sorted(missing)), encoding="utf-8")
        fresh = args.out / "new-inference"
        subprocess.run([sys.executable, str(script), "--manifest", str(manifest), "--data-root",
                        str(args.data_root), "--out", str(fresh)], check=True)
        ingest(fresh / "predictions")
    if merged.keys() != expected.keys():
        raise ValueError("Official predictions do not cover the complete image manifest")
    summaries = args.out / "combined"
    summaries.mkdir()
    for task in sorted({task for task, _ in expected}):
        records = [record for (name, _), record in merged.items() if name == task]
        (summaries / f"{task}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "inference.eval_accuracy", str(summaries), "--strict",
                    "-o", str(args.out / "accuracy.csv")], check=True)


if __name__ == "__main__":
    main()
