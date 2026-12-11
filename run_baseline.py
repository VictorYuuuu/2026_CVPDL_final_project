"""Run the official TriDF Type-B detection baseline."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TRIDF = ROOT / "TriDF"
REVISION = "f041a19c4b292f83233a72b48e3241b4867c7ad7"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
PAPER_TASKS = {
    "image": ("img_editing", "img_face_swapping", "img_facial_attribute",
              "img_generation", "img_id_preserving_generation"),
    "video": ("vid_editing", "vid_face_reenactment", "vid_face_swapping",
              "vid_full-body_puppetry", "vid_human_img2video", "vid_human_scene_generation",
              "vid_id_preserving_generation", "vid_lip-syncing", "vid_talking_head_synthesis"),
}
PAPER_ACCURACY = {"image": 0.6207, "video": 0.4330}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=TRIDF / "1_DATA")
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--tasks", nargs="+")
    selection.add_argument("--paper", choices=PAPER_TASKS, help="Run all official tasks for one Table 3 modality")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    if not (TRIDF / "3_Benchmark").is_dir():
        parser.error(f"Clone https://github.com/j1anglin/TriDF.git into {TRIDF} at {REVISION}")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.paper and args.max_samples is not None:
        parser.error("--paper requires the full modality, without --max-samples")
    tasks = PAPER_TASKS[args.paper] if args.paper else tuple(dict.fromkeys(args.tasks))
    for task in tasks:
        if task not in (*PAPER_TASKS["image"], *PAPER_TASKS["video"]):
            parser.error(f"Unknown TriDF visual task: {task}")
        task_dir = args.data_root / task
        if not (task_dir / "collect.csv").is_file():
            parser.error(f"Missing {task_dir / 'collect.csv'}")
        if not any(p.is_file() for p in task_dir.glob("*/*")):
            parser.error(f"Restore the official media shard for {task} under {task_dir}")
        if args.paper == "image" and task == "img_face_swapping":
            real_files = [p for p in (task_dir / "Real_DATA").rglob("*") if p.is_file()]
            if len(real_files) < 143:
                parser.error("Restore the 143 withheld CelebAMask-HQ images before comparing with Table 3")

    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TRIDF / "3_Benchmark"), *filter(None, [env.get("PYTHONPATH")])]
    )
    command = [
        sys.executable, "-m", "inference.cli.run_detection",
        "--benchmark-root", str(args.data_root.resolve()),
        "--output-root", str(output / "inference"),
        "--models", MODEL, "--collect-name", "collect.csv",
        "--cache-dir", str(ROOT / "models"), "--preview-policy", "skip",
        "--seed", "42", "--max-new-tokens", "256", "--video-max-frames", "16",
        "--only-tasks", *tasks,
    ]
    if args.max_samples is not None:
        command.extend(["--max-samples", str(args.max_samples)])
    subprocess.run(command, env=env, check=True)

    pred_dir = output / "inference" / "models" / MODEL.split("/")[-1]
    for task in tasks:
        summary = pred_dir / f"{task}.json"
        manifest = output / "inference" / "tasks" / f"{task}.json"
        if not summary.is_file() or not manifest.is_file():
            parser.error(f"No predictions or input manifest for {task}")
        expected = json.loads(manifest.read_text(encoding="utf-8"))
        predicted = json.loads(summary.read_text(encoding="utf-8"))
        sample_ids = {record["sample_id"] for record in expected}
        prediction_ids = {record["sample"]["sample_id"] for record in predicted}
        if sample_ids != prediction_ids or len(expected) != len(sample_ids) or len(predicted) != len(prediction_ids):
            parser.error(f"Prediction IDs for {task} do not match the input manifest")
        print(f"{task}: {len(expected)} samples, {sum(row['label'] == 'real' for row in expected)} real", flush=True)
    # Score the task summaries once. A one-sample summary and its sample
    # file would both be counted by the upstream recursive evaluation.
    score_path = output / "accuracy.csv"
    subprocess.run(
        [sys.executable, "-m", "inference.eval_accuracy", str(pred_dir),
         "--strict", "-o", str(score_path)],
        env=env,
        check=True,
    )
    if args.paper:
        with score_path.open(newline="", encoding="utf-8") as handle:
            overall = next(row for row in csv.DictReader(handle) if row["file"] == "__OVERALL__")
        observed = float(overall["accuracy"])
        reference = PAPER_ACCURACY[args.paper]
        print(f"Table 3 {args.paper} accuracy: {reference:.2%}")
        print(f"Local accuracy: {observed:.2%} ({(observed - reference) * 100:+.2f} percentage points)")


if __name__ == "__main__":
    main()
