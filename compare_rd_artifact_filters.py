"""Compare train-only artifact filters on the official v1 validation output."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from inference.cal_score import CoverCalculator, parse_bool_prediction, parse_bool_truth


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "previous", "gt", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Also fit image-based artifact classifiers")
    parser.add_argument("--expected-annotations", type=int, default=102)
    parser.add_argument("--expected-positive-annotations", type=int,
                        help="Expected annotation rows with at least one positive artifact")
    parser.add_argument("--frozen", action="store_true", help="Score only Qwen and the selected artifact method")
    args = parser.parse_args()
    train = {(row["task"], row["relative_path"]) for row in map(json.loads, args.train.read_text(encoding="utf-8").splitlines())
             if row["label"] == "fake"}
    source = args.previous / "evaluation/image/typeb_oeq/models"
    output_models = args.out / "evaluation/image/typeb_oeq/models"
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    wrong = Counter()
    variants = {"qwen": None, "rd_unfiltered": None, "rd_train_prior_05": 0.05,
                "rd_train_prior_15": 0.15, "rd_train_prior_25": 0.25,
                "rd_prior_only": None, "rd_prior_expand": None}
    if args.data_root:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        from run_rd_forensics import measure

        variants.update(rd_image_only=None, rd_image_confirm=None, rd_image_expand=None)
    if args.frozen:
        if not args.data_root:
            parser.error("--frozen requires --data-root")
        variants = {"qwen": None, "rd_image_expand": None}

    for path in sorted((source / "rd_svm_qwen").glob("img_*.csv")):
        task = path.stem
        ground_truth = {row["sample_path"]: row for row in read_csv(args.gt / path.name)}
        training_rows = [row for name, image in sorted(train) if name == task and (row := ground_truth.get(image))]
        if not training_rows:
            raise ValueError(f"No training annotations for {task}")
        art = [key for key in training_rows[0] if key not in {"question_id", "sample_path"}]
        rates = {key: sum(parse_bool_truth(row[key]) for row in training_rows) / len(training_rows) for key in art}
        rd = read_csv(path)
        qwen = read_csv(source / "qwen" / path.name)
        rd_paths = {row["sample_path"] for row in rd}
        if len(rd_paths) != len(rd) or rd_paths != {row["sample_path"] for row in qwen} or len(qwen) != len(rd):
            raise ValueError(f"Methods do not share the same paths for {task}")
        image_scores = {}
        if args.data_root:
            def features(rows):
                vectors = []
                for row in rows:
                    groups = measure(args.data_root / row["sample_path"], np)
                    vectors.append([value for group in groups.values() for value in group.values()])
                return np.asarray(vectors)

            raw_train, raw_val = features(training_rows), features(rd)
            scaler = StandardScaler().fit(raw_train)
            x_train, x_val = scaler.transform(raw_train), scaler.transform(raw_val)
            image_scores = {row["sample_path"]: {} for row in rd}
            for key in art:
                labels = np.array([parse_bool_truth(row[key]) for row in training_rows])
                if labels.all() or not labels.any():
                    probabilities = np.full(len(rd), labels.mean())
                else:
                    model = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(x_train, labels)
                    probabilities = model.predict_proba(x_val)[:, 1]
                for row, probability in zip(rd, probabilities):
                    image_scores[row["sample_path"]][key] = probability
            print(f"{task}: fitted on {len(training_rows)} annotated train images", flush=True)
        for name, cutoff in variants.items():
            rows = [row.copy() for row in (qwen if name == "qwen" else rd)]
            for row in rows:
                if cutoff is not None:
                    for key in art:
                        if key in row and rates[key] < cutoff:
                            row[key] = "False"
                if name.startswith(("rd_image_", "rd_prior_")):
                    fake = row["detection_prediction"].lower().startswith("likely manipulated")
                    probabilities = rates if name.startswith("rd_prior_") else image_scores[row["sample_path"]]
                    for key, probability in probabilities.items():
                        qwen_claim = parse_bool_prediction(row.get(key))
                        if name in {"rd_image_only", "rd_prior_only"}:
                            keep = probability >= 0.5
                        elif name == "rd_image_confirm":
                            keep = qwen_claim and probability >= 0.25
                        else:
                            keep = (qwen_claim and probability >= 0.25) or probability >= 0.8
                        if key in row:
                            row[key] = str(fake and keep)
                truth = ground_truth.get(row["sample_path"])
                if truth and any(parse_bool_truth(truth[key]) for key in art):
                    counts[name] += 1
                    wrong[name] += sum(parse_bool_prediction(row.get(key)) and not parse_bool_truth(truth[key]) for key in art)
            destination = output_models / name / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    scorer = CoverCalculator(eval_root=args.out / "evaluation", gt_root=args.gt, modalities=["image"],
                             models=None, benchmark_tasks=["typeb_oeq"], benchmark_aliases=None,
                             output_path=None, verbose=False)
    summary = scorer.run()
    positive = args.expected_positive_annotations if args.expected_positive_annotations is not None else args.expected_annotations
    if len(summary) != len(variants) or any(row["processed_samples"] != args.expected_annotations
                                           or counts[row["model"]] != positive for row in summary):
        raise ValueError(f"Expected {args.expected_annotations} annotated images and {positive} positive rows per method")
    for row in summary:
        name = row["model"]
        row["samples_with_positive_artifacts"] = counts[name]
        row["unsupported_artifacts_per_image"] = wrong[name] / counts[name]
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
