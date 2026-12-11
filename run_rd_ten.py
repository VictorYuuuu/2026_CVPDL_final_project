"""Fit ten forensic classifiers on the established TriDF train/val split."""

import argparse
import json
from pathlib import Path

from run_rd_forensics import measure
from run_rd_images import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
    from sklearn.svm import SVC

    train, val = [
        [json.loads(line) for line in (args.manifests / file).read_text(encoding="utf-8").splitlines() if line]
        for file in ("train.jsonl", "validation.jsonl")
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = []
    for index, row in enumerate(train + val, 1):
        inputs.append(measure(args.data_root / row["relative_path"], np))
        if index % 250 == 0:
            print(f"Measured {index}/{len(train) + len(val)} images", flush=True)
    features = [(group, key) for group, values in inputs[0].items() for key in values]
    x = np.array([[row[group][key] for group, key in features] for row in inputs], dtype=np.float64)
    without_jpeg = [i for i, (group, _) in enumerate(features) if group != "jpeg"]
    labels = [row["label"] for row in train]

    def linear(**kwargs):
        return LogisticRegression(max_iter=3000, random_state=42, **kwargs)

    versions = [
        ("strong_l2", make_pipeline(StandardScaler(), linear(C=0.1)), x),
        ("weak_l2", make_pipeline(StandardScaler(), linear(C=10)), x),
        ("sparse_l1", make_pipeline(StandardScaler(), linear(C=0.3, solver="liblinear", penalty="l1")), x),
        ("robust_scaling", make_pipeline(RobustScaler(), linear()), x),
        ("balanced", make_pipeline(StandardScaler(), linear(class_weight="balanced")), x),
        ("feature_interactions", make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True, include_bias=False), StandardScaler(), linear(C=0.1)), x),
        ("rbf_svm", make_pipeline(StandardScaler(), SVC(C=3)), x),
        ("random_forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=2), x),
        ("boosted_trees", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, l2_regularization=1, random_state=42), x),
        ("extra_trees_without_jpeg", ExtraTreesClassifier(n_estimators=300, min_samples_leaf=4, random_state=42, n_jobs=2), x[:, without_jpeg]),
    ]
    report = {}
    for index, (name, model, data) in enumerate(versions, 1):
        model.fit(data[:len(train)], labels)
        prediction = model.predict(data[len(train):])
        report[name] = metrics(val, prediction)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for row, label in zip(val, prediction):
                response = "Likely Manipulated" if label == "fake" else "Likely Authentic"
                output.write(json.dumps({"task": row["task"], "sample_id": row["sample_id"], "response": response}) + "\n")
        print(f"{index}/10 {name}: {report[name]['overall']}", flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
