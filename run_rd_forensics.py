"""Compare four measurable image signals and their fusion on TriDF validation."""

import argparse
import json
from pathlib import Path

def metrics(rows, predictions):
    groups = {"overall": list(range(len(rows)))}
    for index, row in enumerate(rows):
        groups.setdefault(row["task"], []).append(index)
        groups.setdefault(row["label"], []).append(index)
    result = {}
    for name, indexes in groups.items():
        correct = sum(predictions[index] == rows[index]["label"] for index in indexes)
        result[name] = {"correct": int(correct), "total": len(indexes), "accuracy": correct / len(indexes)}
    return result


def measure(path, np):
    from PIL import Image

    with Image.open(path) as source:
        # Preserve the native pixel grid for periodicity and block-boundary tests.
        width, height = source.size
        left, top = max(0, (width - 512) // 2), max(0, (height - 512) // 2)
        image = source.crop((left, top, min(left + 512, width), min(top + 512, height)))
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    edge, periodic, color, block = {}, {}, {}, {}
    for axis, direction, offset in ((0, "vertical", top), (1, "horizontal", left)):
        diff = np.abs(np.diff(gray, axis=axis))
        if not diff.size:
            raise ValueError(f"Image too small for pixel differences: {path}")
        edge[f"{direction}_mean_gradient"] = diff.mean()
        edge[f"{direction}_p95_gradient"] = np.percentile(diff, 95)
        edge[f"{direction}_strong_edge_fraction"] = (diff > 0.10).mean()
        profile = diff.mean(axis=1 - axis)
        centered = profile - profile.mean()
        energy = max(float(centered @ centered), 1e-12)
        for lag in (2, 3, 4, 6, 8, 16):
            periodic[f"{direction}_gradient_autocorr_lag_{lag}"] = centered[:-lag] @ centered[lag:] / energy
        boundary = (np.arange(profile.size) + offset + 1) % 8 == 0
        block[f"{direction}_jpeg_boundary_ratio"] = (
            (profile[boundary].mean() + 1e-6) / (profile[~boundary].mean() + 1e-6)
            if boundary.any() and (~boundary).any() else 1.0
        )
        phase_means = [profile[phase::8].mean() for phase in range(min(8, profile.size))]
        block[f"{direction}_block_phase_contrast"] = np.std(phase_means) / (profile.mean() + 1e-6)
        rgb_diff = np.diff(rgb, axis=axis)
        for a, b, channels in ((0, 1, "rg"), (1, 2, "gb"), (0, 2, "rb")):
            u, v = rgb_diff[..., a].ravel(), rgb_diff[..., b].ravel()
            color[f"{direction}_{channels}_gradient_alignment"] = (u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            color[f"{direction}_{channels}_gradient_difference"] = np.abs(u - v).mean()
    return {"edges": edge, "periodicity": periodic, "color": color, "jpeg": block}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train, val = [
        [json.loads(line) for line in (args.manifests / filename).read_text(encoding="utf-8").splitlines() if line]
        for filename in ("train.jsonl", "validation.jsonl")
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    all_rows = train + val
    measured = []
    for index, row in enumerate(all_rows, 1):
        measured.append(measure(args.data_root / row["relative_path"], np))
        if index % 250 == 0:
            print(f"Measured {index}/{len(all_rows)} images", flush=True)

    labels = [row["label"] == "fake" for row in train]
    groups = tuple(measured[0])
    report = {}
    for name, selected in [*((group, (group,)) for group in groups), ("fusion", groups)]:
        features = [(group, key) for group in selected for key in measured[0][group]]
        values = np.asarray([[row[group][key] for group, key in features] for row in measured], dtype=np.float64)
        scaler = StandardScaler().fit(values[:len(train)])
        x_train, x_val = scaler.transform(values[:len(train)]), scaler.transform(values[len(train):])
        classifier = LogisticRegression(max_iter=1000, random_state=42).fit(x_train, labels)
        predictions = np.where(classifier.predict(x_val), "fake", "real")
        contributions = x_val * classifier.coef_[0]
        intercept = float(classifier.intercept_[0])
        logits = classifier.decision_function(x_val)
        np.testing.assert_allclose(intercept + contributions.sum(axis=1), logits, atol=1e-10)
        report[name] = metrics(val, predictions)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for row, label, raw, scores, logit in zip(val, predictions, values[len(train):], contributions, logits):
                record = {
                    "task": row["task"], "sample_id": row["sample_id"],
                    "response": "Likely Manipulated" if label == "fake" else "Likely Authentic",
                    "fake_logit": float(logit), "intercept": intercept,
                    "features": {f"{group}/{key}": {"value": float(value), "contribution": float(score)}
                                 for (group, key), value, score in zip(features, raw, scores)},
                }
                output.write(json.dumps(record) + "\n")
        print(name, report[name]["overall"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
