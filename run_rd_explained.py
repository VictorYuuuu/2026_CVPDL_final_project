"""Compare CLIP with an additive, measurable image-residual branch."""

import argparse
import json
from pathlib import Path

from run_rd_images import extract, metrics


SCALES = (1, 2, 4)
FEATURES = tuple(
    f"{stat}_residual_radius_{scale}"
    for scale in SCALES
    for stat in ("mean", "p95", "tile_std", "tile_max")
)


def measurements(root, rows, np):
    from PIL import Image, ImageFilter

    results = []
    for row in rows:
        with Image.open(root / row["relative_path"]) as source:
            gray = source.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        original = np.asarray(gray, dtype=np.float32)
        values = []
        for scale in SCALES:
            blurred = np.asarray(gray.filter(ImageFilter.GaussianBlur(scale)), dtype=np.float32)
            delta = np.abs(original - blurred)
            tiles = delta.reshape(4, 64, 4, 64).mean(axis=(1, 3))
            values.extend((delta.mean(), np.percentile(delta, 95), tiles.std(), tiles.max()))
        results.append(values)
    return np.asarray(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.set_defaults(extra="none")
    args = parser.parse_args()
    if args.out.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and a positive batch size")

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoImageProcessor, CLIPVisionModel

    train, val = [
        [json.loads(line) for line in (args.manifests / file).read_text(encoding="utf-8").splitlines() if line]
        for file in ("train.jsonl", "validation.jsonl")
    ]
    identifier = "openai/clip-vit-base-patch32"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting CLIP features on {device}", flush=True)
    processor = AutoImageProcessor.from_pretrained(identifier, use_fast=False)
    model = CLIPVisionModel.from_pretrained(identifier).to(device).eval()
    clip_train, _ = extract(train, args, model, processor, device)
    clip_val, _ = extract(val, args, model, processor, device)
    print("Measuring image residuals", flush=True)
    residual_train = measurements(args.data_root, train, np)
    residual_val = measurements(args.data_root, val, np)
    clip_scaler = StandardScaler().fit(clip_train)
    residual_scaler = StandardScaler().fit(residual_train)
    clip_train, clip_val = clip_scaler.transform(clip_train), clip_scaler.transform(clip_val)
    residual_train, residual_val_std = residual_scaler.transform(residual_train), residual_scaler.transform(residual_val)
    labels = np.array([row["label"] == "fake" for row in train])
    report = {}
    args.out.mkdir(parents=True, exist_ok=False)

    for name, x_train, x_val in (
        ("clip", clip_train, clip_val),
        ("residual", residual_train, residual_val_std),
        ("clip_residual", np.column_stack((clip_train, residual_train)), np.column_stack((clip_val, residual_val_std))),
    ):
        classifier = LogisticRegression(max_iter=1000, random_state=42).fit(x_train, labels)
        result = np.where(classifier.predict(x_val), "fake", "real")
        report[name] = metrics(val, result)
        print(name, report[name]["overall"], flush=True)
        if name == "clip_residual":
            width = clip_val.shape[1]
            clip_scores = clip_val @ classifier.coef_[0, :width]
            residual_scores = residual_val_std * classifier.coef_[0, width:]
            intercept = float(classifier.intercept_[0])
            np.testing.assert_allclose(
                intercept + clip_scores + residual_scores.sum(axis=1),
                classifier.decision_function(x_val),
                rtol=1e-5, atol=1e-5,
            )
            with (args.out / "explanations.jsonl").open("w", encoding="utf-8") as handle:
                for index, row in enumerate(val):
                    explanation = {
                        "sample_id": row["sample_id"], "task": row["task"], "prediction": result[index],
                        "intercept": intercept, "clip_logit": float(clip_scores[index]),
                        "residual_logit": float(residual_scores[index].sum()),
                        "residual_features": {
                            feature: {"value": float(value), "fake_logit_contribution": float(score)}
                            for feature, value, score in zip(FEATURES, residual_val[index], residual_scores[index])
                        },
                    }
                    handle.write(json.dumps(explanation) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
