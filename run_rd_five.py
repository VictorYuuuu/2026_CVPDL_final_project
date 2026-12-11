"""Run five TriDF image classifiers in order on identical train/val manifests."""

import argparse
import json
from pathlib import Path

from run_rd_images import extract, metrics


def residual_features(image, np):
    from PIL import ImageFilter

    gray = image.convert("L").resize((256, 256))
    values = np.asarray(gray, dtype=np.float32)
    features = []
    for radius in (0.7, 1.5, 3.0):
        blurred = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
        residual = np.abs(values - blurred)
        for y in range(0, 256, 64):
            for x in range(0, 256, 64):
                patch = residual[y:y + 64, x:x + 64]
                features.append((patch.mean(), patch.std(), *np.percentile(patch, (75, 95, 99))))
    return np.sort(np.asarray(features).reshape(3, 16, 5), axis=1).ravel()


def handcrafted(root, rows, feature, np):
    from PIL import Image

    result = []
    for row in rows:
        with Image.open(root / row["relative_path"]) as image:
            result.append(feature(image, np))
    return np.stack(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel

    train, val = [
        [json.loads(line) for line in (args.manifests / filename).read_text(encoding="utf-8").splitlines() if line]
        for filename in ("train.jsonl", "validation.jsonl")
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    labels = [row["label"] for row in train]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {}

    def evaluate(name, features_train, features_val):
        scaler = StandardScaler().fit(features_train)
        classifier = LogisticRegression(max_iter=1000, random_state=42)
        classifier.fit(scaler.transform(features_train), labels)
        prediction = classifier.predict(scaler.transform(features_val))
        report[name] = metrics(val, prediction)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row, label in zip(val, prediction):
                response = "Likely Authentic" if label == "real" else "Likely Manipulated"
                handle.write(json.dumps({"task": row["task"], "sample_id": row["sample_id"], "response": response}) + "\n")
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(name, report[name]["overall"], flush=True)

    args.extra = "fft"
    print(f"1/5 DINOv2 on {device}", flush=True)
    identifier = "facebook/dinov2-small"
    processor = AutoImageProcessor.from_pretrained(identifier, use_fast=False)
    model = AutoModel.from_pretrained(identifier).to(device).eval()
    dino_train, fft_train = extract(train, args, model, processor, device)
    dino_val, fft_val = extract(val, args, model, processor, device)
    evaluate("dino", dino_train, dino_val)
    del model

    print("2/5 CLIP", flush=True)
    identifier = "openai/clip-vit-base-patch32"
    processor = AutoImageProcessor.from_pretrained(identifier, use_fast=False)
    model = CLIPVisionModel.from_pretrained(identifier).to(device).eval()
    # Extract the same CLS representation without recomputing Fourier features.
    args.extra = "none"
    clip_train, _ = extract(train, args, model, processor, device)
    clip_val, _ = extract(val, args, model, processor, device)
    evaluate("clip", clip_train, clip_val)
    del model

    print("3/5 Fourier spectrum", flush=True)
    evaluate("fft", fft_train, fft_val)

    print("4/5 Spatial residual", flush=True)
    evaluate("residual", handcrafted(args.data_root, train, residual_features, np),
             handcrafted(args.data_root, val, residual_features, np))

    print("5/5 DINOv2 + Fourier spectrum", flush=True)
    evaluate("dino_fft", np.column_stack((dino_train, fft_train)), np.column_stack((dino_val, fft_val)))


if __name__ == "__main__":
    main()
