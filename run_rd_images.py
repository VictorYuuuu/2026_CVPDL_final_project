"""Compare frozen DINOv2 features with Fourier or patch features on TriDF v1."""

import argparse
import json
from pathlib import Path


def fourier_features(image, np):
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    gray -= gray.mean()
    window = np.hanning(256)
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray * window[:, None] * window))) ** 2
    axis = (np.arange(256) - 128) / 128
    radius = np.hypot(axis[:, None], axis)
    bins = np.minimum((radius * 16).astype(int), 15)
    energy = np.bincount(bins.ravel(), weights=power.ravel(), minlength=16)
    return np.log1p(energy / max(energy.sum(), 1e-12) * 1000)


def extract(rows, args, model, processor, device):
    import numpy as np
    import torch
    from PIL import Image

    visual, spectral = [], []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        images = []
        for row in batch:
            with Image.open(args.data_root / row["relative_path"]) as source:
                image = source.convert("RGB")
            images.append(image)
            if args.extra == "fft":
                spectral.append(fourier_features(image, np))
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
            tokens = outputs.last_hidden_state
            embedding = outputs.pooler_output if getattr(args, "use_pooler", False) else tokens[:, 0]
            visual.append(embedding.float().cpu().numpy())
            if args.extra == "patch":
                patches = tokens[:, 1:].float()
                pooled = torch.cat((patches.mean(dim=1), patches.std(dim=1, unbiased=False)), dim=1)
                spectral.extend(pooled.cpu().numpy())
        if start == 0 or (start // args.batch_size + 1) % 10 == 0:
            print(f"Extracted {start + len(batch)}/{len(rows)} images", flush=True)
    return np.concatenate(visual), np.asarray(spectral)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--extra", choices=("fft", "patch"), default="fft")
    args = parser.parse_args()
    if args.batch_size < 1 or args.out.exists():
        parser.error("Use a positive batch size and a new output directory")

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoImageProcessor, AutoModel

    train, val = [
        [json.loads(line) for line in (args.manifests / filename).read_text(encoding="utf-8").splitlines() if line]
        for filename in ("train.jsonl", "validation.jsonl")
    ]
    if {row["label"] for row in train} != {"real", "fake"} or not val:
        parser.error("Expected both training classes and a nonempty validation set")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device}", flush=True)
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    visual_train, extra_train = extract(train, args, model, processor, device)
    visual_val, extra_val = extract(val, args, model, processor, device)

    visual_scaler = StandardScaler().fit(visual_train)
    extra_scaler = StandardScaler().fit(extra_train)
    visual_train, visual_val = visual_scaler.transform(visual_train), visual_scaler.transform(visual_val)
    extra_train, extra_val = extra_scaler.transform(extra_train), extra_scaler.transform(extra_val)
    labels = [row["label"] for row in train]
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    for name, x_train, x_val in (
        ("dino", visual_train, visual_val),
        (f"dino_{args.extra}", np.column_stack((visual_train, extra_train)),
         np.column_stack((visual_val, extra_val))),
    ):
        classifier = LogisticRegression(max_iter=1000, random_state=42).fit(x_train, labels)
        predictions = classifier.predict(x_val)
        report[name] = metrics(val, predictions)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for row, label in zip(val, predictions):
                response = "Likely Authentic" if label == "real" else "Likely Manipulated"
                output.write(json.dumps({"task": row["task"], "sample_id": row["sample_id"], "response": response}) + "\n")

    rendered = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
