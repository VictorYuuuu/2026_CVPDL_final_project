"""Compare a frozen vision encoder and forensic features with two fusion methods."""

import argparse
import json
from pathlib import Path

from run_rd_forensics import measure
from run_rd_images import extract, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--encoder", choices=("clip", "siglip"), default="clip")
    parser.add_argument("--joint-only", action="store_true", help="Evaluate only the frozen joint-feature method")
    parser.add_argument("--try-dino", action="store_true", help="Add DINOv2 comparisons on validation")
    parser.add_argument("--dino-grid", action="store_true", help="Compare prespecified feature weights on validation")
    parser.add_argument("--compare-classifiers", action="store_true", help="Compare different classifiers on validation")
    parser.add_argument("--svm-grid", action="store_true", help="Compare fixed SVM candidates on validation")
    parser.add_argument("--svm-kernels", action="store_true", help="Compare alternative SVM kernels on validation")
    parser.add_argument("--frozen-rbf", action="store_true", help="Evaluate only the selected 90.05% RBF SVM")
    parser.add_argument("--alternative-models", action="store_true", help="Compare alternative classifiers on validation")
    parser.set_defaults(extra="none")
    args = parser.parse_args()
    if args.out.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and a positive batch size")
    if args.frozen_rbf and (args.try_dino or args.dino_grid or args.compare_classifiers or args.svm_grid or args.svm_kernels or args.alternative_models):
        parser.error("The frozen RBF method is evaluated without other candidates")

    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoImageProcessor, CLIPVisionModel, SiglipVisionModel

    train, val = [
        [json.loads(line) for line in (args.manifests / name).read_text(encoding="utf-8").splitlines() if line]
        for name in ("train.jsonl", "validation.jsonl")
    ]
    model_id, model_class = {
        "clip": ("openai/clip-vit-base-patch32", CLIPVisionModel),
        "siglip": ("google/siglip-base-patch16-224", SiglipVisionModel),
    }[args.encoder]
    args.use_pooler = args.encoder == "siglip"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    model = model_class.from_pretrained(model_id).to(device).eval()
    clip_train, _ = extract(train, args, model, processor, device)
    clip_val, _ = extract(val, args, model, processor, device)
    del model
    print("Measuring forensic features", flush=True)
    forensic = []
    for row in train + val:
        groups = measure(args.data_root / row["relative_path"], np)
        forensic.append([value for group in groups.values() for value in group.values()])
    forensic = np.asarray(forensic, dtype=np.float64)
    clip_scaler = StandardScaler().fit(clip_train)
    pixel_scaler = StandardScaler().fit(forensic[:len(train)])
    clip_train, clip_val = clip_scaler.transform(clip_train), clip_scaler.transform(clip_val)
    pixel_train = pixel_scaler.transform(forensic[:len(train)])
    pixel_val = pixel_scaler.transform(forensic[len(train):])
    labels = [row["label"] == "fake" for row in train]

    def fit(features):
        return LogisticRegression(max_iter=1000, random_state=42).fit(features, labels)

    joint = fit(np.column_stack((clip_train, pixel_train)))
    width = clip_val.shape[1]
    joint_clip = clip_val @ joint.coef_[0, :width]
    joint_pixel = pixel_val @ joint.coef_[0, width:]
    joint_intercept = float(joint.intercept_[0])

    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    zeros = np.zeros(len(val))
    variants = []
    if not args.joint_only:
        clip_logit = fit(clip_train).decision_function(clip_val)
        pixel_logit = fit(pixel_train).decision_function(pixel_val)
        variants.extend(((args.encoder, clip_logit, zeros, 0), ("pixels", zeros, pixel_logit, 0),
                         ("equal_logit_ensemble", clip_logit / 2, pixel_logit / 2, 0)))
    variants.append(("joint_features", joint_clip, joint_pixel, joint_intercept))
    unpartitioned = []
    if args.try_dino or args.dino_grid or args.compare_classifiers or args.svm_grid or args.svm_kernels or args.frozen_rbf or args.alternative_models:
        from transformers import AutoModel

        dino_id = "facebook/dinov2-small"
        print(f"Extracting {dino_id} features", flush=True)
        dino_processor = AutoImageProcessor.from_pretrained(dino_id, use_fast=False)
        dino_model = AutoModel.from_pretrained(dino_id).to(device).eval()
        args.use_pooler = False
        dino_train, _ = extract(train, args, dino_model, dino_processor, device)
        dino_val, _ = extract(val, args, dino_model, dino_processor, device)
        dino_scaler = StandardScaler().fit(dino_train)
        dino_train, dino_val = dino_scaler.transform(dino_train), dino_scaler.transform(dino_val)
        configs = [("clip_dino_pixels", 1.0, 1.0, 1.0, None),
                   ("clip_dino_pixels_stronger_l2", 0.1, 1.0, 1.0, None),
                   ("clip_dino_pixels_weaker_l2", 10.0, 1.0, 1.0, None)]
        if args.dino_grid:
            configs.extend([
                ("c_003", 0.03, 1.0, 1.0, None),
                ("c_005", 0.05, 1.0, 1.0, None),
                ("c_02", 0.2, 1.0, 1.0, None),
                ("c_03", 0.3, 1.0, 1.0, None),
                ("dino_half", 0.1, 0.5, 1.0, None),
                ("dino_double", 0.1, 2.0, 1.0, None),
                ("pixel_half", 0.1, 1.0, 0.5, None),
                ("pixel_double", 0.1, 1.0, 2.0, None),
                ("pixel_quadruple", 0.1, 1.0, 4.0, None),
                ("balanced_classes", 0.1, 1.0, 1.0, "balanced"),
            ])
        if (args.compare_classifiers or args.svm_grid or args.svm_kernels) and not (args.try_dino or args.dino_grid):
            configs = [("pixel_quadruple_reference", 0.1, 1.0, 4.0, None)]
        if args.frozen_rbf or args.alternative_models:
            configs = []
            variants.clear()
        for name, strength, dino_scale, pixel_scale, class_weight in configs:
            enc_train = np.column_stack((clip_train, dino_train * dino_scale))
            enc_val = np.column_stack((clip_val, dino_val * dino_scale))
            candidate = LogisticRegression(C=strength, max_iter=1000, random_state=42, class_weight=class_weight)
            candidate.fit(np.column_stack((enc_train, pixel_train * pixel_scale)), labels)
            encoder_width = enc_val.shape[1]
            variants.append((name, enc_val @ candidate.coef_[0, :encoder_width],
                             (pixel_val * pixel_scale) @ candidate.coef_[0, encoder_width:], float(candidate.intercept_[0])))
        if args.compare_classifiers:
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.neural_network import MLPClassifier
            from sklearn.preprocessing import normalize
            from sklearn.svm import SVC

            features_train = np.column_stack((clip_train, dino_train, 4 * pixel_train))
            features_val = np.column_stack((clip_val, dino_val, 4 * pixel_val))
            for name, classifier in (
                ("rbf_svm", SVC(C=3, gamma="scale")),
                ("shrinkage_lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                ("small_mlp", MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01, max_iter=250,
                                            early_stopping=True, random_state=42)),
            ):
                print(f"Fitting {name}", flush=True)
                classifier.fit(features_train, labels)
                if hasattr(classifier, "decision_function"):
                    scores = classifier.decision_function(features_val)
                else:
                    probability = classifier.predict_proba(features_val)[:, 1].clip(1e-12, 1 - 1e-12)
                    scores = np.log(probability / (1 - probability))
                unpartitioned.append((name, scores))

            norm_enc_train = np.column_stack([normalize(block) * np.sqrt(block.shape[1])
                                              for block in (clip_train, dino_train)])
            norm_enc_val = np.column_stack([normalize(block) * np.sqrt(block.shape[1])
                                            for block in (clip_val, dino_val)])
            normalized = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
            normalized.fit(np.column_stack((norm_enc_train, 4 * pixel_train)), labels)
            width = norm_enc_val.shape[1]
            variants.append(("normalized_embeddings", norm_enc_val @ normalized.coef_[0, :width],
                             (4 * pixel_val) @ normalized.coef_[0, width:], float(normalized.intercept_[0])))
        if args.svm_grid:
            from sklearn.preprocessing import normalize
            from sklearn.svm import SVC

            for name, c, gamma_factor, dino_weight, pixel_weight, unit_norm in (
                ("rbf_reference", 3, 1.0, 1.0, 4, False),
                ("rbf_c_1", 1, 1.0, 1.0, 4, False),
                ("rbf_c_10", 10, 1.0, 1.0, 4, False),
                ("rbf_gamma_half", 3, 0.5, 1.0, 4, False),
                ("rbf_gamma_double", 3, 2.0, 1.0, 4, False),
                ("rbf_pixels_2", 3, 1.0, 1.0, 2, False),
                ("rbf_pixels_6", 3, 1.0, 1.0, 6, False),
                ("rbf_pixels_8", 3, 1.0, 1.0, 8, False),
                ("rbf_dino_1_5", 3, 1.0, 1.5, 4, False),
                ("rbf_unit_embeddings", 3, 1.0, 1.0, 4, True),
            ):
                def embedding(block):
                    return normalize(block) * np.sqrt(block.shape[1]) if unit_norm else block

                x_train = np.column_stack((embedding(clip_train), dino_weight * embedding(dino_train),
                                           pixel_weight * pixel_train))
                x_val = np.column_stack((embedding(clip_val), dino_weight * embedding(dino_val),
                                         pixel_weight * pixel_val))
                gamma = gamma_factor / (x_train.shape[1] * x_train.var())
                svm = SVC(C=c, gamma=gamma).fit(x_train, labels)
                unpartitioned.append((name, svm.decision_function(x_val)))
        if args.svm_kernels or args.frozen_rbf:
            from sklearn.metrics.pairwise import rbf_kernel
            from sklearn.svm import SVC

            train_blocks = (clip_train, dino_train, pixel_train)
            val_blocks = (clip_val, dino_val, pixel_val)
            selected = ("rbf_pixels_5_c6", 5, 6, None, None)
            settings = (selected,) if args.frozen_rbf else (
                ("svm_8955_reference", 6, 3, None, None),
                selected,
                ("rbf_pixels_6_c10", 6, 10, None, None),
                ("rbf_pixels_7_c6", 7, 6, None, None),
                ("rbf_balanced_pixels_6", 6, 3, "balanced", None),
                ("rbf_clipped_pixels_6", 6, 3, None, 4),
            )
            for name, pixel_weight, c, class_weight, limit in settings:
                transform = lambda block: np.clip(block, -limit, limit) if limit is not None else block
                train_features = np.column_stack((*map(transform, train_blocks[:2]), pixel_weight * transform(pixel_train)))
                val_features = np.column_stack((*map(transform, val_blocks[:2]), pixel_weight * transform(pixel_val)))
                model = SVC(C=c, gamma="scale", class_weight=class_weight).fit(train_features, labels)
                unpartitioned.append((name, model.decision_function(val_features)))

        if args.svm_kernels:
            from sklearn.svm import SVC

            for name, pixel_weight, c, gamma_factor in (
                ("rbf_pixels_4_c6", 4, 6, 1.0),
                ("rbf_pixels_5_c3", 5, 3, 1.0),
                ("rbf_pixels_5_c12", 5, 12, 1.0),
                ("rbf_pixels_5_wider", 5, 6, 0.6),
                ("rbf_pixels_5_narrower", 5, 6, 1.4),
                ("rbf_pixels_6_c6_wider", 6, 6, 0.6),
            ):
                x_train = np.column_stack((clip_train, dino_train, pixel_weight * pixel_train))
                x_val = np.column_stack((clip_val, dino_val, pixel_weight * pixel_val))
                gamma = gamma_factor / (x_train.shape[1] * x_train.var())
                svm = SVC(C=c, gamma=gamma).fit(x_train, labels)
                unpartitioned.append((name, svm.decision_function(x_val)))

            kernels = []
            for train_block, val_block in zip(train_blocks, val_blocks):
                gamma = 1.0 / (train_block.shape[1] * train_block.var())
                kernels.append((rbf_kernel(train_block, gamma=gamma), rbf_kernel(val_block, train_block, gamma=gamma)))
            for name, weights, c in (
                ("additive_kernel_equal", (1, 1, 1), 3),
                ("additive_kernel_pixel_double", (1, 1, 2), 6),
                ("additive_kernel_clip_double", (2, 1, 2), 6),
            ):
                kernel_train, kernel_val = [sum(w * pair[i] for w, pair in zip(weights, kernels)) / sum(weights)
                                            for i in range(2)]
                model = SVC(C=c, kernel="precomputed").fit(kernel_train, labels)
                unpartitioned.append((name, model.decision_function(kernel_val)))
        if args.alternative_models:
            from sklearn.cross_decomposition import PLSRegression
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.kernel_ridge import KernelRidge
            from sklearn.svm import SVC

            x_train = np.column_stack((clip_train, dino_train, 5 * pixel_train))
            x_val = np.column_stack((clip_val, dino_val, 5 * pixel_val))
            targets = np.where(labels, 1.0, -1.0)
            svm = SVC(C=6, gamma="scale").fit(x_train, labels)
            svm_scores = svm.decision_function(x_val)
            unpartitioned.append(("svm_reference", svm_scores))

            pls = PLSRegression(n_components=12, scale=False).fit(x_train, targets)
            head = fit(pls.transform(x_train))
            unpartitioned.append(("pls_logistic", head.decision_function(pls.transform(x_val))))

            forest = RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features=0.25,
                                            n_jobs=2, random_state=42).fit(x_train, labels)
            unpartitioned.append(("random_forest", forest.predict_proba(x_val)[:, 1] - 0.5))

            gamma = 1.0 / (x_train.shape[1] * x_train.var())
            ridge = KernelRidge(alpha=0.3, kernel="rbf", gamma=gamma).fit(x_train, targets)
            ridge_scores = ridge.predict(x_val)
            unpartitioned.append(("rbf_kernel_ridge", ridge_scores))
            svm_scale = svm.decision_function(x_train).std()
            ridge_scale = ridge.predict(x_train).std()
            unpartitioned.append(("svm_ridge_ensemble", svm_scores / svm_scale + ridge_scores / ridge_scale))
    scores = [(name, clip_part + pixel_part + intercept, clip_part, pixel_part, intercept)
              for name, clip_part, pixel_part, intercept in variants]
    scores.extend((name, values, [None] * len(val), [None] * len(val), None)
                  for name, values in unpartitioned)
    for name, logits, clip_part, pixel_part, intercept in scores:
        prediction = np.where(logits > 0, "fake", "real")
        report[name] = metrics(val, prediction)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row, label, clip, pixel, logit in zip(val, prediction, clip_part, pixel_part, logits):
                record = {"sample_id": row["sample_id"], "task": row["task"],
                          "response": "Likely Manipulated" if label == "fake" else "Likely Authentic",
                          "decision_score": float(logit)}
                if intercept is not None:
                    record.update(encoder_logit_contribution=float(clip), pixel_logit_contribution=float(pixel),
                                  intercept=intercept, fake_logit=float(logit))
                handle.write(json.dumps(record) + "\n")
        print(name, report[name], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
