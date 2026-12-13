"""Compare Qwen and a fixed SVM with gated Qwen explanations on v1 validation."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    indexed = {(row["task"], row["sample_id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Repeated task/sample key in {path}")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "rd", "baseline", "mapper", "out", "gt"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--reuse-mapping", type=Path)
    parser.add_argument("--expected-size", type=int, default=201)
    parser.add_argument("--annotated-only", action="store_true", help="Map only images eligible for artifact scoring")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from inference.cal_score import CoverCalculator
    from inference.eval_accuracy import get_prediction
    from inference.runner.eval_hallucination_from_analysis_text import mapping_prompt
    from inference.runner.vote_parser_robustness import ARTIFACTS, parse_artifact_map

    manifest = read_jsonl(args.manifest)
    rd = read_jsonl(args.rd)
    baseline = {}
    for file in sorted(args.baseline.glob("img_*.json")):
        for record in json.loads(file.read_text(encoding="utf-8")):
            sample = record["sample"]
            key = (sample["task"], sample["relative_fake_path"])
            if key in baseline or key not in manifest or sample["label"] != manifest[key]["label"]:
                raise ValueError(f"Invalid baseline sample: {key}")
            baseline[key] = record
    if len(manifest) != args.expected_size or manifest.keys() != rd.keys() or manifest.keys() != baseline.keys():
        raise ValueError(f"Expected every method to cover the same {args.expected_size} images")

    gt_paths = set()
    for task in sorted({task for task, _ in manifest}):
        with (args.gt / f"{task}.csv").open(encoding="utf-8-sig", newline="") as handle:
            gt_paths.update((task, row["sample_path"].strip()) for row in csv.DictReader(handle))
    annotated = set(manifest) & gt_paths
    print(f"Identical validation: {len(manifest)}, with path-matched annotations: {len(annotated)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.mapper, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    reserve = 2 * 1024**3
    max_memory = {i: max(torch.cuda.mem_get_info(i)[0] - reserve, 0) for i in range(torch.cuda.device_count())}
    model = AutoModelForCausalLM.from_pretrained(
        args.mapper, dtype=torch.bfloat16, local_files_only=True, device_map="auto", max_memory=max_memory,
    ).eval()
    keys = list(manifest)
    mapping_keys = [key for key in keys if not args.annotated_only or key in annotated]
    mapped = {}
    previous = {}
    if args.reuse_mapping:
        for line in args.reuse_mapping.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["mapping"]:
                previous[(record["task"], record["sample_path"])] = record
    pending = [key for key in mapping_keys if key not in previous]
    with (args.out / "mapping.jsonl").open("w", encoding="utf-8") as handle:
        for key in mapping_keys:
            if key in previous:
                mapped[key] = previous[key]["mapping"]
                handle.write(json.dumps(previous[key]) + "\n")
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            format_hint = ("\nReturn only a JSON object with the following exact keys and boolean values: "
                           + json.dumps(list(ARTIFACTS))) if args.reuse_mapping else ""
            chats = [tokenizer.apply_chat_template(
                [{"role": "user", "content": mapping_prompt.format(RESPONSE=baseline[key]["response"] or "") + format_hint}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) for key in batch]
            inputs = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            responses = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for key, response in zip(batch, responses):
                mapped[key] = parse_artifact_map(response)
                handle.write(json.dumps({"task": key[0], "sample_path": key[1], "mapping": mapped[key],
                                         "mapper_response": response}) + "\n")
            handle.flush()
            print(f"Mapped {len(mapped)}/{len(mapping_keys)}", flush=True)

    empty_mappings = sum(not value for value in mapped.values())
    if empty_mappings:
        raise ValueError(f"{empty_mappings} mapper responses could not be parsed; refusing to count them as no findings")

    grouped = defaultdict(list)
    with (args.out / "rd-explanations.jsonl").open("w", encoding="utf-8") as handle:
        for key in keys:
            detector = rd[key]["response"]
            rd_fake = detector == "Likely Manipulated"
            if detector not in {"Likely Manipulated", "Likely Authentic"}:
                raise ValueError(f"Invalid RD prediction: {key}")
            source = baseline[key]["response"] or ""
            explanation = re.sub(r"^\s*likely (?:authentic|manipulated)\b[.\s:]*", "", source, flags=re.I) if rd_fake else ""
            handle.write(json.dumps({"task": key[0], "sample_path": key[1], "response": detector,
                                     "analysis_text": explanation, "explanation_source": "Qwen3-VL-8B-Instruct"}) + "\n")
            for name, prediction, keep in (("qwen", get_prediction(baseline[key]), True), ("rd_svm_qwen", detector, rd_fake)):
                grouped[name, key[0]].append({"question_id": key[1], "sample_path": key[1],
                                               "source_label": manifest[key]["label"], "detection_prediction": prediction,
                                               **{art: keep and mapped.get(key, {}).get(art, False) for art in ARTIFACTS}})

    eval_root = args.out / "evaluation"
    for (name, task), rows in grouped.items():
        destination = eval_root / "image" / "typeb_oeq" / "models" / name / f"{task}.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    calculator = CoverCalculator(eval_root=eval_root, gt_root=args.gt, modalities=["image"], models=None,
                                 benchmark_tasks=["typeb_oeq"], benchmark_aliases=None,
                                 output_path=args.out / "metrics.csv", verbose=True)
    summary = calculator.run()
    if len(summary) != 2 or any(row["processed_samples"] != len(annotated) for row in summary):
        raise ValueError(f"Scorer did not join the expected number of annotation rows: {summary}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
