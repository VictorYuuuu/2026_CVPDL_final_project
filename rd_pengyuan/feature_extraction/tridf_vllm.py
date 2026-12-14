#!/usr/bin/env python3
"""TriDF image-modality inference with vLLM, faithful to the official Qwen3VLWrapper path.

Official path (3_Benchmark/inference/wrappers/qwen.py, Qwen3VLWrapper.generate):
  messages = [system(hint)?] + user[image(file://abs), text(strip_modality_tags(prompt))]
  text     = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
  images   = qwen_vl_utils.process_vision_info(messages)[0]      # same pre-resize as official
  greedy decoding (temperature 0) with the per-task max_new_tokens of the official CLIs.
Outputs use the official layouts so the official scorers run unchanged; each record also
stores first-token logprobs (TF/MC) or decision-token logprobs (Type-B) for calibration.

Modes
  typeb  : Type-B OEQ (real+fake, DETECTION_SYSTEM_HINT, 256 tokens) + forced "Likely" scoring pass
  typea  : Type-A OEQ (fake only, no system hint, 512 tokens)
  tf     : perception TF questions (TF SYSTEM_HINT, 512 tokens)
  mc     : perception MC questions (MC SYSTEM_HINT, 512 tokens)
  artq   : per-(sample, artifact) yes/no scoring for every image sample (real+fake), 1 token
  locq   : per-(sample, artifact, location) yes/no scoring for MC location options, 1 token

【預估時間】(.111 RTX 3090 單卡，Qwen3-VL-8B bf16，影像平均 ~1K 視覺 token 估計；實際以冒煙測試為準)
  typeb ~2.8K 筆 × 256 token：約 40-70 分鐘；typea ~1.4K 筆 × 512 token：約 30-60 分鐘
  tf 7.5K 題、mc 9.0K 題（同圖共用前綴快取）：各約 15-40 分鐘
  artq ~2.8K 圖 × ~19 偽影：約 20-40 分鐘；locq 依題數約 20-40 分鐘
  佔用：只用 .111 一張 GPU（CUDA_VISIBLE_DEVICES 由啟動腳本指定）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TRIDF = Path(os.environ.get("TRIDF_ROOT", Path.home() / "tridf" / "TriDF"))
sys.path.insert(0, str(TRIDF / "3_Benchmark"))

IMG_TASKS = [
    "img_editing",
    "img_face_swapping",
    "img_facial_attribute",
    "img_generation",
    "img_id_preserving_generation",
]

# The 16 artifact columns of the image ground truth (2_GT_Final/img_*.csv); the mapping taxonomy's
# "Unnatural Gaze or Blinking" never occurs in image GT and is therefore not queried.
IMAGE_ARTIFACTS = [
    "Blurriness", "Blockiness", "Noise", "Banding", "Color Inconsistency", "Blending Artifacts",
    "Lighting Inconsistency", "Unnatural Texture", "Reflection Inconsistency", "Shadow Inconsistency",
    "Spatial & Contact Incoherence", "Unrealistic Background", "Anatomical Inconsistency",
    "Unnatural Expressions", "Object Integrity Flaws", "Unrecognizable Text",
]
TF_ART_TEMPLATE = "Is there {art} in the image? (Answer yes if you think it is true, and answer no otherwise.)"
TF_LOC_TEMPLATE = ("Is the artifact '{art}' present in the {loc} in the image? "
                   "(Answer yes if you think it is true, and answer no otherwise.)")
TF_ANYLOC_TEMPLATE = ("Is there any visual artifact visible in the {loc} in the image? "
                      "(Answer yes if you think it is true, and answer no otherwise.)")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, model_path: str, max_model_len: int, gpu_util: float, max_num_seqs: int,
                 enforce_eager: bool = False, mm_max_pixels: Optional[int] = None):
        from transformers import AutoProcessor
        from vllm import LLM

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_util,
            max_num_seqs=max_num_seqs,
            limit_mm_per_prompt={"image": 1, "video": 0},
            enable_prefix_caching=True,
            enforce_eager=enforce_eager,
            mm_processor_kwargs=({"max_pixels": mm_max_pixels} if mm_max_pixels else None),
            seed=0,
        )
        self._img_cache: Dict[str, Any] = {}

    def build(self, image_path: str, text: str, system: Optional[str], assistant_prefix: str = "") -> Dict[str, Any]:
        """Replicates Qwen3VLWrapper._build_messages + apply_chat_template + process_vision_info."""
        from qwen_vl_utils import process_vision_info
        from inference.utils.text import strip_modality_tags

        uri = f"file://{Path(image_path).resolve()}"
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system.strip()}]})
        prompt = strip_modality_tags(text or "").strip() or "Please describe the provided content."
        messages.append({"role": "user", "content": [{"type": "image", "image": uri}, {"type": "text", "text": prompt}]})
        chat = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if uri not in self._img_cache:
            if len(self._img_cache) > 64:
                self._img_cache.clear()
            imgs, _ = process_vision_info(messages)
            self._img_cache[uri] = imgs[0]
        return {"prompt": chat + assistant_prefix, "multi_modal_data": {"image": self._img_cache[uri]}}

    def run(self, reqs: List[Dict[str, Any]], max_tokens: int, logprobs: int = 20):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=logprobs, seed=0)
        return self.llm.generate(reqs, sp, use_tqdm=False)


def top_logprobs(step) -> Dict[str, float]:
    """vLLM per-position logprob dict -> {decoded_token: logprob}."""
    out: Dict[str, float] = {}
    for _, lp in (step or {}).items():
        tok = lp.decoded_token if lp.decoded_token is not None else ""
        if tok not in out or lp.logprob > out[tok]:
            out[tok] = lp.logprob
    return out


def yes_no_logits(step) -> Tuple[Optional[float], Optional[float]]:
    """log P(yes), log P(no) summed over surface variants (yes/Yes/ yes ...) from the top-k."""
    tl = top_logprobs(step)
    py = [math.exp(v) for k, v in tl.items() if k.strip().lower() == "yes"]
    pn = [math.exp(v) for k, v in tl.items() if k.strip().lower() == "no"]
    ly = math.log(sum(py)) if py else None
    ln = math.log(sum(pn)) if pn else None
    return ly, ln


def chunks(xs: List[Any], n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# --------------------------------------------------------------------------- OEQ
def run_oeq(eng: Engine, mode: str, data_root: Path, out_root: Path, model_tag: str, limit: Optional[int], chunk: int):
    from inference.dataio.samples import ModelResponse

    if mode == "typeb":
        from inference.dataio.detection import DETECTION_SYSTEM_HINT as system
        from inference.dataio.detection import load_detection_task_samples as loader
        kw = dict(collect_name="collect.csv", include_real=True, real_collect_name="real_collect.csv")
        max_new = 256
    else:
        from inference.dataio.perception import PERCEPTION_SYSTEM_HINT as system
        from inference.dataio.perception import load_perception_task_samples as loader
        kw = dict(collect_name="collect.csv")
        max_new = 512
    model_dir = out_root / "models" / model_tag
    for task in IMG_TASKS:
        samples = loader(data_root / task, max_samples=limit, verify_media=True, **kw)
        todo = [s for s in samples if not (model_dir / task / f"{s.sample_id}.json").exists()]
        log(f"{mode} {task}: {len(samples)} samples, {len(todo)} to run")
        (model_dir / task).mkdir(parents=True, exist_ok=True)
        for part in chunks(todo, chunk):
            t0 = time.time()
            reqs = [eng.build(s.fake_path, s.prompt, system) for s in part]
            outs = eng.run(reqs, max_new)
            score = None
            if mode == "typeb":  # forced-prefix decision scoring: next token after "Likely"
                sreqs = [eng.build(s.fake_path, s.prompt, system, assistant_prefix="Likely") for s in part]
                score = eng.run(sreqs, 1)
            dt = (time.time() - t0) * 1000.0 / max(len(part), 1)
            for i, (s, o) in enumerate(zip(part, outs)):
                rec = ModelResponse(model_id=model_tag, sample=s, response=o.outputs[0].text,
                                    latency_ms=dt, system_hint=system).to_json()
                rec["backend"] = "vllm"
                rec["n_generated_tokens"] = len(o.outputs[0].token_ids)
                rec["n_prompt_tokens"] = len(o.prompt_token_ids)
                if score is not None:
                    tl = top_logprobs(score[i].outputs[0].logprobs[0])
                    rec["decision_top_logprobs"] = tl
                (model_dir / task / f"{s.sample_id}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
            log(f"  wrote {len(part)} ({dt:.0f} ms/sample)")


# --------------------------------------------------------------------------- TF / MC
def run_closed(eng: Engine, mode: str, data_root: Path, out_root: Path, model_tag: str, limit: Optional[int], chunk: int):
    if mode == "tf":
        from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT as system
        qdir = TRIDF / "3_Benchmark" / "benchmark_perception_tf"
        files = [qdir / f"{t}_questions.json" for t in IMG_TASKS]
    else:
        from inference.cli.run_perception_mc import SYSTEM_HINT as system
        qdir = TRIDF / "3_Benchmark" / "benchmark_perception_mc"
        files = [qdir / f"{t}.json" for t in IMG_TASKS]
    for qf in files:
        qs = json.loads(qf.read_text())
        if limit:
            qs = qs[:limit]
        out = out_root / model_tag / f"{qf.stem}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        if out.exists():
            done = {json.loads(l)["question_index"] for l in out.read_text().splitlines() if l.strip()}
        todo = [(i, q) for i, q in enumerate(qs) if i not in done]
        log(f"{mode} {qf.name}: {len(qs)} questions, {len(todo)} to run")
        todo.sort(key=lambda iq: iq[1]["sample_path"])  # group same image -> prefix-cache hits
        with out.open("a", encoding="utf-8") as fh:
            for part in chunks(todo, chunk):
                t0 = time.time()
                reqs = [eng.build(str(data_root / q["sample_path"]), q["question"], system) for _, q in part]
                outs = eng.run(reqs, 512)
                for (i, q), o in zip(part, outs):
                    rec = {"question_file": str(qf), "question_index": i, "sample_path": q["sample_path"],
                           "task": q.get("task"), "response": o.outputs[0].text, "backend": "vllm",
                           "first_top_logprobs": top_logprobs(o.outputs[0].logprobs[0]) if o.outputs[0].logprobs else {}}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                log(f"  wrote {len(part)} ({(time.time() - t0) * 1000 / len(part):.0f} ms/q)")


# --------------------------------------------------------------------------- yes/no scoring queries
def run_queries(eng: Engine, mode: str, data_root: Path, out_root: Path, model_tag: str, limit: Optional[int], chunk: int):
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT as system


    queries: List[Dict[str, Any]] = []
    if mode == "artq":  # every image sample (fake + real) x every image artifact
        from inference.dataio.detection import load_detection_task_samples

        for task in IMG_TASKS:
            samples = load_detection_task_samples(data_root / task, max_samples=limit, verify_media=False,
                                                  collect_name="collect.csv", include_real=True,
                                                  real_collect_name="real_collect.csv")
            for s in samples:
                for art in IMAGE_ARTIFACTS:
                    queries.append({"task": task, "label": s.label, "sample_id": s.sample_id,
                                    "media": s.relative_fake_path, "artifact": art, "location": None,
                                    "question": TF_ART_TEMPLATE.format(art=art)})
    else:  # MC location options -> (artifact | any artifact)-at-location yes/no
        qdir = TRIDF / "3_Benchmark" / "benchmark_perception_mc"
        seen = set()
        for t in IMG_TASKS:
            for q in json.loads((qdir / f"{t}.json").read_text())[: limit or None]:
                if q["question_type"] == "artifact":
                    continue
                art = q.get("target_artifact")  # None -> "any visual artifact" (location Type-1)
                for loc in q["options"]:
                    key = (q["sample_path"], art, loc)
                    if key in seen:
                        continue
                    seen.add(key)
                    text = (TF_LOC_TEMPLATE.format(art=art, loc=loc) if art else TF_ANYLOC_TEMPLATE.format(loc=loc))
                    queries.append({"task": t, "label": "fake", "media": q["sample_path"], "artifact": art,
                                    "location": loc, "question": text})
    out = out_root / model_tag / f"{mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["media"], r["artifact"], r["location"]))
    todo = [q for q in queries if (q["media"], q["artifact"], q["location"]) not in done]
    log(f"{mode}: {len(queries)} queries, {len(todo)} to run")
    todo.sort(key=lambda q: q["media"])
    with out.open("a", encoding="utf-8") as fh:
        for part in chunks(todo, chunk):
            t0 = time.time()
            reqs = [eng.build(str(data_root / q["media"]), q["question"], system) for q in part]
            outs = eng.run(reqs, 1)
            for q, o in zip(part, outs):
                ly, ln = yes_no_logits(o.outputs[0].logprobs[0])
                fh.write(json.dumps({**q, "lp_yes": ly, "lp_no": ln, "greedy": o.outputs[0].text}, ensure_ascii=False) + "\n")
            fh.flush()
            log(f"  wrote {len(part)} ({(time.time() - t0) * 1000 / len(part):.0f} ms/q)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["typeb", "typea", "tf", "mc", "artq", "locq"])
    ap.add_argument("--model", default=str(Path.home() / "tridf/models/Qwen/Qwen3-VL-8B-Instruct"))
    ap.add_argument("--model-tag", default="Qwen3-VL-8B-Instruct")
    ap.add_argument("--data-root", type=Path, default=TRIDF / "1_DATA")
    ap.add_argument("--runs", type=Path, default=Path.home() / "tridf/runs/inference")
    ap.add_argument("--limit", type=int, default=None, help="per task/file cap (smoke tests)")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--enforce-eager", action="store_true", help="skip CUDA graphs (saves memory on a shared GPU)")
    ap.add_argument("--mm-max-pixels", type=int, default=None,
                    help="processor max_pixels; set >= the largest pre-resized TriDF image so preprocessing is unchanged")
    args = ap.parse_args()

    model = Path(args.model)
    if model.name == "snapshots":
        model = sorted(model.iterdir())[-1]
    eng = Engine(str(model), args.max_model_len, args.gpu_util, args.max_num_seqs, args.enforce_eager, args.mm_max_pixels)
    sub = {"typeb": "typeb_oeq", "typea": "typea_oeq", "tf": "perception_tf", "mc": "perception_mc",
           "artq": "queries", "locq": "queries"}[args.mode]
    out_root = args.runs / sub
    t0 = time.time()
    if args.mode in ("typeb", "typea"):
        run_oeq(eng, args.mode, args.data_root, out_root, args.model_tag, args.limit, args.chunk)
    elif args.mode in ("tf", "mc"):
        run_closed(eng, args.mode, args.data_root, out_root, args.model_tag, args.limit, args.chunk)
    else:
        run_queries(eng, args.mode, args.data_root, out_root, args.model_tag, args.limit, args.chunk)
    log(f"DONE mode={args.mode} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
