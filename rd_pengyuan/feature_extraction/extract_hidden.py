#!/usr/bin/env python3
"""Readout-ladder extraction from a frozen Qwen3-VL-8B (rungs 2 and 3 from the same forward pass).

Per image sample (official Type-B sample list: fake + real, image tasks):
  D) detection prompt  = official Type-B messages (DETECTION_SYSTEM_HINT + image + prompt) + assistant prefix "Likely"
       -> first-token logprobs of " Authentic" / " Manipulated"          (rung 2: output probability)
       -> last-token hidden state and image-token mean at LAYERS          (rung 3: hidden-state readout)
  A) artifact queries  = official TF format (TF SYSTEM_HINT + image + "Is there {art} in the image? ...")
       -> first-token logprobs of yes / no                                (rung 2)
       -> last-token hidden state at LAYERS                               (rung 3)
Preprocessing = official Qwen3VLWrapper path (qwen_vl_utils.process_vision_info + processor chat template).
Left padding + logits_to_keep=1, hooks keep only the reduced states -> no full-vocab logits, no full hidden-state stacks.

【預估時間】每張影像 18 個序列（1 偵測＋16 偽影問句）。bf16 @ 3090 或 FP8 @ 6000 Ada（共用）約 1.5-4 秒／張，
           約 2.6K 張 → 1-3 小時；先用 --limit 跑冒煙測試量實際速度。只用一張 GPU。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

TRIDF = Path.home() / "tridf" / "TriDF"
sys.path.insert(0, str(TRIDF / "3_Benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tridf_vllm import IMAGE_ARTIFACTS, IMG_TASKS, TF_ART_TEMPLATE  # noqa: E402

LAYERS_DEFAULT = "12,18,24,30,36"


def messages(path: str, system: str | None, text: str):
    from inference.utils.text import strip_modality_tags
    m = []
    if system:
        m.append({"role": "system", "content": [{"type": "text", "text": system.strip()}]})
    m.append({"role": "user", "content": [{"type": "image", "image": f"file://{Path(path).resolve()}"},
                                          {"type": "text", "text": strip_modality_tags(text).strip()}]})
    return m


class Extractor:
    def __init__(self, model_dir: Path, layers, device="cuda:0"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa").eval()
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.proc.tokenizer.padding_side = "left"
        self.dev = device
        self.layers = layers
        dec = self.model.model.language_model.layers
        self.n_layers = len(dec)
        self.buf = {}
        self.img_mask = None
        for li in layers:  # hidden state after decoder layer li (1-based, matches hidden_states[li])
            dec[li - 1].register_forward_hook(self._hook(li))
        tok = self.proc.tokenizer
        first = lambda s: tok.encode(s, add_special_tokens=False)[0]
        self.tid = {"yes": [first("yes"), first("Yes")], "no": [first("no"), first("No")],
                    "auth": [first(" Authentic")], "manip": [first(" Manipulated")]}
        assert self.tid["auth"][0] != self.tid["manip"][0]
        self.image_token_id = self.model.config.image_token_id

    def _hook(self, li):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            self.buf[("last", li)] = h[:, -1, :].float().cpu()
            if self.img_mask is not None:
                m = self.img_mask.to(h.dtype).unsqueeze(-1)
                self.buf[("img", li)] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu()
        return f

    @torch.inference_mode()
    def run(self, msgs, prefixes, want_img: bool):
        from qwen_vl_utils import process_vision_info
        texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + p
                 for m, p in zip(msgs, prefixes)]
        imgs = [process_vision_info(m)[0][0] for m in msgs]
        enc = self.proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(self.dev)
        self.img_mask = (enc["input_ids"] == self.image_token_id) if want_img else None
        self.buf = {}
        out = self.model(**enc, logits_to_keep=1, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1).cpu()
        n_img = (enc["input_ids"] == self.image_token_id).sum(1).cpu().numpy()
        last = torch.stack([self.buf[("last", li)] for li in self.layers], 1)          # [B, L, D]
        img = torch.stack([self.buf[("img", li)] for li in self.layers], 1) if want_img else None
        return lp, last, img, n_img


def extract_samples(ex: "Extractor", ss, batch: int = 6, token_budget: int = 9000, log_every: int = 25, tag: str = ""):
    """Per-sample rung-2/3 extraction (shared by the readout ladder and the LoRA control's R4 scoring)."""
    from inference.dataio.detection import DETECTION_PROMPTS, DETECTION_SYSTEM_HINT
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT as TF_HINT
    R = {k: [] for k in ("det_lp", "det_last", "det_img", "art_lp", "art_last", "n_img")}
    t0 = time.time()
    for n, s in enumerate(ss):
        lp, last, img, nimg = ex.run([messages(s.fake_path, DETECTION_SYSTEM_HINT, DETECTION_PROMPTS["image"])],
                                     ["Likely"], want_img=True)
        R["det_lp"].append([lp[0, ex.tid["auth"]].logsumexp(0).item(), lp[0, ex.tid["manip"]].logsumexp(0).item()])
        R["det_last"].append(last[0].half().numpy()); R["det_img"].append(img[0].half().numpy()); R["n_img"].append(int(nimg[0]))
        alp, alast = [], []
        bsz = max(1, min(batch, token_budget // (int(nimg[0]) + 320)))
        for i in range(0, len(IMAGE_ARTIFACTS), bsz):
            arts = IMAGE_ARTIFACTS[i:i + bsz]
            lp, last, _, _ = ex.run([messages(s.fake_path, TF_HINT, TF_ART_TEMPLATE.format(art=x)) for x in arts],
                                    [""] * len(arts), want_img=False)
            alp += [[lp[j, ex.tid["yes"]].logsumexp(0).item(), lp[j, ex.tid["no"]].logsumexp(0).item()] for j in range(len(arts))]
            alast.append(last.half().numpy())
        R["art_lp"].append(alp); R["art_last"].append(np.concatenate(alast, 0))
        if log_every and n % log_every == 0:
            el = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[hidden] {tag} {n + 1}/{len(ss)}  {el / (n + 1):.2f} s/sample  img_tokens={int(nimg[0])}  "
                  f"batch={bsz}  mem={mem:.1f} GiB", flush=True)
    return R


def save_npz(dst: Path, ss, layers, R) -> None:
    np.savez(dst, ids=np.array([s.sample_id for s in ss]), rel=np.array([s.relative_fake_path for s in ss]),
             label=np.array([int(s.label == "fake") for s in ss]), task=np.array([s.task for s in ss]),
             layers=np.array(layers), artifacts=np.array(IMAGE_ARTIFACTS),
             **{k: np.asarray(v) for k, v in R.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path.home() / "tridf/models/Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--precision-tag", required=True, help="output sub-folder, e.g. bf16_A / bf16_B")
    ap.add_argument("--out", type=Path, default=Path.home() / "tridf/runs/hidden")
    ap.add_argument("--layers", default=LAYERS_DEFAULT)
    ap.add_argument("--batch", type=int, default=6, help="max artifact queries per forward")
    ap.add_argument("--token-budget", type=int, default=9000,
                    help="max total tokens per forward; large images (img_editing reals reach ~12.6K visual tokens) "
                         "automatically drop to smaller batches (9000 suits ~19.5 GB free with bf16 weights)")
    ap.add_argument("--limit", type=int, default=None, help="samples per task (smoke test)")
    ap.add_argument("--tasks", nargs="+", default=IMG_TASKS)
    a = ap.parse_args()
    from inference.dataio.detection import load_detection_task_samples

    layers = [int(x) for x in a.layers.split(",")]
    ex = Extractor(a.model, layers)
    print(f"[hidden] model={a.model} layers={layers}/{ex.n_layers} token ids={ex.tid}", flush=True)
    out_dir = a.out / a.precision_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ.get("TRIDF_DATA", str(TRIDF / "1_DATA")))   # track B: normalised copy
    for task in a.tasks:
        dst = out_dir / f"{task}.npz"
        if dst.exists() and a.limit is None:
            print(f"[hidden] skip {task} (exists)"); continue
        ss = load_detection_task_samples(data_root / task, max_samples=a.limit, verify_media=False,
                                         collect_name="collect.csv", include_real=True, real_collect_name="real_collect.csv")
        t0 = time.time()
        R = extract_samples(ex, ss, a.batch, a.token_budget, tag=task)
        save_npz(dst, ss, layers, R)
        print(f"[hidden] wrote {dst} ({len(ss)} samples, {(time.time() - t0) / 60:.1f} min)", flush=True)
    print("[hidden] DONE", flush=True)


if __name__ == "__main__":
    main()
