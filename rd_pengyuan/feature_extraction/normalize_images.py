#!/usr/bin/env python3
"""Track-B normalised copy of the TriDF image tasks, D2b = "align the processing history" (CPU only).

Agreed with the NTU CVPDL session (12/07, addendum A4). Per task:
  step 1  quantile size alignment (downscale only): sort each class by native short side (ties by file-name hash);
          the image at within-class quantile q gets target short side min(Q_real(q), Q_fake(q)), so both classes end
          with the same native-size distribution (face_swapping reduces to reals 1024->256). Lanczos.
  step 2  JPEG alignment: every image that is not already a JPEG at its step-1 grid (PNG originals, or anything
          resampled in step 1) is JPEG-encoded ONCE with quantisation tables + chroma subsampling drawn (seeded per
          file) from the task's pool of JPEG originals (both classes), so all images carry one JPEG at that grid.
  step 3  common pipeline: short side -> task edge (downscale only, multiple of 32), centre crop, one JPEG q=90.
Images whose short side is below the edge are not up-scaled; they are excluded (manifest excluded=1).
Known residual (to report): JPEG originals that are resampled in step 1 keep a faint scaled grid (period 8/ratio).
Files keep original relative paths/names (JPEG content even for *.png names) so the official CSVs still resolve.

【預估時間】約 2.5K 張，單一 CPU 程序約 4-8 分鐘；不使用 GPU。
"""
from __future__ import annotations

import csv
import hashlib
import io
import shutil
import sys
from pathlib import Path

from PIL import Image, JpegImagePlugin

TRIDF = Path.home() / "tridf" / "TriDF"
sys.path.insert(0, str(TRIDF / "3_Benchmark"))
EDGE = {"img_editing": 480, "img_face_swapping": 256, "img_facial_attribute": 320,
        "img_generation": 256, "img_id_preserving_generation": 448}


def quantile_targets(ss):
    """{relative path: target short side} with equalised native-size distributions across the two classes."""
    import numpy as np
    short = {s.relative_fake_path: min(Image.open(s.fake_path).size) for s in ss}
    by = {lab: sorted([s for s in ss if s.label == lab],
                      key=lambda s: (short[s.relative_fake_path], hashlib.md5(s.relative_fake_path.encode()).hexdigest()))
          for lab in ("real", "fake")}
    arr = {lab: np.array([short[s.relative_fake_path] for s in v], float) for lab, v in by.items()}
    tgt = {}
    for lab, v in by.items():
        n = len(v)
        for i, s in enumerate(v):
            q = (i + 0.5) / n
            t = min(np.quantile(arr["real"], q, method="inverted_cdf"), np.quantile(arr["fake"], q, method="inverted_cdf"))
            tgt[s.relative_fake_path] = int(min(t, short[s.relative_fake_path]))
    return tgt


def resize_short(im: Image.Image, target: int) -> Image.Image:
    w, h = im.size
    s = target / min(w, h)
    return im.resize((max(target, round(w * s)), max(target, round(h * s))), Image.LANCZOS)


def jpeg_ref(path: Path):
    im = Image.open(path)
    if (im.format or "").upper() != "JPEG":
        return None
    q = getattr(im, "quantization", None)
    try:
        sub = JpegImagePlugin.get_sampling(im)
    except Exception:  # noqa: BLE001
        sub = -1
    return (q, sub) if q else None


def main():
    from inference.dataio.detection import load_detection_task_samples
    src_root = TRIDF / "1_DATA"
    out = Path.home() / "tridf" / "TriDF_norm"
    if out.exists():
        shutil.rmtree(out)
    dst_root = out / "1_DATA"
    rows = []
    for task, edge in EDGE.items():
        (dst_root / task).mkdir(parents=True, exist_ok=True)
        for name in ("collect.csv", "real_collect.csv"):
            if (src_root / task / name).exists():
                shutil.copy2(src_root / task / name, dst_root / task / name)
        ss = load_detection_task_samples(src_root / task, verify_media=False, collect_name="collect.csv",
                                         include_real=True, real_collect_name="real_collect.csv")
        pool = [r for s in ss for r in [jpeg_ref(Path(s.fake_path))] if r]
        tgt = quantile_targets(ss)
        n_rejpeg = n_res = 0
        for s in ss:
            src = Path(s.fake_path); rel = Path(s.relative_fake_path); dst = dst_root / rel
            raw = Image.open(src); fmt = (raw.format or "").upper(); im = raw.convert("RGB")
            w0, h0 = im.size
            resampled = False
            N = tgt[s.relative_fake_path]
            if min(im.size) > N:
                im = resize_short(im, N); resampled = True; n_res += 1
            if pool and (fmt != "JPEG" or resampled):            # step 2: exactly one JPEG at this grid
                h = int(hashlib.md5(str(rel).encode()).hexdigest(), 16)
                q, sub = pool[h % len(pool)]
                buf = io.BytesIO()
                kw = {"qtables": q}
                if sub is not None and sub >= 0:
                    kw["subsampling"] = sub
                im.save(buf, format="JPEG", **kw); buf.seek(0); im = Image.open(buf).convert("RGB"); n_rejpeg += 1
            excluded = min(im.size) < edge
            if not excluded:
                if min(im.size) > edge:
                    im = resize_short(im, edge)
                W, H = im.size; left, top = (W - edge) // 2, (H - edge) // 2
                im = im.crop((left, top, left + edge, top + edge))
                dst.parent.mkdir(parents=True, exist_ok=True)
                b = io.BytesIO(); im.save(b, format="JPEG", quality=90); dst.write_bytes(b.getvalue())
            rows.append([str(rel), task, s.label, w0, h0, fmt, N, int(resampled), edge, int(excluded)])
        print(f"[norm-D2b] {task}: edge {edge}, pool {len(pool)} JPEG refs, {len(ss)} samples, step-1 resampled {n_res}, "
              f"re-JPEG {n_rejpeg}, excluded {sum(r[9] for r in rows if r[1] == task)}", flush=True)
    with (out / "manifest.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample_path", "task", "label", "orig_w", "orig_h", "orig_format", "step1_target_short",
                     "step1_resampled", "edge", "excluded"])
        wr.writerows(rows)
    (out / "README.txt").write_text(
        "Track-B (D2b, quantile size + JPEG history alignment) normalised TriDF image copy; see normalize_images.py docstring. "
        "JPEG content even for .png names. Do not redistribute (TriDF EULA / CelebAMask-HQ terms).\n")
    print(f"[norm-D2b] DONE -> {dst_root}", flush=True)


if __name__ == "__main__":
    main()
