#!/usr/bin/env python3
"""影片／音訊特徵抽取（RD：吳朋員）。讀出方式和影像相同，只換模態。

每個樣本（官方 Type-B 樣本清單：偽造＋真實）做兩件事：
  D) 偵測題：官方 Type-B 訊息（DETECTION_SYSTEM_HINT＋媒體＋DETECTION_PROMPTS[模態]）＋助理前綴 "Likely"
       → " Authentic"／" Manipulated" 首 token 對數機率（R2）、最後 token 隱藏狀態、媒體 token 平均
  A) 偽影是非題：官方 TF 系統提示＋媒體＋"Is there {art} in the {video|audio}? (Answer yes ...)"
       → yes／no 首 token 對數機率、最後 token 隱藏狀態
影片：Qwen3-VL-8B-Instruct bf16，官方前處理（qwen_vl_utils.process_vision_info → 前 16 幀，同官方 Qwen3VLWrapper）。
      20 題偽影題共用「系統提示＋影片」前綴：前綴只算一次（KV 快取），各題接上後再裁回前綴。
      --check N 會對前 N 個樣本另跑完整序列，確認兩種算法一致。
      官方影片清單裡有 747 筆真實樣本是靜態圖（jpg／png）：主流程讀不了（和官方相同），
      改用 --only-still 另跑，每張圖做成 2 幀相同的短片（qwen_vl_utils 處理影格清單的方式），輸出 <task>.still.npz。
音訊：Qwen2.5-Omni-7B（只載 thinker）bf16；16 kHz 單聲道（PyAV 重取樣）；偵測題＋5 題一起批次。

【預估時間】影片（2080 Ti ×2）與音訊（2080 Ti ×1＋CPU 分擔權重）先用 --limit 量速度，實測值寫在 README。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

TRIDF = Path.home() / "tridf" / "TriDF"
sys.path.insert(0, str(TRIDF / "3_Benchmark"))

VID_TASKS = ["vid_editing", "vid_face_reenactment", "vid_face_swapping", "vid_full-body_puppetry", "vid_human_img2video",
             "vid_human_scene_generation", "vid_id_preserving_generation", "vid_lip-syncing", "vid_talking_head_synthesis"]
AUD_TASKS = ["aud_voice_cloning", "aud_voice_conversion"]
TEMPLATE = "Is there {art} in the {media}? (Answer yes if you think it is true, and answer no otherwise.)"
CFG = {"video": dict(repo=str(Path.home() / "tridf/models/qwen3vl8b_bf16"),  # 和 .111 的 Qwen3-VL-8B-Instruct 權重逐位元相同
                     layers="12,18,24,30,36", tasks=VID_TASKS, n_layers=36),
       "audio": dict(repo="Qwen/Qwen2.5-Omni-7B", layers="9,14,19,23,28", tasks=AUD_TASKS, n_layers=28)}


def register_chunked_attention(chunk: int = 512) -> str:
    """2080 Ti（sm_75）沒有 bf16 的 flash／memory-efficient 注意力，只能用 math kernel，
    6,000 token 的注意力矩陣要約 10 GB。這裡把 query 每 chunk 個切一段、各自做同樣的 SDPA，
    每一列的計算和不切時相同（只是分批），峰值記憶體降到約 1 GB。"""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def chunked_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        Lq, Lk = query.shape[2], key.shape[2]
        if Lq <= chunk:
            return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                          scaling=scaling, is_causal=is_causal, **kw)
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        kidx, outs = torch.arange(Lk, device=query.device), []
        for s in range(0, Lq, chunk):
            e = min(s + chunk, Lq)
            if attention_mask is not None:
                m = attention_mask[:, :, s:e, :] if attention_mask.shape[2] == Lq else attention_mask
            elif causal:  # 查詢的絕對位置＝(Lk－Lq)＋列號
                m = (kidx[None, :] <= (torch.arange(s, e, device=query.device) + (Lk - Lq))[:, None])[None, None]
            else:
                m = None
            outs.append(sdpa_attention_forward(module, query[:, :, s:e], key, value, m, dropout=dropout,
                                               scaling=scaling, is_causal=False, **kw)[0])
        return torch.cat(outs, dim=1), None

    AttentionInterface.register("chunked_sdpa", chunked_sdpa)
    AttentionMaskInterface.register("chunked_sdpa", sdpa_mask)
    return "chunked_sdpa"


def artifacts_of(modality: str) -> list[str]:
    """偽影清單＝官方 2_GT_Final 該模態 CSV 的欄位（去掉 question_id、sample_path）。"""
    import csv
    pre = "vid_" if modality == "video" else "aud_"
    heads = []
    for f in sorted((TRIDF / "2_GT_Final").glob(pre + "*.csv")):
        with open(f, newline="") as fh:
            heads.append(next(csv.reader(fh))[2:])
    assert heads and all(h == heads[0] for h in heads), "各任務的偽影欄位不一致"
    return heads[0]


def messages(kind: str, path: str, system: str | None, text: str):
    from inference.utils.text import strip_modality_tags
    m = []
    if system:
        m.append({"role": "system", "content": [{"type": "text", "text": system.strip()}]})
    media = f"file://{Path(path).resolve()}" if kind == "video" else str(Path(path).resolve())
    m.append({"role": "user", "content": [{"type": kind, kind: media},
                                          {"type": "text", "text": strip_modality_tags(text).strip()}]})
    return m


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    import av
    out = []
    with av.open(str(path)) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for fr in c.decode(c.streams.audio[0]):
            out += [o.to_ndarray().reshape(-1) for o in rs.resample(fr)]
        out += [o.to_ndarray().reshape(-1) for o in rs.resample(None)]
    return np.concatenate(out).astype(np.float32)


def _video_pts(path: str):
    """和 torchvision.io.read_video(start 0、end None、pts_unit='sec') 取得同一組幀：依 pts 排序、去重、pts>=0。"""
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        fps = float(s.average_rate)
        c.seek(0, any_frame=False, backward=True, stream=s)
        pts = {fr.pts for fr in c.decode(video=0)}
    return sorted(p for p in pts if p >= 0), fps


def _video_frames(path: str, want: list[int]) -> np.ndarray:
    """只把需要的幀轉成 RGB（轉法同 torchvision：frame.to_rgb().to_ndarray()；同 pts 取最後一幀）。"""
    import av
    need, out, last = set(want), {}, max(want)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(0, any_frame=False, backward=True, stream=s)
        for fr in c.decode(video=0):
            if fr.pts in need:
                out[fr.pts] = fr.to_rgb().to_ndarray()
            if fr.pts is not None and fr.pts > last:
                break
    return np.stack([out[p] for p in want])


def load_video(path: str, max_frames: int = 16, image_patch_size: int = 14):
    """官方 Qwen3VLWrapper.generate 的影片前處理：qwen_vl_utils.process_vision_info（預設參數，torchvision 讀檔）
    → 前 max_frames 幀。torchvision 0.24 的 read_video 在 PyAV 19 下無法執行（metadata_errors 參數已移除），
    而且會把整支影片解碼進記憶體（最長 307 秒），所以這裡用 PyAV 重現同一流程：
    先數幀、用官方公式算取樣位置（2 fps）與縮放尺寸（依全片取樣幀數），再只解碼需要的前 max_frames 幀。
    和官方輸出逐像素比對見 check_video_loader.py。
    靜態圖（jpg／png）在這裡會失敗（smart_nframes 至少要 2 幀，官方 wrapper 也一樣），改由 load_still 處理。"""
    from qwen_vl_utils import vision_process as VP
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    pts, fps = _video_pts(path)
    total = len(pts)
    nframes = VP.smart_nframes({"video": path}, total_frames=total, video_fps=fps)
    idx = torch.linspace(0, total - 1, nframes).round().long()[:max_frames].tolist()
    video = torch.from_numpy(_video_frames(path, [pts[i] for i in idx])).permute(0, 3, 1, 2)  # TCHW uint8
    f = image_patch_size * VP.SPATIAL_MERGE_SIZE
    min_p = VP.VIDEO_MIN_TOKEN_NUM * f * f
    max_p = max(min(VP.VIDEO_MAX_TOKEN_NUM * f * f, VP.MODEL_SEQ_LEN * f * f * 0.9 / nframes * VP.FRAME_FACTOR), int(min_p * 1.05))
    rh, rw = VP.smart_resize(video.shape[2], video.shape[3], factor=f, min_pixels=min_p, max_pixels=max_p)
    return [TF.resize(video, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True).float()]


STILL = (".jpg", ".jpeg", ".png")


def is_still(path) -> bool:
    return Path(str(path)).suffix.lower() in STILL


def load_still(path: str):
    """影片任務裡的靜態圖（臉部重演、換臉、圖生影片、身分保持四個任務的真實樣本）。
    沿用 qwen_vl_utils 自己處理「影格清單」的路徑：fetch_video({"video": [圖檔]}) 讀圖後，
    把不足 2 幀（FRAME_FACTOR）的部分複製最後一幀補齊，再依影片的像素上下限縮放，得到 2 幀相同的短片。
    只在 --only-still 時使用；主流程的影片路徑完全不變。"""
    from qwen_vl_utils import vision_process as VP
    assert is_still(path), path
    return [VP.fetch_video({"video": [str(path)]})]


class Extractor:
    def __init__(self, modality: str, cache_dir: Path, layers, max_memory, repo: str):
        from transformers import AutoProcessor
        self.kind = modality
        kw = dict(cache_dir=cache_dir, local_files_only=True)
        if modality == "video":
            from transformers import Qwen3VLForConditionalGeneration as M
        else:
            from transformers import Qwen2_5OmniThinkerForConditionalGeneration as M
        self.model = M.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto", max_memory=max_memory,
                                       attn_implementation=register_chunked_attention(), **kw).eval()
        self.proc = AutoProcessor.from_pretrained(repo, **kw)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        dec = None
        for path in ("model.language_model.layers", "model.layers", "language_model.layers"):
            obj = self.model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
            except AttributeError:
                continue
            dec, self.layer_path = obj, path
            break
        assert dec is not None and len(dec) == CFG[modality]["n_layers"], (type(self.model.model), dec and len(dec))
        self.layers, self.buf, self.capture, self.media_mask = layers, {}, True, None
        for li in layers:  # 第 li 層（1 起算）輸出，對應 hidden_states[li]
            dec[li - 1].register_forward_hook(self._hook(li))
        first = lambda s: self.tok.encode(s, add_special_tokens=False)[0]
        self.tid = {"yes": [first("yes"), first("Yes")], "no": [first("no"), first("No")],
                    "auth": [first(" Authentic")], "manip": [first(" Manipulated")]}
        assert self.tid["auth"][0] != self.tid["manip"][0]
        cfg = self.model.config
        if modality == "video":
            self.media_id = cfg.video_token_id
        else:
            self.media_id = self.tok.convert_tokens_to_ids("<|AUDIO|>")
            c = getattr(cfg, "audio_token_id", None) or getattr(cfg, "audio_token_index", None)
            assert c is None or c == self.media_id, (c, self.media_id)
        self.dev = torch.device("cuda:0")
        self.vision_end = self.tok.convert_tokens_to_ids("<|vision_end|>")
        self.vision_calls = self.vision_hits = 0
        if modality == "video":
            self._fast_patch_embed()
            self._reuse_video_features()

    def _fast_patch_embed(self):
        """patch embedding 的 Conv3d（kernel＝stride）等於對每個 patch 做線性投影。torch 2.9.1＋cuDNN 9.10 在
        2080 Ti（sm_75）上這個 Conv3d 每個 patch 約 9 ms（bf16、fp16 都一樣），720p 影片光這層就要 170 秒；
        改成同一組權重的矩陣乘法，結果只差最後一位的進位。啟動時和原本的 Conv3d 比對一次。"""
        pe = next(m for m in self.model.modules() if type(m).__name__.endswith("VisionPatchEmbed"))
        conv = pe.proj
        assert isinstance(conv, torch.nn.Conv3d) and tuple(conv.kernel_size) == tuple(conv.stride) \
            and tuple(conv.padding) == (0, 0, 0) and conv.groups == 1 and tuple(conv.dilation) == (1, 1, 1), conv

        class PatchLinear(torch.nn.Module):
            def __init__(self, c):
                super().__init__()
                self.weight, self.bias, self.out_channels = c.weight, c.bias, c.out_channels  # 同一份參數，不複製

            def forward(self, x):  # x: [N, C, T, P, P] → [N, out, 1, 1, 1]，和 Conv3d 的輸出形狀相同
                y = torch.nn.functional.linear(x.reshape(x.shape[0], -1), self.weight.reshape(self.out_channels, -1), self.bias)
                return y.view(x.shape[0], self.out_channels, 1, 1, 1)

        lin = PatchLinear(conv)
        x = torch.randn(256, pe.in_channels, pe.temporal_patch_size, pe.patch_size, pe.patch_size,
                        device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.inference_mode():
            ref, new = conv(x).float(), lin(x).float()
        err, scale = (ref - new).abs().max().item(), ref.abs().max().item()
        assert err <= 1e-2 * max(scale, 1.0), f"線性投影和 Conv3d 不一致：max|diff|={err} scale={scale}"
        pe.proj = lin
        print(f"[av] patch embed: Conv3d → linear（256 個隨機 patch，max|diff|={err:.4g}，輸出最大值 {scale:.3g}）", flush=True)

    def _reuse_video_features(self):
        """偵測題和偽影題送進同一組影格：輸入逐位元相同時重用上一次的視覺編碼結果（輸出只被讀取，不會被原地修改）。"""
        mm, box = self.model.model, {}
        orig = mm.get_video_features

        def reuse(pixel_values_videos, video_grid_thw=None, **kw):
            self.vision_calls += 1
            k = box.get("key")
            if (k is not None and k[0].shape == pixel_values_videos.shape and torch.equal(k[0], pixel_values_videos)
                    and torch.equal(k[1], video_grid_thw)):
                self.vision_hits += 1
                return box["out"]
            out = orig(pixel_values_videos, video_grid_thw, **kw)
            box["key"], box["out"] = (pixel_values_videos, video_grid_thw), out
            return out

        mm.get_video_features = reuse

    def _hook(self, li):
        def f(_m, _i, out):
            if not self.capture:
                return
            h = out[0] if isinstance(out, tuple) else out
            self.buf[("last", li)] = h[:, -1, :].float().cpu()
            if self.media_mask is not None:
                m = self.media_mask.to(h.device, h.dtype).unsqueeze(-1)
                self.buf[("media", li)] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu()
        return f

    def _states(self, key):
        return torch.stack([self.buf[(key, li)] for li in self.layers], 1)  # [B, L, D]

    def text(self, path, system, prompt, prefix=""):
        return self.proc.apply_chat_template(messages(self.kind, path, system, prompt), tokenize=False,
                                             add_generation_prompt=True) + prefix

    def encode(self, texts, media):
        if self.kind == "video":  # 不讓處理器重新抽幀：官方 wrapper 沒傳 metadata 時會被當成 24 fps，16 幀只剩 4 幀
            enc = self.proc(text=texts, videos=media * len(texts), padding=True, return_tensors="pt",
                            do_sample_frames=False)
        else:
            enc = self.proc(text=texts, audio=[media] * len(texts), padding=True, return_tensors="pt")
        return enc.to(self.dev)

    @torch.inference_mode()
    def forward(self, enc, want_media):
        self.media_mask = (enc["input_ids"] == self.media_id) if want_media else None
        self.buf, self.capture = {}, True
        out = self.model(**enc, logits_to_keep=1, use_cache=False)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), -1).cpu()
        n_media = (enc["input_ids"] == self.media_id).sum(1).cpu().numpy()
        return lp, self._states("last"), (self._states("media") if want_media else None), n_media

    def yn(self, lp):
        return [[lp[j, self.tid["yes"]].logsumexp(0).item(), lp[j, self.tid["no"]].logsumexp(0).item()] for j in range(len(lp))]

    @torch.inference_mode()
    def video_artifacts(self, path, vids, tf_hint, arts, check=False):
        """偽影題：「系統提示＋影片」前綴只算一次（KV 快取），各題接上後裁回。"""
        texts = [self.text(path, tf_hint, TEMPLATE.format(art=a, media="video")) for a in arts]
        enc0 = self.encode(texts[:1], vids)
        ids0 = enc0["input_ids"][0]
        P = int((ids0 == self.vision_end).nonzero().max()) + 1
        mmt = enc0.get("mm_token_type_ids")
        pos, _ = self.model.model.get_rope_index(enc0["input_ids"], mmt, image_grid_thw=None,
                                                 video_grid_thw=enc0["video_grid_thw"], attention_mask=enc0["attention_mask"])
        s0 = int(pos[0, 0, P])
        L0 = ids0.shape[0] - P
        assert torch.equal(pos[:, 0, P:].cpu(), (s0 + torch.arange(L0)).expand(pos.shape[0], L0)), "後綴位置不是連續整數"
        self.media_mask, self.capture = None, False
        extra = {"mm_token_type_ids": mmt[:, :P]} if mmt is not None else {}
        out = self.model(input_ids=enc0["input_ids"][:, :P], attention_mask=enc0["attention_mask"][:, :P],
                         pixel_values_videos=enc0["pixel_values_videos"], video_grid_thw=enc0["video_grid_thw"],
                         position_ids=pos[:, :, :P], use_cache=True, logits_to_keep=1, **extra)
        cache = out.past_key_values
        lps, lasts, dev_max = [], [], 0.0
        for j, t in enumerate(texts):
            suf = t.split("<|vision_end|>")[-1]
            s_ids = self.tok(suf, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
            if j == 0:
                assert torch.equal(s_ids[0], ids0[P:]), "後綴 token 和完整序列不一致"
            Ls = s_ids.shape[1]
            p = (s0 + torch.arange(Ls, device=self.dev)).view(1, 1, Ls).expand(3, 1, Ls)
            self.buf, self.capture = {}, True
            o = self.model(input_ids=s_ids, past_key_values=cache, position_ids=p,
                           cache_position=torch.arange(P, P + Ls, device=self.dev), use_cache=True, logits_to_keep=1)
            lp = torch.log_softmax(o.logits[:, -1, :].float(), -1).cpu()
            lps += self.yn(lp)
            lasts.append(self._states("last"))
            cache.crop(-Ls)  # transformers 5.x：負數＝移除最後 Ls 個 token，回到只剩前綴
            if check:  # 完整序列（不用快取）重算同一題
                lp_f, last_f, _, _ = self.forward(self.encode([t], vids), want_media=False)
                rel = ((last_f - lasts[-1]).norm(dim=-1) / last_f.norm(dim=-1)).max().item()
                dlp = max(abs(a - b) for a, b in zip(self.yn(lp_f)[0], lps[-1]))
                dev_max = max(dev_max, rel)
                print(f"[check] {Path(path).name} art{j:02d} rel_state={rel:.4f} d_logp={dlp:.4f}", flush=True)
        return lps, torch.cat(lasts, 0), dev_max


def run_task(ex, ss, arts, a, tag, part: Path):
    from inference.dataio.detection import DETECTION_PROMPTS, DETECTION_SYSTEM_HINT
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT as TF_HINT
    R = {k: [] for k in ("det_lp", "det_last", "det_media", "art_lp", "art_last", "n_media", "ok")}
    start = 0
    if part.exists():
        z = np.load(part)
        R = {k: list(z[k]) for k in R}
        start = len(R["ok"])
        print(f"[av] {tag} resume at {start}/{len(ss)}", flush=True)
    load = (load_still if a.only_still else load_video) if ex.kind == "video" else load_audio
    D = ex.model.config.get_text_config().hidden_size
    nL, K = len(ex.layers), len(arts)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {i: pool.submit(load, ss[i].fake_path) for i in range(start, min(start + 3, len(ss)))}
        for i in range(start, len(ss)):
            s = ss[i]
            if i + 3 < len(ss):
                futs[i + 3] = pool.submit(load, ss[i + 3].fake_path)
            try:
                media = futs.pop(i).result()
                det_t = ex.text(s.fake_path, DETECTION_SYSTEM_HINT, DETECTION_PROMPTS[ex.kind], prefix="Likely")
                if ex.kind == "video":
                    lp, last, med, nm = ex.forward(ex.encode([det_t], media), want_media=True)
                    alp, alast, dev = ex.video_artifacts(s.fake_path, media, TF_HINT, arts, check=i < start + a.check)
                    det_lp = [lp[0, ex.tid["auth"]].logsumexp(0).item(), lp[0, ex.tid["manip"]].logsumexp(0).item()]
                    det_last, det_med, n_med = last[0], med[0], int(nm[0])
                else:  # 偵測題＋各偽影題同一批（左側補齊）；OOM 時改成偵測題、偽影題分兩批
                    texts = [det_t] + [ex.text(s.fake_path, TF_HINT, TEMPLATE.format(art=x, media="audio")) for x in arts]
                    try:
                        lp, last, med, nm = ex.forward(ex.encode(texts, media), want_media=True)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        print(f"[av] {tag} {i} OOM -> split batch", flush=True)
                        lp0, last0, med, nm = ex.forward(ex.encode(texts[:1], media), want_media=True)
                        lp1, last1, _, _ = ex.forward(ex.encode(texts[1:], media), want_media=False)
                        lp, last = torch.cat([lp0, lp1]), torch.cat([last0, last1])
                    det_lp = [lp[0, ex.tid["auth"]].logsumexp(0).item(), lp[0, ex.tid["manip"]].logsumexp(0).item()]
                    det_last, det_med, n_med = last[0], med[0], int(nm[0])
                    alp, alast = ex.yn(lp[1:]), last[1:]
                R["det_lp"].append(det_lp); R["det_last"].append(det_last.half().numpy())
                R["det_media"].append(det_med.half().numpy()); R["n_media"].append(n_med)
                R["art_lp"].append(alp); R["art_last"].append(alast.half().numpy()); R["ok"].append(True)
            except Exception as e:  # 單一樣本失敗：記下來，不中斷整批（評估時排除並回報數量）
                if isinstance(e, AssertionError) and i < start + a.check:
                    raise
                print(f"[av][FAIL] {tag} {i} {s.relative_fake_path}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                torch.cuda.empty_cache()
                R["det_lp"].append([np.nan] * 2); R["det_last"].append(np.full((nL, D), np.nan, np.float16))
                R["det_media"].append(np.full((nL, D), np.nan, np.float16)); R["n_media"].append(-1)
                R["art_lp"].append([[np.nan] * 2] * K); R["art_last"].append(np.full((K, nL, D), np.nan, np.float16))
                R["ok"].append(False)
            done += 1
            if done % a.log_every == 0 or i == start:
                el = time.time() - t0
                mem = max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 2**30
                print(f"[av] {tag} {i + 1}/{len(ss)} {el / done:.2f} s/sample media_tokens={R['n_media'][-1]} "
                      f"peak_mem={mem:.1f} GiB vision_reuse={ex.vision_hits}/{ex.vision_calls}", flush=True)
            if done % a.save_every == 0:
                np.savez(part, **{k: np.asarray(v) for k, v in R.items()})
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["video", "audio"], required=True)
    ap.add_argument("--model", default=None, help="預設：影片用 qwen3vl8b_bf16 本地資料夾，音訊用 HF 快取的 Qwen2.5-Omni-7B")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / "tridf/models")
    ap.add_argument("--out", type=Path, default=Path.home() / "tridf/runs/hidden")
    ap.add_argument("--tag", default=None, help="輸出子資料夾，預設 vid_bf16／aud_bf16")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--max-memory", default=None, help='例如 "0:10GiB,1:10GiB" 或 "0:9GiB,cpu:60GiB"')
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="每個任務只跑前 N 個（試跑）")
    ap.add_argument("--check", type=int, default=0, help="影片：前 N 個樣本另跑完整序列比對 KV 快取")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--only-still", action="store_true",
                    help="影片：只跑靜態圖樣本（jpg／png，做成 2 幀短片），輸出 <task>.still.npz，評估時填回主檔的失敗列")
    a = ap.parse_args()
    assert not (a.only_still and a.modality != "video"), "--only-still 只用於影片"
    from inference.dataio.detection import load_detection_task_samples
    cfg = CFG[a.modality]
    layers = [int(x) for x in (a.layers or cfg["layers"]).split(",")]
    mm = None
    if a.max_memory:
        mm = {(k if k == "cpu" else int(k)): v for k, v in (x.split(":") for x in a.max_memory.split(","))}
    arts = artifacts_of(a.modality)
    repo = a.model or cfg["repo"]
    ex = Extractor(a.modality, a.cache_dir, layers, mm, repo)
    dm = ex.model.hf_device_map
    print(f"[av] {a.modality} model={repo} layers={layers} ({ex.layer_path}) artifacts={len(arts)} "
          f"device_map={ {d: sum(1 for v in dm.values() if str(v) == d) for d in sorted(set(map(str, dm.values())))} } "
          f"media_id={ex.media_id} tid={ex.tid}", flush=True)
    out_dir = a.out / (a.tag or ("vid_bf16" if a.modality == "video" else "aud_bf16"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in a.tasks or cfg["tasks"]:
        dst = out_dir / (task + (".still" if a.only_still else "") + ("" if a.limit is None else f".limit{a.limit}") + ".npz")
        if dst.exists():
            print(f"[av] skip {task} (exists)", flush=True)
            continue
        ss = load_detection_task_samples(TRIDF / "1_DATA" / task, max_samples=None if a.only_still else a.limit,
                                         verify_media=False, collect_name="collect.csv", include_real=True,
                                         real_collect_name="real_collect.csv")
        if a.only_still:
            ss = [s for s in ss if is_still(s.fake_path)][:a.limit]
            print(f"[av] {task}: 靜態圖 {len(ss)} 張", flush=True)
            if not ss:
                continue
        t0 = time.time()
        part = dst.with_suffix(".part.npz")
        R = run_task(ex, ss, arts, a, task, part)
        np.savez(dst, ids=np.array([s.sample_id for s in ss]), rel=np.array([s.relative_fake_path for s in ss]),
                 label=np.array([int(s.label == "fake") for s in ss]), task=np.array([s.task for s in ss]),
                 layers=np.array(layers), artifacts=np.array(arts), **{k: np.asarray(v) for k, v in R.items()})
        part.unlink(missing_ok=True)
        print(f"[av] wrote {dst} ({len(ss)} samples, fail={int(len(R['ok']) - sum(R['ok']))}, "
              f"{(time.time() - t0) / 60:.1f} min)", flush=True)
    print("[av] DONE", flush=True)


if __name__ == "__main__":
    main()
