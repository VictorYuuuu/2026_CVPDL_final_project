# Step 0 results — Qwen3-VL-8B baseline on TriDF val (A7)

Spec: `specs/spec_step0_baseline.md` + amendments 1–3 (local notes folder). （此檔複製自本機 gitignore 的結果資料夾；逐筆輸出未 commit。）

## Versions and environment

| item | value |
|---|---|
| team repo commit (base of branch `exp/claude/20261211-tridf-rd`) | `61dbbaf06a323f6fc234bef893320b05665def9d` (+ uncommitted `rd_hallucination/`) |
| official TriDF code | `f041a19c4b292f83233a72b48e3241b4867c7ad7` (unmodified) |
| split | `baseline_data/splits/v1/val.csv` (seed 42) |
| detector | `Qwen/Qwen3-VL-8B-Instruct`, HF revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| mapper | `Qwen/Qwen3-8B`, HF revision `b968826d9c46dd6066d109eabc6255188de91218` |
| server | lab 3090 server, GPU0 only, NVIDIA GeForce RTX 3090 24 GB, driver 580.196.07 |
| python / torch / CUDA | 3.11.18 / 2.8.0+cu128 / 12.8 |
| transformers / accelerate / torchvision | 4.57.6 / 1.16.0 / 0.23.0+cu128 |
| qwen-vl-utils / decord / av | 0.0.14 / 0.6.0 / 18.1.1 |
| numpy / openpyxl | 2.4.6 / 3.1.5 |

Mapper caption (required on every table): **mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens**.

## Settings
- Type-B: official `inference.cli.run_detection`, seed 42, official default decoding (greedy), `--max-new-tokens 256` (official default), `--video-max-frames 16`, `--preview-policy skip`, `--cache-dir $HOME/.cache/huggingface/hub` (required; the official default `/project/...` turns every response into `[ERROR]` while exiting 0).
- Type-A: official perception OEQ runner, 512 tokens, same model and frames.
- Batches: `main` (official runner populations) and `realvideo` (53 real videos of 3 video tasks, amendment 1). Each batch is mapped and converted separately (converter dedups by task+sample_id).
- Mapper: `python -B -m rd_hallucination.mapper_launch` (wraps the official `eval_hallucination_from_analysis_text`, thinking off), `--backend local --model-id Qwen/Qwen3-8B --analysis-field response --max-new-tokens 1024 --modalities image video`.

## Commands (server)
Exact per-stage commands are in `logs/*.meta` (first line of each) and server files `~/cvpdl/final/runs/full/{cmds_B.txt,cmds_A.txt,chain_infer.sh,chain_post.sh}`. Evaluation chain: `eval_chain.sh` (in this folder): validate → check_sets (A1) → official convert (per batch) → official `cal_score` → official `eval_accuracy --strict` → `rd_hallucination.metrics`. Wrapper `run_stage.sh <gpu> <logprefix> <cmd>` samples GPU memory every 2 s and records START/END/EXIT/peak.

Amendment-3 recomputation (2026-12-13):
```
python -B -m rd_hallucination.validate --input main=$R/mapB/main --input realvideo=$R/mapB/realvideo --output $O/B_validation_a3.json
python -B -m rd_hallucination.metrics ... --handled-list $O/B_handled.json --type B [--include-handled-official-parse] --output $O/B_extra_a3[_sens]
python -B -m rd_hallucination.audit --predictions main=... --predictions realvideo=... --mapping main=... --mapping realvideo=... --handled-list $O/B_handled.json --n 50 --seed 42 --output $O/audit50.xlsx
```

## Timing and peak VRAM (GPU0, 2026-12-12)

| stage | start → end | peak used MiB |
|---|---|---:|
| Type-B main, 13 tasks (excl. img_face_swapping) | 17:32 → 19:30 | 18,086 |
| Type-B realvideo, 3 tasks | 19:30 → 19:44 | 17,604 |
| Type-A main, 14 tasks | 19:44 → 21:35 | 17,604 |
| Type-B main img_face_swapping (after CelebAMask-HQ restore) | 21:35 → 21:48 | 17,524 |
| mapper B main | 21:48 → 23:07 | 16,314 |
| mapper B realvideo | 23:07 → 23:16 | 16,314 |
| mapper A main | 23:16 → 23:57 | 16,386 |

Total ≈ 6 h 25 min on one RTX 3090. Peak "used" is whole-GPU memory from `nvidia-smi`, not per-process.

## Acceptance

| | result |
|---|---|
| A1 sets equal | B N=542 True (0 invalid predictions); A N=262 True |
| A2 vs steven (4 image tasks) | 23/31, 32/45, 34/38, 30/34 = 119/148 — identical per task (totals only; steven kept no per-sample IDs) |
| A3 | official metrics by official code; extra-metric unit tests 89 passed (laptop, 2026-12-13, Claude rerun) |
| A4 determinism | 10 Type-B samples (main: img_editing 2F1R, img_face_swapping 1F1R, vid_face_swapping 2F1R, vid_lip-syncing 1F1R; seed 42) rerun with identical command: **10/10 responses byte-identical** (`full_val_20261212/a4/A4_determinism.json`; 2026-12-13 01:48–01:53, peak 17,524 MiB) |
| A5 validation | B: 522 valid, 13 valid-equivalent, 7 missing-keys (handled, noncanon-true); A: 225 / 31 / 6. 0 error, 0 empty |
| A6 | repeatability: 100 Type-B responses (task-stratified, seed 42) re-mapped (2026-12-13 01:53–02:11, peak 16,314 MiB): **100/100 mapper outputs byte-identical**; 99 compared (1 excluded: `main/img_facial_attribute/1059`, missing-keys both runs), 2,673 artifact×sample cells, agreement 1.000. This shows determinism only, not correctness. Audit workbook `full_val_20261212/eval/audit50.xlsx` (50 responses, batch×task×label stratified, seed 42, blind sheet + hidden reveal) produced; **human judgement pending** |
| A8 truncation PROXY | B 438/542 = 80.8% re-encoded length ≥ 251 (limit 256; image 89.6%, video 75.7%); A 206/262 = 78.6% ≥ 507. Proxy over-counts (some flagged responses end in complete sentences); `full_val_20261212/eval/A8_truncation_proxy.json` |

## Headline numbers
Official Acc (main, strict) 307/489 = 0.628; team-split 0.659 (542); realvideo 0.943 (53).

| official | Cover | CHAIR | Hal | F0.5 | N |
|---|---:|---:|---:|---:|---:|
| Type-B image | 0.227 | 0.756 | 1.000 | 0.236 | 102 |
| Type-B video | 0.066 | 0.945 | 0.994 | 0.049 | 160 |
| Type-A image | 0.303 | 0.636 | 0.951 | 0.336 | 102 |
| Type-A video | 0.183 | 0.813 | 0.988 | 0.173 | 160 |

Extra metrics after amendment 3 (scope `valid_or_equivalent`; sensitivity `official_parse_all` in brackets):
- E1 (fake & predicted Manipulated): N 85/91 — Cover 0.335, CHAIR 0.632, Hal 0.988, F0.5 0.345 [N 91: 0.343 / 0.629 / 0.989 / 0.350]
- E2 (real, eval_real=1): N 279/280 — claim rate 0.233 [0.236]
- E3 (Type-A): N 256/262 — CHAIR 0.747, Hal 0.973 [N 262: 0.744 / 0.973]
Noncanon-true mapper outputs (B 7, A 6) are score-affecting; official behaviour (label dropped) retained.
