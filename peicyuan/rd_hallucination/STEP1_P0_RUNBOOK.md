# Step 1 P0 — train diagnostics (frozen spec §3 / M1 step 2 only)

Layout note: commands and recorded paths below use the original/server layout `<repo>/rd_hallucination` with `PYTHONPATH=<repo>`. For the relocated local package use `PYTHONPATH=<repo>/peicyuan`, prefix package file paths with `peicyuan/`, and keep cwd at the repo root for `baseline_data/...` defaults. See [README.md](README.md) for local setup.

Run on the remote RTX 3090, sequentially, after transferring the uncommitted
`rd_hallucination` code. Nothing in this runbook has been executed on the GPU by
Codex. No filtering output, threshold selection, bootstrap, C1/C2, or M2 is produced.
Use a new run name on every fresh run. Only `p0 run --resume` may reuse a verifier
directory; it verifies the manifest/settings and skips completed question files.
`p0 run --question-variant {official,definition}` defaults to `official`.
For the one approved P0-def train re-test, reuse the frozen manifests and add
`--question-variant definition` to each verifier run in a NEW output directory
(including smoke); use the same option on resume. Do not rerun detector/mapper
or select new samples. This is method development on train and must be disclosed.
The definition question is exactly:
`<{modality}>\nIs there {a} in the {modality}? Definition of {a}: {definition} (Answer yes if you think it is true, and answer no otherwise.)`
where `\n` is a real newline and the plain definition is imported and parsed
from official `mapping_prompt.py`. SYSTEM_HINT, scoring and token decisions
are unchanged. Records save `question_variant` and the exact `definition`;
config saves the variant and artifact-to-definition map (null for official).
Reports label the variant. Resume rejects variant/definition mismatches;
legacy missing variant metadata means `official` and remains readable.
The outer monitor uses the first physical GPU identifier in
`CUDA_VISIBLE_DEVICES` (0 if unset), saved as `monitored_gpu_id` in telemetry.
Never pass an output directory under baseline results, `TriDF`, or `baseline_data`.

Expected environment: Python 3.11.18, torch 2.8.0+cu128, transformers 4.57.6,
qwen-vl-utils 0.0.14, decord 0.6.0, accelerate 1.16.0, torchvision 0.23.0+cu128.
Models must already be cached (detector revision
`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, mapper revision
`b968826d9c46dd6066d109eabc6255188de91218`, as step 0).
Offline environment variables apply to the official CLIs and processor as well.

## 1. Five-question smoke FIRST

All commands start from `~/cvpdl/final`; paths below are relative to that directory
until converted to absolute paths for the official CLIs. Activate the existing
step-0 environment; do not install/download anything for these commands.

```bash
cd ~/cvpdl/final
source ../envs/cvpdl-final/bin/activate
set -euo pipefail
export REPO="$PWD/repo"
export MEDIA="$PWD/TriDF/1_DATA"  # same media root recorded in step-0 A4 .meta
export GT="$REPO/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export P0="$PWD/runs/step1_p0_001"
test ! -e "$P0"
mkdir -p "$P0"
test -d "$MEDIA" && test -d "$GT" && test -d "$CACHE"
nvidia-smi --id=0
python -B -m rd_hallucination.p0 select-tf \
  --train "$REPO/baseline_data/splits/v1/train.csv" --n 5 --seed 42 \
  --output "$P0/smoke_selection"
python -B -m rd_hallucination.p0_timed --output "$P0/log_smoke" -- \
  python -B -m rd_hallucination.p0 run \
  --manifest "$P0/smoke_selection/manifest.json" --data-root "$MEDIA" \
  --cache-dir "$CACHE" --output "$P0/smoke"
python -B -m rd_hallucination.p0_report \
  --run "$P0/smoke" --manifest "$P0/smoke_selection/manifest.json" \
  --output "$P0/smoke_report"
```

Inspect all five `smoke/records/*.json`: prompt uses real newlines, official
SYSTEM_HINT, generated text, q, mass, first-step candidate logits, and
`token_decision` (all six case/space variants per label and the actual IDs).
Selection must report 8,331 questions (4,350 yes / 3,981 no), 1,944 media,
all fake, null locations, zero train group overlap with val/test_id/test_ood.
Any population discrepancy stops selection before output creation.
Check both visual modalities in the five-item manifest and inspect one video
record. The proportional five-item sample covers the largest strata; it is not
a representative diagnostic. Full results, not smoke metrics, inform P0.

The official wrapper calls `process_vision_info(messages)` with its defaults,
then `_truncate_video_payload(..., 16)`; this is step-0 behaviour, not a new
uniform 16-frame sampler. The official wrapper strips the `<image>/<video>` tag
before chat formatting. The saved question retains it for audit.

## 2. P0a: 1,000 train TF questions

```bash
python -B -m rd_hallucination.p0 select-tf \
  --train "$REPO/baseline_data/splits/v1/train.csv" --n 1000 --seed 42 \
  --output "$P0/tf_selection"
python -B -m rd_hallucination.p0_timed --output "$P0/log_tf" -- \
  python -B -m rd_hallucination.p0 run \
  --manifest "$P0/tf_selection/manifest.json" --data-root "$MEDIA" \
  --cache-dir "$CACHE" --output "$P0/tf"
python -B -m rd_hallucination.p0_report --run "$P0/tf" \
  --manifest "$P0/tf_selection/manifest.json" --output "$P0/tf_report"
```

Sample allocation is proportional Hamilton allocation over modality × artifact ×
GT answer, seed 42, stable stratum ordering; rare strata can receive zero rows.
`selection.json` records all 68 strata including zero allocations. The frozen
`Is there ...` wording is used for each question; original official-bank wording
is retained in `source_question`. No GT influences the verifier prompt or score.
Report includes overall/by-modality/per-stratum N (including unsampled strata), balanced accuracy,
yes recall, no specificity, invalid-answer rate, q AUROC, mean mass. Invalid text
counts as incorrect; exact lowercase `yes`/`no` is required after official strip.
Single-class AUROC/balanced accuracy is null, not zero. Sampling weights are not
applied to these diagnostic summaries.

If interrupted, preserve all files and run the same command with `--resume`,
using a NEW telemetry directory, for example `log_tf_resume01`:

```bash
python -B -m rd_hallucination.p0_timed --output "$P0/log_tf_resume01" -- \
  python -B -m rd_hallucination.p0 run --resume \
  --manifest "$P0/tf_selection/manifest.json" --data-root "$MEDIA" \
  --cache-dir "$CACHE" --output "$P0/tf"
```

Corrupt/partial JSON is a stop condition; code never truncates, deletes, repairs,
or overwrites it. Missing media fails before loading weights. A final report
requires every manifest question. If balanced accuracy approaches 0.5 or no
specificity is low, report to the user before considering M1.

## 3. P0b: ~100 train Type-B samples

```bash
python -B -m rd_hallucination.p0 select-claims \
  --train "$REPO/baseline_data/splits/v1/train.csv" --n 100 --seed 42 \
  --output "$P0/claim_selection"
python -B -m rd_hallucination.manifest \
  --val "$P0/claim_selection/samples.csv" --benchmark-root "$MEDIA" \
  --output "$P0/claim_collects"
```

The legacy manifest option is named `--val`; its input here is the newly sampled
**train-only** CSV. Eligibility matches step 0 (fake + real with eval_real=1).
Allocation is proportional by task × fake/real. Dual-column real images/videos
use separate `main`/`realvideo` batches, original collect IDs, and exact canonical
paths. Do not combine batches before mapper/converter identity resolution.

Run the existing step-0 planner commands sequentially via the official CLIs.
This block executes the argument lists returned by the planner (no shell parsing).
Every detector task and every mapper batch receives separate telemetry/log files.

```bash
python -B - <<'PY'
import json, os, subprocess, sys
from pathlib import Path
from rd_hallucination.pipeline import commands
p = Path(os.environ['P0'])
manifest = p / 'claim_collects'
config = json.loads((manifest / 'manifest_config.json').read_text())
cache = os.environ['CACHE']
def timed(tag, command):
    subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.p0_timed',
                    '--output', str(p / ('log_' + tag)), '--', *command], check=True)
for i, command in enumerate(commands('detection', manifest=manifest, run=p/'B', cache_dir=cache)):
    timed(f'B_{i:02}', command)
for batch, tasks in config['batches'].items():
    if not tasks:
        continue
    for command in commands('mapper', batch=batch, input_root=p/'B'/batch/'models'/'Qwen3-VL-8B-Instruct',
                            output=p/'mapB', cache_dir=cache):
        timed('mapB_' + batch, command)
PY
```

Exact detector arguments are those in `rd_hallucination/pipeline.py:32`: official
`inference.cli.run_detection`, Qwen/Qwen3-VL-8B-Instruct, seed 42,
`--max-new-tokens 256 --video-max-frames 16 --gpus 0 --preview-policy skip`,
explicit cache and filtered collect names. Dtype auto resolves to the step-0
bf16 checkpoint. Exact mapper arguments are the planner's
`rd_hallucination.mapper_launch --backend local --model-id Qwen/Qwen3-8B
--analysis-field response --max-new-tokens 1024 --modalities image video
--cache-dir ...`; launcher invokes the official mapper with thinking disabled,
greedy. No Type-A call is needed. Commands, cwd, start/end/exit, sampled whole-GPU
peak are saved in each `log_*/telemetry.json` with complete `stdout.log`.

Before accepting outputs, validate with the existing amendment-3 rules:

```bash
python -B -m rd_hallucination.validate \
  --input "main=$P0/mapB/main" --input "realvideo=$P0/mapB/realvideo" \
  --output "$P0/claim_validation.json"
```

If no realvideo batch was selected, omit its `--input` everywhere below. If
validation fails, STOP and inspect. Valid-equivalent needs no handled entry.
Unacceptable records require explicit review and an existing-format hash-bound
handled list; do not invent resolutions. The following preparation command omits
`--handled-list`; add `--handled-list "$P0/claim_handled.json"` only after that
review. Preparation checks identity AND path equality across crosswalk,
predictions, and mapping, plus train membership; unresolved invalid rows fail.

```bash
python -B -m rd_hallucination.p0 prepare-claims \
  --train "$REPO/baseline_data/splits/v1/train.csv" \
  --crosswalk "$P0/claim_collects/crosswalk.csv" --gt-root "$GT" \
  --predictions "main=$P0/B/main/models/Qwen3-VL-8B-Instruct" \
  --predictions "realvideo=$P0/B/realvideo/models/Qwen3-VL-8B-Instruct" \
  --mapping "main=$P0/mapB/main" --mapping "realvideo=$P0/mapB/realvideo" \
  --output "$P0/claims"
python -B -m rd_hallucination.p0_timed --output "$P0/log_claim_verify" -- \
  python -B -m rd_hallucination.p0 run \
  --manifest "$P0/claims/manifest.json" --data-root "$MEDIA" \
  --cache-dir "$CACHE" --output "$P0/claim_verification"
python -B -m rd_hallucination.p0_report \
  --run "$P0/claim_verification" --manifest "$P0/claims/manifest.json" \
  --samples "$P0/claims/samples.json" --output "$P0/claim_report"
```

Optional handled sensitivity uses the same report command with
`--include-handled-official-parse --output "$P0/claim_report_sensitivity"`.
Primary scope is `valid_or_equivalent`; sensitivity scope is `official_parse_all`.
Every official-parser True claim is verified, even on handled invalid records;
unknown labels dropped by that parser remain dropped. Zero-claim samples remain
in the sample denominator. Real images from video tasks use source image media
preprocessing, while report grouping keeps the task modality as in amendment 1.

Report: q distributions/AUROC for claimed-with-GT versus claimed-without-GT
(fake, matched nonempty GT only), real claims separately, claims per sample,
GT unmatched/zero counts, valid-equivalent and handled-excluded counts, and
would-be deletion rate/CHAIR/Cover at 0.3/0.4/0.5/0.6/0.7 plus baseline. Scores
are sample-macro, use the official shared vocabulary, keep detection fixed,
and preserve the authentic/empty-list CHAIR penalty. This is descriptive only:
**no chosen τ, no rewritten mapper checklist.** Not mentioned ≠ GT no; real media
can contain actual blur/noise. Each table carries:
**mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens**.

## 4. Cost, reproducibility, and stop conditions

- Single-token mode aggregates the unique token IDs across `yes/Yes/YES` and
  `no/No/NO`, with/without leading space, using raw first-step logits. q is the
  normalized yes probability, mass is the sum of candidate probabilities.
- If any inspected candidate is multi-token, explicitly score lowercase `yes`
  and `no` sequences without leading space or EOS. Teacher-forced generation
  uses raw conditional logits before forcing; q/mass then describe those
  disjoint sequence-prefix events. Metadata records this semantic change.
  This needs three generate calls per question instead of one.
- Greedy TF uses official max_new_tokens=512, temperature=0, do_sample=False,
  seed=42, bf16, official SDPA and processor. No retry changes the question or
  suppresses invalid text. Generation keeps raw logits for the continuation;
  worst-case extra storage is about 512 × vocabulary_size × 4 bytes (~0.3 GiB
  for 152k tokens), plus generation working memory. Check smoke VRAM before full
  runs. Only candidate first-step logits persist to disk.
- Smoke: 5 verifier calls (current deterministic sample: 2 image / 3 video,
  all yes GT; this only tests execution). P0a: 1,000 (368 image / 632 video,
  63 observed strata; 5 of the 68 population strata have zero allocation).
  P0b: 100 samples (50 fake / 50 real, 36 image-task / 64 video-task,
  91 main / 9 realvideo), 100 detector + 100 mapper calls,
  plus K verifier calls, where K is the number of official True claims across
  all 100 samples (0–2,700); `claims/selection.json` gives exact K before inference.
  Multi-token fallback triples verifier generate calls. Resumes log calls made
  in that attempt and skip counts, not estimates.
- `attempt_*.json` logs verifier wall time (including load), UTC start/end, exit,
  exact completed/skipped counts, calls, peak allocated/reserved CUDA bytes.
  The outer monitor also records 1-second sampled whole-GPU usage; it can miss
  brief peaks. Sum attempts for resumed runtime. No remote cost was measured
  locally; estimate full cost from smoke seconds/question and observed K.
- To check frozen-spec §7.A.5, make a second NEW verifier run on the same five
  smoke questions. Compare text exactly and abs(q1-q2)<1e-4. This is an additional
  5 calls; expand to 10 questions before any later M1 implementation. Differences
  must be reported; do not edit scores to agree.
- Stop on population/group discrepancy, missing media/GT unexpectedly affecting
  eligible fake samples, unresolved mapper outputs, failed commands, OOM, or
  corrupt resume records. Report poor P0 discrimination before proposing M1.

Official provenance (relative to `repo/TriDF/3_Benchmark/`):
`inference/prompt.py:138` (guide),
`inference/cli/run_perception_tf_ver2.py:27` (verbatim SYSTEM_HINT),
`inference/dataio/tf_questions.py:115` (file discovery), `:147` (path resolution),
`inference/wrappers/qwen.py:285` (messages), `:314` (generate preprocessing),
`:344` (greedy args), `:360` (Tensor continuation),
`inference/runner/common.py:175` (per-item override reset),
`inference/runner/vote_parser_robustness.py:156` (official artifact parser),
`inference/cal_score.py:281` (Type-B classification penalty).
No official code is copied or modified. The verifier composes the official
wrapper and intercepts only model.generate's return format.
