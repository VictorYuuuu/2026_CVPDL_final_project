# Step 1 BI: frozen r3 CPU run

Implements `spec_step1_bi.md`, precedence r3 notes > r2 > r1 > r0.
Only saved H features are read. No inference, GPU, downloads, network, test split,
or writes to H, teammate directories or TriDF. The four BI source files must be
installed before starting: their hashes are bound when MQT is fitted.

Source attribution: Wu Pengyuan, `rd_pengyuan/image_eval.py` (`lr`, `mqt_x`)
and `spec_metrics.py`, commit `e9825f8c09713d856485dd6486abe9117321e2fe`.
MQT is a FIT-only rebuild on our population, not his train+val/test_id result.

## Server environment (old layout)

Run from the repository root. Each output directory must be absent. BI itself
must not pre-exist. Preserve every historical input and any untracked files.

```bash
set -euo pipefail
export REPO="$HOME/cvpdl/final/repo"
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export T3="$HOME/cvpdl/final/runs/m3/T"
export V3="$HOME/cvpdl/final/runs/m3/V"
export H="$HOME/cvpdl/final/runs/h_full"
export BI="$HOME/cvpdl/final/runs/bi"
export HM="$H/membership_full/membership.json"
cd "$REPO"
test ! -e "$BI"
test -f "$HM"
test -f "$H/freeze/frozen.json"
test -f "$H/val/report.json"
test -f "$H/val/official/official.csv"
test -f "$V3/eval_baseline/official.csv"
mkdir -p "$BI/logs"

logged() {
  local name="$1"; shift
  test ! -e "$BI/logs/$name.log"
  local rc=0
  "$@" > "$BI/logs/$name.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$BI/logs/$name.rc"
  cat "$BI/logs/$name.log"
  test "$rc" = 0
}
logged tests python -B -m pytest rd_hallucination/tests -q -p no:cacheprovider \
  --basetemp="$BI/test_tmp"
```

The A0 historical official reference is `$V3/eval_baseline/official.csv`, the
baseline evaluation produced by `STEP1_M3_RUNBOOK.md`. A1 uses the stored H
official CSV. Both must exist; never manufacture an expected value by rescoring
val. The historical R5 references are `baseline_R5` and `H_R5` in H's val report.

## FIT-only MQT

```bash
logged fit_mqt python -B -m rd_hallucination.bi_analyze fit-mqt \
  --membership "$HM" --features "$H/features_FIT" --output "$BI/mqt"
```

Fits StandardScaler + LogisticRegression(C=.1, max_iter=5000), on det30,
mean(float32(16 art24 states)), then the source author's five task indicators.
Fake iff decision_function > 0. FIT must be complete; BI does not silently
train on a subset. `mqt.json` binds FIT identities, source hashes and versions.

## DEV selection and full dry run

DEV mapping/handled inputs below are the matching full-train inputs from
`STEP1_Z_RUNBOOK.md`, not the projected val inputs. DEV samples select policies;
the H membership restricts the feature/sample join to exactly DEV.

```bash
logged train python -B -m rd_hallucination.bi_analyze train \
  --membership "$HM" --heads "$H/heads" --mqt "$BI/mqt" \
  --features "$H/features_DEV" --samples "$T3/claims/samples.json" \
  --groups "$T3/splits/train.csv" --mapping "$T3/mapB/main" \
  --handled-list "$T3/handled.json" --gt-root "$GT" \
  --h-rule "$H/freeze/frozen.json" --h-report "$H/val/report.json" \
  --a0-official "$V3/eval_baseline/official.csv" \
  --a1-official "$H/val/official/official.csv" \
  --bootstrap 2000 --output "$BI/train"
```

`grids.json` saves all 76 keep/add combinations for each of A2 and A4, including
the 11 deletion-only rows and each 10-row diagonal for A3/A4b. None keep means
never delete; none add means never add. Objective: highest R5 F0.5, lower CHAIR,
higher Cover, larger add threshold, larger keep threshold; none add ranks above
numeric thresholds. A1-F is the best deletion-only row. No A2-strict arm.

The FIT fake prior comes directly from H's `fit_targets.npz`, joined by path to
the FIT membership tasks. It uses `(s+5*P_cat)/(n+5)`, `P_cat=(s+1)/(n+2)`.
Top-5 uses unsmoothed frequencies, stable IMAGE_ARTIFACTS order on ties; it
always predicts fake. A missing FIT fake task makes top-5 undefined and stops.

`train/dry_run` runs the same evaluator used by val on DEV. All 11 rows
(A0, A1, A2, A3, A4, A4b, A1-F, A3-ref, B50-Q, A5, top-5) pass through the
real exporter, official converter and cal_score. A5 and top-5 rewrite every
verdict and list, including handled exclusions. Converted CSV verdicts must
equal the arm verdicts on every image. Official numbers are also checked against
independent internal arithmetic over all annotated fakes. DEV exports, official
logs/return codes, report, summary and per-image JSON are retained.

Inspect `$BI/train/report.json`, `grids.json`, `prior.json`, and
`dry_run/summary.md` before freeze. Generator metadata is optional in historical
samples: DEV GIP is explicitly null with a reason if unavailable, never inferred
from a filename. DEV grounded Cover is descriptive and never a selection input.

## Freeze, then one exploratory val application

Freeze binds the chosen DEV policies, prior, MQT head, H heads and history,
training artifacts, code (including the official scorer/converter), and all val
input file hashes. It hashes val bytes without interpreting val labels.
`val` accepts only this freeze and a new output directory: it cannot receive
alternate thresholds or substitute inputs. Keep the entire BI tree and original
input paths in place; changing code requires starting a new development run.

```bash
logged freeze python -B -m rd_hallucination.bi_analyze freeze \
  --training "$BI/train" --features "$H/features_val" \
  --samples "$V3/claims/samples.json" --groups "$V3/images.csv" \
  --mapping "$V3/projected/mapB/main" \
  --handled-list "$V3/projected/handled.json" --gt-root "$GT" \
  --output "$BI/freeze"

logged val python -B -m rd_hallucination.bi_analyze val \
  --rule "$BI/freeze/frozen.json" --output "$BI/val"
```

Order is enforced: verify frozen hashes; reproduce historical A0/A1 OUTPUT
R5 numbers and both stored official rows; write `reproduction.json`; exclusively
create `$BI/freeze/val_started.json`; only then construct and score new arms.
Historical numbers must match exactly (H's mean arithmetic is reused).
Independent internal-versus-official arithmetic checks allow 1e-12 for summation
rounding. A failed reproduction writes no receipt and no new-arm score.
It leaves diagnostics under that output directory: investigate and use a new
output path after resolving the cause. Once the receipt exists, do not rerun,
delete it, create another freeze to evade it, or reset any output. Failures after
the receipt consume the application and require reporting the incomplete run.

## Reading the outputs

`val/summary.md` contains one table each for output metrics, paired contrasts,
raw Spec metrics/contrasts, provenance coverage, selected thresholds and category
additions/deletions. `val/report.json` is the numeric record with eligible N,
denominators, reasons for nulls and valid bootstrap replicate counts. Official
scores stay under `val/<arm>/official/official.csv`, with converter/scorer logs
and return codes. The five non-ACCEPTABLE fakes remain in official scoring but
are excluded from fixed R5. Acc uses all 201 images. E1 remains the baseline
Qwen-positive R5 population (50), even for A5.

`val/per_image.json` is separate from the aggregate report: each arm/image has
its verdict, output and raw category lists, all 16 named ICB probabilities, and
each output item's provenance bucket. This supports later qualitative review;
no text is generated for added categories. B50-C is an alias of A5, not another
scoring arm. B50-Q and the fixed references use strict logit > 0; grid policies
use p >= threshold. A3 is A2's diagonal with identical out-of-16 and exclusion
handling. A3-ref is the fixed strict pure-16 reference; A5 raw equals A3-ref raw.

Spec v1 uses raw lists on the fixed M mask, explicitly projected to 16 categories.
Real-image hallucination, paired grounded Cover and memorization share have
eligible N and group CIs; paired differences are A2raw-A4raw and A3raw-A4braw.
Precomputed per-image items are weighted with the same group draws for every
arm; paired-real category unions are not reconstructed inside resamples. GIP
is not reported on val (zero eligible cells at min_n=5). Nulls mean empty or
undefined denominators, not zero.

The compact coverage table separates fakes/reals and every category/bucket.
Item shares use all listed items on arm-fake-called images. Image coverage uses
all arm-fake-called images including empty lists. Bucket precision uses fixed
R5 fakes only. Absent/invalid original verdict/mapping is a separate bucket.
Original text means category matched to immutable original manipulated-response
text, not correctness, causality or generated explanation quality.

C1 is BI policy vs frozen H policy. C2 compares A2 with DEV-selected A3; C3
replaces ICB with the specified prior. Improvement requires paired CI lower
bound > 0; an entirely negative CI supports lower F0.5, and a CI containing
zero shows no demonstrated difference. Without positive C2,
there is no evidence Qwen's stated list helps beyond ICB; without positive C3,
there is no evidence of looking beyond the prior under the paper metric.
A2 versus A1-F is descriptive evidence about additions. A5 minus B50-Q is the
combined verdict/list-handling difference, not an isolated verdict intervention.
The Qwen-verdict R5 F0.5 ceiling is 50/97 = .515464, not a ceiling for A5/top-5.
No multiplicity correction; all val results remain exploratory.

## Local required verification

From the local repository root (package lives under `peicyuan`):

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/bi_impl
```

On PowerShell set the same three environment variables with `$env:NAME=...`
before the identical `python -B -m pytest ...` invocation. Use the designated
absent basetemp; do not remove pre-existing directories to make a rerun work.
Server acceptance still requires the full suite and actual stored-H reproduction;
local tests use synthetic populations and the real official converter/scorer.
