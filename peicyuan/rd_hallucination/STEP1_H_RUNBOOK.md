# Frozen H r0+r1+r2+r3: offline server commands

All val results are exploratory. The source author's layers, C and features were
selected using train+val; our val is reused, and DEV threshold selection is
optimistic. Success means better GT-support prediction for Qwen claims than
verbal and no-look baselines. Failure means no demonstrated incremental value
under this protocol. No MQT, test split, model downloads or new prompts.

Implementation tests are CPU-only. GPU commands below are for the server
operator. The package is `rd_hallucination` in the old server layout; locally
use `PYTHONPATH=peicyuan`. No command edits teammate code, M3 inputs or TriDF.
Every output directory must be absent. Only extraction accepts explicit resume
with identical inputs/config/code; saved failures stay failures. An interrupted
unpublished npz is preserved and a new attempt is written, without deleting it.

```bash
set -euo pipefail
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export REPO="$HOME/cvpdl/final/repo"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export T3="$HOME/cvpdl/final/runs/m3/T" V3="$HOME/cvpdl/final/runs/m3/V"
export H="$HOME/cvpdl/final/runs/h"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export M3RULE="$T3/analysis/frozen_rule.json"
cd "$REPO"
test -d rd_hallucination
test -f "$T3/selection_audit/samples.csv"
test -f "$T3/selection_audit/selection.json"
test -f "$T3/splits/val.csv"
test -f "$M3RULE"
test ! -e "$H"
mkdir -p "$H/logs"

# Set this in the launcher: only GPU2 is free. The Python modules never assign it.
export CUDA_VISIBLE_DEVICES=2
: "${CUDA_VISIBLE_DEVICES:?Launcher must choose GPU2}"
test "$CUDA_VISIBLE_DEVICES" = 2

logged() {
  local name="$1"; shift
  test ! -e "$H/logs/$name.log"
  test ! -e "$H/logs/$name.rc"
  local rc=0
  "$@" > "$H/logs/$name.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$H/logs/$name.rc"
  return "$rc"
}

logged versions env CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import sys, transformers, sklearn, numpy, torch, qwen_vl_utils
print(sys.version)
print('transformers', transformers.__version__, 'sklearn', sklearn.__version__)
print('numpy', numpy.__version__, 'torch', torch.__version__)
assert transformers.__version__ == '4.57.6'
assert sklearn.__version__ == '1.9.1'
PY
logged tests env CUDA_VISIBLE_DEVICES='' python -B -m pytest rd_hallucination/tests \
  -q -p no:cacheprovider --basetemp="$H/test_tmp"
```

No installation is needed: sklearn 1.9.1 and qwen_vl_utils are already present.
The loader uses `maybe_localize`, as `verify.load_verifier` does, resolves an
immutable HF snapshot, and uses `local_files_only=True`, bf16 and sdpa. It
does not change default image pixels. Token candidates are the source's first
IDs for yes/Yes, no/No, leading-space Authentic/Manipulated; duplicates are
preserved. This differs intentionally from P0 token aggregation. Every detection
and artifact forward runs unbatched (batch 1) without padding. This deliberately
deviates from source batching to preserve its single-sequence semantics: the
real-model r2 smoke found bf16 left-padding batch-composition differences
(states 1.0, logprobs 0.4998), while hooks matched exactly. Extraction records
`batch=1` in `config.json`, binding this setting on resume.

## Membership, then smoke, before annotation-dependent fitting

Membership reads the split CSVs, the selected image CSV and the audit only.
It never loads claims/samples JSON or artifact GT. It asserts 200 selected DEV
images in 177 groups, 993 FIT images, 201 val images, and 314 excluded train
images in DEV groups. IDs are canonical media paths, avoiding unstable loader
IDs on the full split. Claim joins separately validate M3 runner identities.

```bash
logged membership env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_extract membership \
  --train "$T3/splits/train.csv" --val "$T3/splits/val.csv" \
  --selection-csv "$T3/selection_audit/samples.csv" --audit "$T3/selection_audit/selection.json" \
  --output "$H/membership_full"
export HM="$H/membership_full/membership.json"
logged smoke_r3 python -B -m rd_hallucination.h_extract smoke \
  --membership "$HM" --media-root "$MEDIA" --cache-dir "$CACHE" --output "$H/smoke_r3"
```

Inspect `$H/smoke_r3/smoke.json`: ten train images, two per task and both labels,
including the largest train image by original pixel count. All states/logprobs
must be finite. The two largest chosen images are each extracted twice
unbatched; detection and artifact states/logprobs must agree (logprob difference
<.01; fixed state absolute tolerance .1). One image also has the unchanged hook
versus `output_hidden_states[24/30]` checks (<1e-5). The report contains layer
norms, per-image time, mean seconds/image and the mean-based projection for
1394 images. `projected_seconds_1394_median` is median seconds/image times
1394, descriptive only; `fallback_required` still uses the frozen mean rule.
`$H/smoke` is the retained failed r2 smoke and must remain untouched. A failed
agreement raises a nonzero rc: investigate the port, without changing extraction
settings to get past the check.

If and only if the mean-based projection is >3 hours, freeze the whole-group FIT fallback now,
before parsing any annotation labels. Groups sort by sha256(group_id); the
crossing group is included when reaching >=700 images. This does not change
DEV, val or the excluded 314 images. Counts by task/label are recorded. Otherwise
use the full membership. The conditional command implements this decision.

```bash
if env CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import json, os, sys
s = json.load(open(os.environ['H']+'/smoke_r3/smoke.json'))
sys.exit(0 if s['fallback_required'] else 1)
PY
then
  logged fallback env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_extract fallback \
    --membership "$HM" --smoke "$H/smoke_r3/smoke.json" --output "$H/membership_fallback"
  export HM="$H/membership_fallback/membership.json"
fi
printf '%s\n' "$HM" > "$H/logs/active_membership.txt"
```

## Extract DEV, val, FIT, in that order

Val features can be extracted before freeze. No val claim annotations, scores or
diagnostics are loaded at this stage. Each split has `config.json`, immutable
`chunk_*.npz`/JSON pairs and a signed `inventory.json`: media SHA256, visual
token counts, timings and failures. Hidden states are fp16; logprobs are fp32;
det states are `[N,2,4096]` at 24/30, artifact states `[N,16,4096]` at 24.

```bash
for split in DEV val FIT; do
  logged "extract_$split" python -B -m rd_hallucination.h_extract extract \
    --membership "$HM" --split "$split" --media-root "$MEDIA" --cache-dir "$CACHE" \
    --chunk-size 20 --output "$H/features_$split"
done
```

For a genuinely interrupted run only, use the same command with `--resume` and
a fresh log name, e.g. `logged extract_FIT_resume1 ... --resume`. Do not rerun the
whole loop. Config, membership, code and saved media hashes must agree. A missing
image or failed forward is saved with status and no feature row. DEV/val claims
on such images receive null scores and forced retention. FIT refuses incomplete
extraction instead of silently changing its training population.

## FIT-only heads, then DEV analysis

All four heads and both scalers fit only FIT rows. Reals have all-zero artifact
labels; fake GT values are parsed only after selecting FIT identities. Every
used artifact must have at least one FIT positive and FIT must have both image
labels; a violation stops fitting. No refit on DEV/val occurs. Artifact hashes,
feature order, FIT IDs, prevalence and library versions are saved.

```bash
logged fit env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_icb fit \
  --membership "$HM" --features "$H/features_FIT" --gt-root "$GT" --output "$H/heads"
logged train env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_analyze train \
  --membership "$HM" --heads "$H/heads" --features "$H/features_DEV" \
  --manifest "$T3/claims/manifest.json" --samples "$T3/claims/samples.json" \
  --groups "$T3/splits/train.csv" --orig "$T3/verify_orig" --m3-rule "$M3RULE" \
  --bootstrap 2000 --output "$H/train"
```

`train/priors.json` binds five image-group folds (strata task, seed 0), every
training-fold P_cat/P_cat_task table and global fallback, plus the all-DEV table
for val. Only R5 claims train the priors. The report supplies full/common
population IDs and Ns for paired AUROCs, 2000 group-bootstrap intervals, within
category/cell diagnostics, a 200-permutation reference distribution with excluded
cells, deletion grids, best feasible q_orig, shared-mask matched-prior and 100
matched-random seeds. Intervals are conditional on fitted heads, prior
predictions and selected policy. No permutation p-value is claimed.

Inspect DEV layer24/30 detection accuracy and rung-2 versus q Spearman before
proceeding. Accuracy <.80 requests port investigation, not an extra scientific
gate: the initial analysis writes a STOP report. Once concrete investigation
resolves the issue, an operator may provide a JSON with `resolved: true` and
an `evidence` explanation using `--port-investigation PATH` and a fresh output
directory/log. The evidence is hash-bound in freeze. Do not override an
unresolved mismatch. Invalid in-16 claim rate >10% is an operational STOP and
cannot be overridden by this evidence. Out-of-16 claims are counted separately.

## Freeze, then exactly one val invocation

Freeze checks DEV inputs/code for changes, then binds membership, FIT artifact
files, DEV fold assignments, complete prior tables/formulas, threshold, original
q records, baseline M3 rule, DEV scores/report and code SHA256. Do not edit any
bound file afterwards. A scientific gate failure can freeze and authorize only
standalone exploratory val AUROC diagnostics; an operational STOP cannot freeze.

```bash
logged freeze env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_analyze freeze \
  --training "$H/train" --membership "$HM" --heads "$H/heads" --output "$H/freeze"
logged val env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.h_analyze val \
  --rule "$H/freeze/frozen.json" --membership "$HM" --heads "$H/heads" \
  --features "$H/features_val" --manifest "$V3/claims/manifest.json" --samples "$V3/claims/samples.json" \
  --groups "$V3/images.csv" --m3-rule "$M3RULE" --mapping "$V3/projected/mapB/main" \
  --handled-list "$V3/projected/handled.json" --gt-root "$GT" \
  --bootstrap 2000 --output "$H/val"
```

The exclusive `freeze/val_started.json` receipt is written before val label
access; a second invocation is refused even with a new output directory. A
partial/failed val remains a consumed val attempt: retain its logs and report
the failure. Gate pass applies the frozen sigmoid threshold once, reports
paired group CIs versus baseline and M3's category filter (the existing Z
rho=.40 path), and E2 real-image claim rates. Official scores use the unchanged
Z exporter/converter/cal_score path, with nested log/rc files under `val/official`.
Optionally supply `--z2-report PATH_TO_EXISTING_Z2_VAL_REPORT` to include its
already available selected row as a descriptive reference; it never selects H.
Gate failure produces only standalone H AUROC diagnostics, status counts and
null-safe scores, with no filtering, official export, E2 or success claim.

Local acceptance command (POSIX environment assignment syntax):

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/himpl2
```
