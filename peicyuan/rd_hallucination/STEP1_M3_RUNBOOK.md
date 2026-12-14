# Frozen M3 r2: server execution

Layout note: commands and recorded paths below use the original/server layout `<repo>/rd_hallucination` with `PYTHONPATH=<repo>`. For the relocated local package use `PYTHONPATH=<repo>/peicyuan`, prefix package file paths with `peicyuan/`, and keep cwd at the repo root for `baseline_data/...` defaults. See [README.md](README.md) for local setup.

Implementation and local tests are CPU-only. The inference commands below are for
the server operator; they have not been run locally. Never alter TriDF, original
step-0 runs, or historical results. Every output directory below must be new.

M3 is exploratory after M2 on this **reused val** population. The category
comparison was also motivated by inspection of val GT statistics
(`descriptive_20261214`). Category precisions and thresholds are fitted on train
only; categories are not hardcoded. Gray, sham contrast, and M3+category remain
descriptive regardless of their results. GT-supported/unsupported is not a claim
of complete GT or proof of language priors. Image P0 motivation: official AUROC
0.502, definition AUROC 0.539.

Reference context: VCD [arXiv:2311.16922](https://arxiv.org/abs/2311.16922)
contrasts original/distorted visual input distributions during decoding; the
frozen brief cites LBYJ [arXiv:2609.35536](https://arxiv.org/abs/2609.35536) for
white-box blurred-image attention contrast. These references are supplied by the
brief and were not fetched in this no-network implementation session. M3 instead
uses post-hoc per-claim conditional q = p_yes/(p_yes+p_no), with fixed weights.

## Environment and common evaluator

Run in bash. Choose fresh T and V directories once; do not rerun a block into an
existing directory. GPU visibility is an operator choice for server inference;
analysis, projection, ablation, application, comparison, and evaluation use CPU.

```bash
set -euo pipefail
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export REPO="$HOME/cvpdl/final/repo"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export T="$HOME/cvpdl/final/runs/m3_train_001"
export V="$HOME/cvpdl/final/runs/m3_val_001"
export MD="models/Qwen3-VL-8B-Instruct"
cd "$REPO"

# Arguments: crosswalk, image population CSV, prediction B/main root,
# mapper main root, handled JSON, new evaluation directory.
# A1 includes original loader manifests. For projected val they were rebuilt
# from exactly the selected original prediction samples, without changing IDs.
eval_main() {
  local cross="$1" pop="$2" det="$3" map="$4" handled="$5" out="$6"
  test ! -e "$out"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.validate \
    --input "main=$map" --handled-list "$handled" --output "$out/validation.json"
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.check_sets \
    --val "$pop" --crosswalk "$cross" --loaded "main=$det/tasks" \
    --predictions "main=$det/$MD" --mapping "main=$map" --type B \
    --view official --output "$out/A1.json"
  CUDA_VISIBLE_DEVICES='' python -B -m inference.convert_mapping_result_to_eval_csv \
    --input-root "$map" --output-root "$out/converted/main" \
    --model Qwen3-VL-8B-Instruct --benchmark typeb_oeq --modality image \
    --prefer-source-id > "$out/convert.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.cal_score \
    --eval-root "$out/converted/main" --gt-root "$GT" \
    --benchmark-task typeb_oeq --output "$out/official.csv" > "$out/official.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.eval_accuracy \
    "$det/$MD" --strict --output "$out/accuracy.csv" > "$out/accuracy.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.metrics \
    --crosswalk "$cross" --predictions "main=$det/$MD" --mapping "main=$map" \
    --handled-list "$handled" --gt-root "$GT" --type B \
    --output "$out/extra" > "$out/extra.log" 2>&1
}
```

`official.csv` is the official cal_score output, kept separately from R5 and E1.
R5 includes all baseline accepted fake samples with matched, nonempty GT,
including detector false negatives and empty checklists. E1 additionally requires
a baseline Manipulated verdict. Deletion does not change membership; an empty
checklist has CHAIR=1. Paired deltas are policy minus baseline. The compare tool
always asserts populations, even without `--assert-population`.

## Phase T: image-only train, seed 42, 200 samples

```bash
test ! -e "$T"
mkdir -p "$T/splits"
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os, shutil
from pathlib import Path
from rd_hallucination.common import read_csv, write_csv, write_json
t = Path(os.environ['T']); source = Path(os.environ['REPO'])/'baseline_data/splits/v1'
fields, rows = read_csv(source/'train.csv')
write_csv(t/'splits/train.csv', [r for r in rows if r['task'].startswith('img_')], fields)
# Sibling FULL splits are required for the train group-disjointness audit.
for name in ('val', 'test_id', 'test_ood'):
    shutil.copyfile(source/(name+'.csv'), t/'splits'/(name+'.csv'))
write_json(t/'handled.json', [])
PY
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.p0 select-claims \
  --train "$T/splits/train.csv" --n 200 --seed 42 --output "$T/selection"
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.manifest \
  --val "$T/selection/samples.csv" --benchmark-root "$MEDIA" --output "$T/manifest"

# The step-0 planner fixes detector greedy 256 tokens / seed 42 and mapper
# Qwen3-8B greedy, thinking off, 1024 tokens. All commands use the explicit cache.
CUDA_VISIBLE_DEVICES=0 python -B - <<'PY'
import json, os, subprocess
from pathlib import Path
from rd_hallucination.pipeline import commands
t = Path(os.environ['T']); manifest = t/'manifest'; cache = os.environ['CACHE']
for cmd in commands('detection', manifest=manifest, run=t/'B', cache_dir=cache):
    subprocess.run(cmd, check=True)
config = json.loads((manifest/'manifest_config.json').read_text())
assert not config['batches'].get('realvideo'), 'image tasks only'
for cmd in commands('mapper', batch='main', input_root=t/'B/main/models/Qwen3-VL-8B-Instruct',
                    output=t/'mapB', cache_dir=cache):
    subprocess.run(cmd, check=True)
PY
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.validate \
  --input "main=$T/mapB/main" --handled-list "$T/handled.json" --output "$T/validation.json"
```

If validation fails, stop. Review invalid responses and author exact SHA-bound
handled acknowledgments only where justified; use a fresh validation output when
resuming. Do not repair malformed responses or change their bytes.

```bash
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.p0 prepare-claims \
  --population train --train "$T/splits/train.csv" --crosswalk "$T/manifest/crosswalk.csv" \
  --predictions "main=$T/B/main/$MD" --mapping "main=$T/mapB/main" \
  --handled-list "$T/handled.json" --gt-root "$GT" --output "$T/claims"

# Inspect the installed decoder before generating anything. The local Python
# environment lacked qwen_vl_utils, so its installed-loader test was skipped.
# This server audit records wrapper/vision_process.py SHA256 and refuses unknown
# or EXIF-transposing loaders. Do not bypass a refusal: review and stop that part.
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
from rd_hallucination.m3_ablate import inspect_loader
print(inspect_loader())
PY
CUDA_VISIBLE_DEVICES='' python -B -m pytest \
  rd_hallucination/tests/test_m3_ablate.py -q -p no:cacheprovider \
  --basetemp="$T/loader_test_tmp"
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_ablate \
  --manifest "$T/claims/manifest.json" --data-root "$MEDIA" --output "$T/ablations"
for kind in orig blur gray sham; do
  root="$MEDIA"; if [ "$kind" != orig ]; then root="$T/ablations/$kind"; fi
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.p0 run \
    --manifest "$T/claims/manifest.json" --data-root "$root" \
    --cache-dir "$HOME/.cache/huggingface/hub" --question-variant official \
    --output "$T/verify_$kind"
done
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_analyze \
  --manifest "$T/claims/manifest.json" --samples "$T/claims/samples.json" \
  --groups "$T/splits/train.csv" --inventory "$T/ablations/m3_inventory.json" \
  --orig "$T/verify_orig" --blur "$T/verify_blur" --gray "$T/verify_gray" \
  --sham "$T/verify_sham" --bootstrap 2000 --output "$T/analysis"
eval_main "$T/manifest/crosswalk.csv" "$T/selection/samples.csv" \
  "$T/B/main" "$T/mapB/main" "$T/handled.json" "$T/eval_baseline"
export RULE="$T/analysis/frozen_rule.json"
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import json, os
r = json.load(open(os.environ['RULE']))
print(json.dumps({k:r[k] for k in ('gate','selected_m3','selected_category','category_allowed')}, indent=2))
PY
```

Do not edit the frozen JSON. R3 requires AUROC(s_blur)>=0.65, positive AUROC
improvement over q_orig, nontrivial feasible M3 with lower CHAIR than keep_all,
lower CHAIR than the best feasible q_orig policy, and lower CHAIR than the matched
random mean. Report group CIs; the AUROC screen is not a significance test. Failed
gate means **insufficient evidence under this protocol**. Category has its own
qualification and may run on val without any verifier/GPU even if M3 fails.

## Phase V: project the existing 201 image identities

Run once after freezing. Do not regenerate detection or mapper inference.
Projection checks the exact `(batch, task, runner_sample_id)` and source paths;
it copies individual prediction/mapping bytes and freezes the handled list.

```bash
export FULL="$HOME/cvpdl/final/runs/full"
export CROSS="$HOME/cvpdl/final/runs/m2_img/manifest/crosswalk.csv"
test ! -e "$V"
mkdir -p "$V"
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from rd_hallucination.common import read_csv, write_csv
_, cross = read_csv(os.environ['CROSS'])
assert len(cross) == 201 and all(r['task'].startswith('img_') and r.get('batch','main')=='main' for r in cross)
fields, rows = read_csv(Path(os.environ['REPO'])/'baseline_data/splits/v1/val.csv')
paths = {r['sample_path'] for r in cross}
chosen = [r for r in rows if r['sample_path'] in paths]
assert len(chosen) == 201 and len({r['group_id'] for r in chosen}) == 84
write_csv(Path(os.environ['V'])/'images.csv', chosen, fields)
PY
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_project \
  --crosswalk "$CROSS" --predictions "$FULL/B/main/$MD" --mapping "$FULL/mapB/main" \
  --handled-list "$FULL/eval/B_handled.json" --output "$V/projected"
export DET="$V/projected/B/main" BASEMAP="$V/projected/mapB/main"
export HANDLED="$V/projected/handled.json" VCROSS="$V/projected/crosswalk.csv"
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.p0 prepare-claims \
  --population val --val-csv "$V/images.csv" --crosswalk "$VCROSS" \
  --predictions "main=$DET/$MD" --mapping "main=$BASEMAP" \
  --handled-list "$HANDLED" --gt-root "$GT" --output "$V/claims"
eval_main "$VCROSS" "$V/images.csv" "$DET" "$BASEMAP" "$HANDLED" "$V/eval_baseline"
```

M3 branch (the guard prevents GPU work if the train gate failed):

```bash
if python -B -c 'import json,os,sys; sys.exit(0 if json.load(open(os.environ["RULE"]))["m3_allowed"] else 1)'; then
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_ablate \
    --manifest "$V/claims/manifest.json" --data-root "$MEDIA" \
    --kinds blur --output "$V/ablations"
  # Optional sham sensitivity: choose --kinds blur sham ABOVE before generation,
  # then run the same p0 command with root=$V/ablations/sham into verify_sham.
  for kind in orig blur; do
    root="$MEDIA"; if [ "$kind" = blur ]; then root="$V/ablations/blur"; fi
    CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.p0 run \
      --manifest "$V/claims/manifest.json" --data-root "$root" \
      --cache-dir "$HOME/.cache/huggingface/hub" --question-variant official \
      --output "$V/verify_$kind"
  done
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_apply \
    --rule "$RULE" --policy m3 --manifest "$V/claims/manifest.json" \
    --samples "$V/claims/samples.json" --mapping "$BASEMAP" --handled-list "$HANDLED" \
    --orig "$V/verify_orig" --blur "$V/verify_blur" \
    --inventory "$V/ablations/m3_inventory.json" --output "$V/m3"
  eval_main "$VCROSS" "$V/images.csv" "$DET" "$V/m3/mapB/main" "$HANDLED" "$V/eval_m3"
  RANDOM_ARGS=()
  for seed in $(seq 0 99); do
    CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_apply \
      --rule "$RULE" --policy random_matched --seed "$seed" \
      --manifest "$V/claims/manifest.json" --samples "$V/claims/samples.json" \
      --mapping "$BASEMAP" --handled-list "$HANDLED" \
      --orig "$V/verify_orig" --blur "$V/verify_blur" \
      --inventory "$V/ablations/m3_inventory.json" --output "$V/random_$seed"
    eval_main "$VCROSS" "$V/images.csv" "$DET" "$V/random_$seed/mapB/main" \
      "$HANDLED" "$V/eval_random_$seed"
    RANDOM_ARGS+=(--random-policy "$seed=$V/eval_random_$seed/extra/per_sample.json")
  done
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_compare \
    --baseline "$V/eval_baseline/extra/per_sample.json" --policy "$V/eval_m3/extra/per_sample.json" \
    --groups "$V/images.csv" --assert-population --bootstrap 10000 \
    "${RANDOM_ARGS[@]}" --output "$V/paired_m3.json"
fi
```

Independent secondary category branch (no ablations or verifier scores needed):

```bash
if python -B -c 'import json,os,sys; sys.exit(0 if json.load(open(os.environ["RULE"]))["category_allowed"] else 1)'; then
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_apply \
    --rule "$RULE" --policy category --manifest "$V/claims/manifest.json" \
    --samples "$V/claims/samples.json" --mapping "$BASEMAP" \
    --handled-list "$HANDLED" --output "$V/category"
  eval_main "$VCROSS" "$V/images.csv" "$DET" "$V/category/mapB/main" "$HANDLED" "$V/eval_category"
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_compare \
    --baseline "$V/eval_baseline/extra/per_sample.json" \
    --policy "$V/eval_category/extra/per_sample.json" --groups "$V/images.csv" \
    --assert-population --bootstrap 10000 --output "$V/paired_category.json"
fi
```

Report official cal_score outputs separately from fixed-population R5 and E1;
report delta Cover/CHAIR/F0.5/Acc with primary group and secondary row CIs. Primary
success requires the upper CHAIR delta CI below zero and point delta Cover>=-0.02.
Acc must remain unchanged for M3/category/random because the detector bytes and
mapper source metadata are preserved. The 100-seed range is a **randomization
range**, not a group-bootstrap CI. Never select/promote a method on val results.

Recompute M2 group intervals using the same `m3_compare` CLI, passing its existing
baseline and M2 `per_sample.json`/CSV as `--baseline` and `--policy`, and the exact
image split CSV as `--groups`; write a new output path. Any population mismatch
must stop the comparison and be investigated, rather than intersecting rows.

Local/full CPU check (always use a fresh basetemp):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -B -m pytest \
  rd_hallucination/tests -q -p no:cacheprovider \
  --basetemp=rd_hallucination/.test_tmp/m3_server_full_001
```
