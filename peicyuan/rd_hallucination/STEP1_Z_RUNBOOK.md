# Frozen Z r0+r1+r2: offline server execution

Z2 is primary; Z1 is a separate spatial-specificity diagnostic. All val results
are exploratory: this experiment was designed after seeing val Cover loss and
category prevalence. A repair gate pass does not establish a zoom benefit.
Image-level GT cannot validate localization. There is no combined Z1+Z2 policy.

These commands use the old server layout. Locally use `PYTHONPATH=peicyuan`.
No server inference, downloads, network access or GPU work was performed during
implementation. Do not run on test. Never edit M3 inputs or TriDF. Each output
directory must be absent; the tools fail clearly if it exists. Only inference
supports explicit `--resume`, with identical provenance; saved failed attempts
remain failures. A changed protocol requires fresh outputs, never overwritten logs.

```bash
set -euo pipefail
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export REPO="$HOME/cvpdl/final/repo"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export T3="$HOME/cvpdl/final/runs/m3/T" V3="$HOME/cvpdl/final/runs/m3/V"
export Z="$HOME/cvpdl/final/runs/z"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export M3RULE="$T3/analysis/frozen_rule.json"
cd "$REPO"
test -d rd_hallucination
test -f "$T3/selection_audit/selection.json"
test -f "$M3RULE"
# The launcher must choose CUDA_VISIBLE_DEVICES before invoking GPU functions.
# Example in the launcher: export CUDA_VISIBLE_DEVICES=0
: "${CUDA_VISIBLE_DEVICES:?Launcher must choose CUDA_VISIBLE_DEVICES}"
test ! -e "$Z"
mkdir -p "$Z/logs"

logged() {
  local name="$1"; shift
  test ! -e "$Z/logs/$name.log"
  test ! -e "$Z/logs/$name.rc"
  local rc=0
  "$@" > "$Z/logs/$name.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" > "$Z/logs/$name.rc"
  return "$rc"
}
```

Use the cached Qwen3-VL-8B-Instruct revision already used by M3. The loader is
`verify.load_verifier` (bf16, greedy, seed 42, 512 tokens); localization temporarily
uses its own frozen system instruction and 128 tokens. No downloads are allowed.
The launcher records the resolved snapshot/config SHA and checks the loaded
commit, and val must match the train revision. Shadow cache directories fail.

## Five-image train smoke, including non-square sources

Choose images before inspecting outputs. This copies detector and mapper records
without modifying them. The subset analysis validates the full M3 train hashes,
then verifies exactly five unchanged samples and their complete claim subset.
Smoke freezes are explicitly barred from authorizing val.

```bash
logged smoke_prepare env CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from rd_hallucination.common import write_json
from rd_hallucination.m3_ablate import decode_rgb
from rd_hallucination.m3_common import new_output, read_json, sample_index
from rd_hallucination.m3_project import record_files
from rd_hallucination.z_analyze import eligible_pairs, load_m3
t = Path(os.environ['T3']); out = new_output(Path(os.environ['Z'])/'smoke')
samples = read_json(t/'claims/samples.json')
ordered = sorted(samples, key=lambda s:(s['runner_sample_id'], s['sample_path']))
non_square = [s for s in ordered if len(set(decode_rgb(Path(os.environ['MEDIA'])/s['sample_path']).size)) > 1]
assert len(non_square) >= 2, 'Need at least two non-square smoke images'
chosen = non_square[:2]
eligible = {tuple(r['sample_key']) for r in eligible_pairs(samples, read_json(t/'claims/manifest.json'),
    load_m3(os.environ['M3RULE']), t/'B/main/models/Qwen3-VL-8B-Instruct')}
eligible_samples = [s for s in ordered if next(iter(sample_index([s]))) in eligible]
assert eligible_samples, 'No eligible Z2 pairs in full train; stop primary experiment'
if not any(s in eligible_samples for s in chosen):
    chosen.append(eligible_samples[0])
chosen += [s for s in ordered if s not in chosen][:5-len(chosen)]
keys = set(sample_index(chosen))
items = [r for r in read_json(t/'claims/manifest.json') if tuple(r['sample_key']) in keys]
assert items, 'Smoke must contain claims'
write_json(out/'samples.json', chosen)
write_json(out/'manifest.json', items)
for name, source in [('detection', t/'B/main/models/Qwen3-VL-8B-Instruct'), ('mapping', t/'mapB/main')]:
    for k, (file, record) in record_files(source).items():
        if k in keys:
            target = out/name/file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file.read_bytes())
PY
```

The following functions run all primary stages in the required Z2, Z1 order.
`run_train` arguments are an output parent, claims directory, detector root,
mapper root, handled list and optional smoke source directory. The parent is
created only for logs/children; each stage's output must be new.

```bash
run_train() {
  local dest="$1" claims="$2" det="$3" map="$4" handled="$5" smoke="${6:-}"
  local label="${dest##*/}" extra=() only="${7:-both}" methods=(z2 z1)
  if [ -n "$smoke" ]; then extra=(--smoke-source "$smoke"); fi
  if [ "$only" != both ]; then methods=("$only"); fi
  if [ "$only" != z1 ]; then
  logged "${label}_z2views" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_views z2 \
    --manifest "$claims/manifest.json" --samples "$claims/samples.json" --media-root "$MEDIA" \
    --m3-rule "$M3RULE" --detection "$det" --split train --output "$dest/z2_views"
  logged "${label}_z2probe" python -B -m rd_hallucination.z_probe \
    --manifest "$dest/z2_views/inventory.json" --split train --cache-dir "$CACHE" --output "$dest/z2_probe"
  fi
  if [ "$only" != z2 ]; then
  logged "${label}_localize" python -B -m rd_hallucination.z_localize \
    --manifest "$claims/manifest.json" --media-root "$MEDIA" --cache-dir "$CACHE" \
    --split train --output "$dest/localization"
  logged "${label}_overlays" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_views overlay \
    --manifest "$claims/manifest.json" --media-root "$MEDIA" --localization "$dest/localization" --output "$dest/overlays"
  logged "${label}_z1views" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_views z1 \
    --manifest "$claims/manifest.json" --samples "$claims/samples.json" --media-root "$MEDIA" \
    --localization "$dest/localization" --split train --output "$dest/z1_views"
  logged "${label}_z1probe" python -B -m rd_hallucination.z_probe \
    --manifest "$dest/z1_views/inventory.json" --split train --cache-dir "$CACHE" --output "$dest/z1_probe"
  fi
  for method in "${methods[@]}"; do
    local more=()
    if [ "$method" = z1 ]; then more=(--orig "$T3/verify_orig"); fi
    logged "${label}_${method}analysis" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_analyze "$method" train \
      --manifest "$claims/manifest.json" --samples "$claims/samples.json" --groups "$T3/splits/train.csv" \
      --inventory "$dest/${method}_views/inventory.json" --probe "$dest/${method}_probe" \
      --m3-rule "$M3RULE" --selection "$T3/selection_audit/selection.json" --detection "$det" \
      --mapping "$map" --handled-list "$handled" --gt-root "$GT" --bootstrap 2000 \
      "${more[@]}" "${extra[@]}" --output "$dest/${method}_analysis"
  done
}
run_train "$Z/smoke" "$Z/smoke" "$Z/smoke/detection" "$Z/smoke/mapping" "$T3/handled.json" "$T3/claims"
```

Inspect `smoke/localization/records/*.json` raw text and `smoke/overlays/*.png`
before full train. Red = parsed relative box, yellow = expanded crop. Confirm
0–1000 relative mapping on both non-square images; do not reinterpret as pixels,
clamp, adjust prompts, or train if smoke contradicts the frozen convention.
If a failure rule stops a method, read its report; Z1 failure never blocks Z2.

Project runtime from observed per-view and localization latency. The full native
Z2 view count is five times the number of eligible pairs; Z1 is at most five
probes plus one localization per claim. Include observed load overhead and report
the estimate before full train. For an estimate above three hours the spec calls
for separate launcher jobs on two GPUs (Z2 primary launched first, then Z1).
The module commands inside `run_train` can be launched separately on the two
devices; neither module assigns CUDA_VISIBLE_DEVICES.

```bash
logged smoke_projection env CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from statistics import mean
from rd_hallucination.common import write_json
from rd_hallucination.m3_common import read_json
from rd_hallucination.z_analyze import eligible_pairs, load_m3
z = Path(os.environ['Z']); t = Path(os.environ['T3'])
samples = read_json(t/'claims/samples.json'); items = read_json(t/'claims/manifest.json')
pairs = eligible_pairs(samples, items, load_m3(os.environ['M3RULE']), t/'B/main/models/Qwen3-VL-8B-Instruct')
counts = dict(z2_probe=5*len(pairs), z1_probe=5*len(items), localization=len(items))
projection = {}
for stage, count in counts.items():
    rows = [read_json(p) for p in (z/'smoke'/stage/'records').glob('*.json')]
    ms = mean(r['telemetry']['latency_ms'] for r in rows) if rows else None
    projection[stage] = dict(smoke_N=len(rows), full_N=count, mean_ms=ms,
        projected_seconds=count*ms/1000 if ms is not None else None)
assert all(p['projected_seconds'] is not None for p in projection.values()), 'No smoke timings; stop and inspect'
seconds = sum(p['projected_seconds'] for p in projection.values())
write_json(z/'smoke/runtime_projection.json', dict(stages=projection, projected_hours=seconds/3600,
    two_gpu_launch_required=seconds > 3*3600, note='inference estimate; add measured model load and CPU/scoring overhead'))
PY
```

## Full train, analysis, immutable freeze

```bash
if env CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from rd_hallucination.m3_common import read_json
raise SystemExit(0 if read_json(Path(os.environ['Z'])/'smoke/runtime_projection.json')['two_gpu_launch_required'] else 1)
PY
then
  : "${Z2_GPU:?Launcher must choose the Z2 device}" "${Z1_GPU:?Launcher must choose the Z1 device}"
  test "$Z2_GPU" != "$Z1_GPU"
  CUDA_VISIBLE_DEVICES="$Z2_GPU" run_train "$Z/T" "$T3/claims" "$T3/B/main/models/Qwen3-VL-8B-Instruct" "$T3/mapB/main" "$T3/handled.json" '' z2 &
  z2_pid=$!
  CUDA_VISIBLE_DEVICES="$Z1_GPU" run_train "$Z/T" "$T3/claims" "$T3/B/main/models/Qwen3-VL-8B-Instruct" "$T3/mapB/main" "$T3/handled.json" '' z1 &
  z1_pid=$!
  z2_rc=0; wait "$z2_pid" || z2_rc=$?
  z1_rc=0; wait "$z1_pid" || z1_rc=$?
  printf '%s\n' "$z2_rc" > "$Z/logs/T_z2_launcher.rc"
  printf '%s\n' "$z1_rc" > "$Z/logs/T_z1_launcher.rc"
  test "$z2_rc" = 0 && test "$z1_rc" = 0
else
  run_train "$Z/T" "$T3/claims" "$T3/B/main/models/Qwen3-VL-8B-Instruct" "$T3/mapB/main" "$T3/handled.json"
fi
```

Each analysis writes `report.json` and signed `frozen_rule.json`. SHA256 covers
the canonical rule payload and binds M3 rule, populations, group audit, view
inventory, probe config, revision and q_orig config. Preserve these bytes.
Training operational failure exits nonzero after writing the failed freeze/report;
do not proceed with that method. Z2 checks invalid eligible pairs AND images with
any invalid pair, using all five required views. All Z2 controls use the same
valid-pair population. Empty eligibility is not an evaluable Z2 experiment.
Z1 failure counts invalid claims; nonlocal claims retain sentinel 2 without being
operational failures. Raw scores are null for invalid/nonlocal; JSON is finite.

Z2 independently selects full-image thresholds, but its comparison is non-gating.
The report includes always-add, 100 category-matched random seeds, addition
precision on the fixed annotated R5 population and per-category Cover contribution.
Z1 reports effective and complete-case AUROC, paired q_orig difference, Z1max,
within-category AUROC, category-matched retention and invalid/nonlocal sensitivities.
The AUROC difference CI is reported and is not a gate requirement.

Only after primary train work, optionally run descriptive upscaled subsets:

```bash
for method in z2 z1; do
  logged "T_${method}_upviews" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_views "$method" \
    --manifest "$T3/claims/manifest.json" --samples "$T3/claims/samples.json" --media-root "$MEDIA" \
    --m3-rule "$M3RULE" --detection "$T3/B/main/models/Qwen3-VL-8B-Instruct" \
    --localization "$Z/T/localization" --split train --upscaled --output "$Z/T/${method}_upviews"
  logged "T_${method}_upprobe" python -B -m rd_hallucination.z_probe \
    --manifest "$Z/T/${method}_upviews/inventory.json" --split train --cache-dir "$CACHE" --output "$Z/T/${method}_upprobe"
done
```

These subsets are the first 50 eligible images sorted by sample ID for Z2 and
first 100 claim IDs for Z1. They are never accepted as primary analysis input.
If time runs out, omit this block and record “not run” in the execution report
(primary reports default to not run). Preserve subset telemetry separately.

## Exploratory val, only after the corresponding full train freeze

The following runs only qualifying methods. A failed Z1 gate permits standalone
AUROC diagnostics, but no deletion policy application; invoke its val stages
manually with the failed freeze for that purpose. A failed Z2 gate bars val.
Each val method is run once, with no grid or threshold re-selection.

```bash
for method in z2 z1; do
  rule="$Z/T/${method}_analysis/frozen_rule.json"
  if ! env CUDA_VISIBLE_DEVICES='' python -B - "$rule" <<'PY'
import sys
from rd_hallucination.z_analyze import load_frozen
raise SystemExit(0 if load_frozen(sys.argv[1])['gate']['passed'] else 1)
PY
  then
    printf '%s gate failed: no val policy evaluation\n' "$method"
    continue
  fi
  if [ "$method" = z1 ]; then
    logged V_localize python -B -m rd_hallucination.z_localize \
      --manifest "$V3/claims/manifest.json" --media-root "$MEDIA" --cache-dir "$CACHE" \
      --split val --rule "$rule" --output "$Z/V/localization"
  fi
  logged "V_${method}views" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_views "$method" \
    --manifest "$V3/claims/manifest.json" --samples "$V3/claims/samples.json" --media-root "$MEDIA" \
    --m3-rule "$M3RULE" --detection "$V3/projected/B/main/models/Qwen3-VL-8B-Instruct" \
    --localization "$Z/V/localization" --split val --rule "$rule" --output "$Z/V/${method}_views"
  logged "V_${method}probe" python -B -m rd_hallucination.z_probe \
    --manifest "$Z/V/${method}_views/inventory.json" --split val --rule "$rule" --cache-dir "$CACHE" --output "$Z/V/${method}_probe"
  logged "V_${method}analysis" env CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.z_analyze "$method" val \
    --manifest "$V3/claims/manifest.json" --samples "$V3/claims/samples.json" --groups "$V3/images.csv" \
    --inventory "$Z/V/${method}_views/inventory.json" --probe "$Z/V/${method}_probe" \
    --m3-rule "$M3RULE" --detection "$V3/projected/B/main/models/Qwen3-VL-8B-Instruct" \
    --rule "$rule" --mapping "$V3/projected/mapB/main" --handled-list "$V3/projected/handled.json" \
    --gt-root "$GT" --bootstrap 2000 --output "$Z/V/${method}_analysis"
done
```

Outputs: `applied/mapB/main` contains modified checklists, preserving unchanged
records byte-for-byte. `official/official.csv`, converter/scorer logs and rc files
are separate from fixed-population R5 metrics in `report.json`. Detector records
are reused; Acc is unchanged. Reports include E2 real-image claim rate, paired
group CIs vs original baseline and (Z2) filter alone. Val success requires a
negative upper CHAIR CI and point delta Cover >= -0.02; operational failure makes
val inconclusive. All such results remain exploratory. The independently frozen
full-image comparison on val is descriptive, never evidence from the repair gate.

Local acceptance (PowerShell equivalents set the same three environment variables):

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/zimpl
```
