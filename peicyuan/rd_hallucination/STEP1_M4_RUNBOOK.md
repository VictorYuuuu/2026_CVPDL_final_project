# Frozen M4 r2: server execution

These bash commands use the **server's old package layout**
`~/cvpdl/final/repo/rd_hallucination` and run from the repository root.
Locally the package is under `peicyuan/` and needs `PYTHONPATH=peicyuan`.
No downloads or GPU work were performed during implementation. The download
block below is an explicit server preparation step; all inference is offline.
Use fresh output directories. Never edit TriDF, M3 inputs, handled responses,
the frozen JSON, or historical results. Do not rerun blocks into existing outputs.

M4 tests external corroboration as a candidate **GT-support** signal. Annotation
support does not establish factual existence. InternVL shares Qwen3 language
priors; MiMo is a different family. The common Qwen3-8B mapper is another source
of correlated errors; no blinded mapping audit is in scope. Val has already been
used in M2/M3 and remains exploratory. Never tune or promote a rule on val.

## Environment and immutable inputs

```bash
set -euo pipefail
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export REPO="$HOME/cvpdl/final/repo"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1
export T3="$HOME/cvpdl/final/runs/m3/T"
export V3="$HOME/cvpdl/final/runs/m3/V"
export M4="$HOME/cvpdl/final/runs/m4"
export T4="$M4/T" V4="$M4/V"
export X1='OpenGVLab/InternVL3_5-8B'
export X2='XiaomiMiMo/MiMo-VL-7B-SFT'
export QMD='models/Qwen3-VL-8B-Instruct'
export RULE="$T4/analysis/frozen_rule.json"
cd "$REPO"
test -d rd_hallucination
test -f "$T3/claims/manifest.json"
test -f "$T3/analysis/frozen_rule.json"
test -f "$T3/selection_audit/selection.json"
test -f "$T3/handled.json"
test -f "$V3/claims/samples.json"
test -f "$V3/projected/handled.json"
```

Train inputs are the existing M3 200 images, 103 fake / 97 real, 303 total
claims, four handled invalid mappings. Primary R5 claims are exactly 243
(106 supported / 137 unsupported), with 54 represented groups in the full
177-group resampling universe. Val reuses the 201 projected image identities
and 84 groups. The CLI asserts these counts; it never intersects populations.
M3's existing train/val/test group-disjointness audit is bound into the freeze.
Do not create a fresh image selection for full train or val.

## Download inventory (once, server preparation only)

Skip this block if the JSON `download.log` already exists; inspect it and run
the offline preflight below. The external SHAs are the recorded 2026-12-14
13:12 revisions supplied with the execution packet, not newly queried `main`.
The mapper retains its existing cached immutable revision, also inventoried.
This block downloads the two external snapshots and sets their cached
`refs/main` to those SHAs, because the unmodified official loaders use `main`.
Do this before concurrent jobs use these model IDs in this cache. No model
weights, prompts, registry entries, or official source files are modified.

```bash
test ! -e "$M4/download.log"
mkdir -p "$M4"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os, re
from pathlib import Path
from huggingface_hub import snapshot_download
from rd_hallucination.common import write_json
from rd_hallucination.m3_common import sha256

cache = Path(os.environ['CACHE'])
pins = {
    'OpenGVLab/InternVL3_5-8B': '9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79',
    'XiaomiMiMo/MiMo-VL-7B-SFT': '83c70f8af034b51c351d3ed16cabbca43b40f71c',
}
entries = {}
for model_id, revision in pins.items():
    snapshot = Path(snapshot_download(model_id, revision=revision, cache_dir=str(cache)))
    assert snapshot.name == revision and snapshot.parent.name == 'snapshots'
    entries[model_id] = dict(revision=revision, weights_revision=revision,
        config_code_revision=revision, tokenizer_processor_revision=revision,
        provenance='recorded model_info SHA, 2026-12-14 13:12, supplied execution packet',
        files_sha256={p.relative_to(snapshot).as_posix(): sha256(p)
                      for p in sorted(snapshot.rglob('*')) if p.is_file()})
# Preserve the mapper revision already used in this environment, never fetch latest.
mapper = 'Qwen/Qwen3-8B'
mapper_cache = cache/('models--'+mapper.replace('/', '--'))
revision = (mapper_cache/'refs/main').read_text().strip()
assert re.fullmatch('[0-9a-f]{40}', revision)
snapshot = Path(snapshot_download(mapper, revision=revision, cache_dir=str(cache), local_files_only=True))
entries[mapper] = dict(revision=revision, weights_revision=revision,
    config_code_revision=revision, tokenizer_processor_revision=revision,
    provenance='existing cached mapper refs/main; recorded before any M4 inference',
    files_sha256={p.relative_to(snapshot).as_posix(): sha256(p)
                  for p in sorted(snapshot.rglob('*')) if p.is_file()})
for model_id, revision in pins.items():
    ref = cache/('models--'+model_id.replace('/', '--'))/'refs/main'
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(revision)  # no trailing newline: huggingface_hub reads refs verbatim
write_json(Path(os.environ['M4'])/'download.log', dict(schema='M4-revisions-v1', models=entries))
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

If any revision, dependency, cache shadow directory, or remote code dependency
fails the preflight, stop that part. Do not use alternate revisions, change
transformers, install unrecorded dependencies, or bypass the checks to finish a
run. A cross-repository remote code reference requires a separately frozen
revision and is refused by this implementation.

## Offline revision preflight and five-image smoke per model

Preflight resolves the original model ID through the official loader's
`maybe_localize` and Transformers default resolution in this exact cache. Every
weight/config/code/tokenizer/processor file must match both the SHA snapshot
path and its recorded bytes; shadow local directories fail. The launcher also
checks the loaded model's config commit before the first inference call and
checks available tokenizer/processor commit metadata. Wrong cached revisions
have a CPU synthetic regression test.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for model in "$X1" "$X2" 'Qwen/Qwen3-8B'; do
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m4_revision \
    --download-log "$M4/download.log" --cache-dir "$CACHE" --model-id "$model" \
    --output "$M4/preflight_${model##*/}.json"
done

# Exactly five TRAIN images, chosen before examining external outputs.
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os, random
from pathlib import Path
from rd_hallucination.common import read_csv, write_csv, write_json
from rd_hallucination.m3_common import new_output, read_json
root = new_output(Path(os.environ['M4'])/'smoke')
fields, rows = read_csv(Path(os.environ['T3'])/'claim_selection/samples.csv')
chosen = random.Random(42).sample(sorted(rows, key=lambda r:r['sample_path']), 5)
write_csv(root/'images.csv', chosen, fields)
paths = {r['sample_path'] for r in chosen}
samples = [s for s in read_json(Path(os.environ['T3'])/'claims/samples.json') if s['sample_path'] in paths]
assert len(samples) == 5
write_json(root/'samples.json', samples)
PY
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.manifest \
  --val "$M4/smoke/images.csv" --benchmark-root "$MEDIA" --output "$M4/smoke/manifest"

# X is the external key; name preserves the official registry/output basename.
for X in X1 X2; do
  model="${!X}"; name="${model##*/}"
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run detection \
    --split train --model-id "$model" --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --manifest "$M4/smoke/manifest" --output "$M4/smoke/$X/detection" \
    > "$M4/smoke/${X}_detection.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run mapper \
    --split train --model-id "$model" --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --input-root "$M4/smoke/$X/detection/B/main/models/$name" \
    --output "$M4/smoke/$X/mapper" > "$M4/smoke/${X}_mapper.log" 2>&1
done
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from statistics import mean
from rd_hallucination.common import write_json
from rd_hallucination.m3_common import read_json
from rd_hallucination.m4_agree import external_evidence, failure_report
root = Path(os.environ['M4'])/'smoke'
roots = {x:dict(detection=root/x/'detection/B/main/models'/os.environ[x].split('/')[-1],
                mapping=root/x/'mapper/mapB/main') for x in ('X1','X2')}
samples = read_json(root/'samples.json')
evidence, _ = external_evidence(samples, roots)
report = dict(failures=failure_report(samples, evidence), models={})
for x in roots:
    phases = {}
    for phase in ('detection', 'mapper'):
        log = read_json(root/x/phase/'telemetry.json')
        assert len(log['records']) == 5, 'smoke must account for five images'
        calls = log['attempts']
        phases[phase] = dict(resolved=log['resolved'], versions=log['versions'], dtype=log['dtype'],
            load_seconds=log['load_seconds'],
            mean_attempt_latency_ms=mean(c['latency_ms'] for c in calls),
            max_attempt_latency_ms=max(c['latency_ms'] for c in calls),
            peak_vram_bytes=max([log['load_peak_vram_bytes']]+[c['peak_vram_bytes'] for c in calls]),
            near_limit_proxy_N=sum(c['truncation_proxy'] is True for c in calls),
            unmeasured_proxy_N=sum(c['truncation_proxy'] is None for c in calls),
            attempts_N=len(calls), records=log['records'])
    report['models'][x] = phases
write_json(root/'operational_report.json', report)
print(report)
if report['failures']['operational_failure']:
    raise SystemExit('STOP: smoke evidence failure >10%; inspect outputs without repairing them')
PY
```

Review each model's five-image latency, peak allocated VRAM (including load),
near-budget response count, detection and mapping failures, and final seeds /
retries. The truncation flag is re-encoded length >= budget minus 5, **not** a
generation finish reason. GPU 0 is the only visible device. Dtype and installed
package versions (including timm/einops) are recorded in each telemetry JSON.
The official generation budget remains 256 for detection / 1024 for mapping,
greedy, base seed 42, official maximum two retries (final seeds 42/43/44).
Inspect truncation/latency/VRAM before spending a full run; do not adjust frozen
prompts, budgets, policies or decoding based on smoke outputs. A failed model
compatibility check stops that model and is reported. Smoke is operational;
GT-based standalone descriptives wait until the train rule has been frozen.

## Train inference, analysis, then freeze

```bash
test ! -e "$T4"
mkdir -p "$T4"
for X in X1 X2; do
  model="${!X}"; name="${model##*/}"
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run detection \
    --split train --model-id "$model" --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --manifest "$T3/claim_collects" --output "$T4/$X/detection" > "$T4/${X}_detection.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run mapper \
    --split train --model-id "$model" --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --input-root "$T4/$X/detection/B/main/models/$name" \
    --output "$T4/$X/mapper" > "$T4/${X}_mapper.log" 2>&1
done
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m4_agree train \
  --manifest "$T3/claims/manifest.json" --samples "$T3/claims/samples.json" \
  --groups "$T3/splits/train.csv" --selection "$T3/selection_audit/selection.json" \
  --m3-rule "$T3/analysis/frozen_rule.json" --inventory "$T3/ablations/m3_inventory.json" \
  --orig "$T3/verify_orig" --blur "$T3/verify_blur" \
  --x1-detection "$T4/X1/detection/B/main/models/InternVL3_5-8B" \
  --x1-mapping "$T4/X1/mapper/mapB/main" \
  --x2-detection "$T4/X2/detection/B/main/models/MiMo-VL-7B-SFT" \
  --x2-mapping "$T4/X2/mapper/mapB/main" --bootstrap 2000 --output "$T4/analysis"
CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from rd_hallucination.m4_agree import load_frozen
from rd_hallucination.m3_common import read_json
r = load_frozen(os.environ['RULE'])
print(r['selected'], r['gate'])
report = read_json(os.path.join(os.environ['T4'], 'analysis/report.json'))
print(report['failures'])
print(report['AUROCs'])
PY
```

Do not run any val inference until `frozen_rule.json` exists. The launcher
requires it and binds val to the same download inventory/revisions. The train
analysis writes the rule exclusively **before** writing descriptives. Missing,
inference-error, and invalid-mapping external evidence retain all baseline
claims on that image. Raw A is unavailable there; A_eff=2. Fixed disagree/agree
sensitivities and single-model ablations never enter selection.

Gate: A_eff AUROC >=.65, paired AUROC gain over the same q_orig claims >0,
feasible deletion with delta Cover >=-.02 and lower CHAIR than baseline, best
feasible q_orig grid policy, and 100-seed matched-random mean. Tie order is lower
CHAIR, fewer deletions, larger m. The primary policy grid is keep_all / m=1 /
m=2. All bootstrap CIs use the full 177-group universe. The raw-A diagnostic
recomputes q_orig on precisely the complete-evidence subset.

If train image failures exceed 10% for either model, the frozen gate is failed,
the permutation test is stopped, and the failure report is retained. The train
CLI then exits nonzero. Do not
apply a policy on val. A failed gate means **insufficient evidence under this
protocol**. After freeze, val standalone diagnostics remain permitted and
cannot revise or promote the train rule. Failure categories and both image-
and claim-weighted rates are reported per model, overall and per task.

The permutation control preflights every task x label stratum for an exact
different-group perfect matching. If any is infeasible, all offending strata
are listed and the whole test is withheld, with no relaxed groups/dropped
claims. Otherwise 200 seed-42 randomized perfect matchings move paired
checklists and validity masks together; the selected policy is never reselected.
The algorithm does not claim uniform sampling over feasible permutations.
Only real A_eff AUROC strictly above the permuted 95th percentile supports an
image-specificity claim; this control does not decide the val gate.

## Always: external standalone official metrics after freeze

Use this helper after train freeze, on T and subsequently V. It preserves all
raw external responses. Official converter outputs are kept separate from the
valid-evidence-only metrics in `m4_agree` (which report exclusions explicitly).
Invalid raw mapper responses are never repaired or acknowledged as valid.

```bash
external_official() {
  local splitroot="$1" X="$2" model name
  model="${!X}"
  name="${model##*/}"
  test -f "$RULE"
  test ! -e "$splitroot/$X/official"
  mkdir -p "$splitroot/$X/official"
  CUDA_VISIBLE_DEVICES='' python -B -m inference.convert_mapping_result_to_eval_csv \
    --input-root "$splitroot/$X/mapper/mapB/main" \
    --output-root "$splitroot/$X/official/converted/main" --model "$name" \
    --benchmark typeb_oeq --modality image --prefer-source-id \
    > "$splitroot/$X/official/convert.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.cal_score \
    --eval-root "$splitroot/$X/official/converted/main" --gt-root "$GT" \
    --benchmark-task typeb_oeq --output "$splitroot/$X/official/scores.csv" \
    > "$splitroot/$X/official/score.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.eval_accuracy \
    "$splitroot/$X/detection/B/main/models/$name" --strict \
    --output "$splitroot/$X/official/accuracy.csv" > "$splitroot/$X/official/accuracy.log" 2>&1
}
for X in X1 X2; do external_official "$T4" "$X"; done
```

Report these official Cover/CHAIR/Hal/F0.5 and Acc side by side with each
split's valid-evidence metrics, failure counts, claim/zero-claim rates, verdict
counts, all-category precision/frequency (including Lighting, Shadow,
Reflection, Noise), Qwen/X1/X2 Jaccard (empty/empty=1), precision at each raw-A
level, and retention by task/category. Do not treat the official converter's
false-filled invalid responses as evidence of disagreement in M4.

## Val external inference and diagnostics (only after freeze)

```bash
test -f "$RULE"
test ! -e "$V4"
mkdir -p "$V4"
# Rebuild only the external loader manifest from the existing M3 val image CSV.
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.manifest \
  --val "$V3/images.csv" --benchmark-root "$MEDIA" --output "$V4/manifest"
for X in X1 X2; do
  model="${!X}"; name="${model##*/}"
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run detection \
    --split val --rule "$RULE" --model-id "$model" \
    --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --manifest "$V4/manifest" --output "$V4/$X/detection" > "$V4/${X}_detection.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 python -B -m rd_hallucination.m4_run mapper \
    --split val --rule "$RULE" --model-id "$model" \
    --download-log "$M4/download.log" --cache-dir "$CACHE" \
    --input-root "$V4/$X/detection/B/main/models/$name" \
    --output "$V4/$X/mapper" > "$V4/${X}_mapper.log" 2>&1
done
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m4_agree val \
  --rule "$RULE" --manifest "$V3/claims/manifest.json" --samples "$V3/claims/samples.json" \
  --groups "$V3/images.csv" --bootstrap 2000 --output "$V4/analysis" \
  --x1-detection "$V4/X1/detection/B/main/models/InternVL3_5-8B" --x1-mapping "$V4/X1/mapper/mapB/main" \
  --x2-detection "$V4/X2/detection/B/main/models/MiMo-VL-7B-SFT" --x2-mapping "$V4/X2/mapper/mapB/main"
for X in X1 X2; do external_official "$V4" "$X"; done
```

If either model has >10% failed val images, report **inconclusive (operational
failure)** regardless of numerical metrics. The application and val reports
record this override. No success claim can come from the metric-only comparison
CLI alone; inspect the operational report too. At exactly 10% the rule does not
fire. Val diagnostics after a failed gate remain descriptive only.

## Gate-passing val application and full main-batch evaluation

This uses the baseline M3 projected Qwen detection bytes and SHA-bound handled
list. Only acceptable baseline mapper responses can change. Handled invalid
responses are copied byte for byte. Qwen detection/Acc never changes. There is
no val q_orig comparator or verifier/blur requirement.

```bash
eval_qwen() {
  local map="$1" out="$2"
  test ! -e "$out"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.validate \
    --input "main=$map" --handled-list "$V3/projected/handled.json" --output "$out/validation.json"
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.check_sets \
    --val "$V3/images.csv" --crosswalk "$V3/projected/crosswalk.csv" \
    --loaded "main=$V3/projected/B/main/tasks" --predictions "main=$V3/projected/B/main/$QMD" \
    --mapping "main=$map" --type B --view official --output "$out/A1.json"
  CUDA_VISIBLE_DEVICES='' python -B -m inference.convert_mapping_result_to_eval_csv \
    --input-root "$map" --output-root "$out/converted/main" --model Qwen3-VL-8B-Instruct \
    --benchmark typeb_oeq --modality image --prefer-source-id > "$out/convert.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.cal_score \
    --eval-root "$out/converted/main" --gt-root "$GT" --benchmark-task typeb_oeq \
    --output "$out/official.csv" > "$out/official.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m inference.eval_accuracy \
    "$V3/projected/B/main/$QMD" --strict --output "$out/accuracy.csv" > "$out/accuracy.log" 2>&1
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.metrics \
    --crosswalk "$V3/projected/crosswalk.csv" --predictions "main=$V3/projected/B/main/$QMD" \
    --mapping "main=$map" --handled-list "$V3/projected/handled.json" --gt-root "$GT" \
    --type B --output "$out/extra" > "$out/extra.log" 2>&1
}
apply_m4() {
  local out="$1"; shift
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_apply \
    --policy external_agree --rule "$RULE" --manifest "$V3/claims/manifest.json" \
    --samples "$V3/claims/samples.json" --mapping "$V3/projected/mapB/main" \
    --handled-list "$V3/projected/handled.json" --output "$out" \
    --x1-detection "$V4/X1/detection/B/main/models/InternVL3_5-8B" --x1-mapping "$V4/X1/mapper/mapB/main" \
    --x2-detection "$V4/X2/detection/B/main/models/MiMo-VL-7B-SFT" --x2-mapping "$V4/X2/mapper/mapB/main" "$@"
}
if python -B -c 'import json,os,sys; sys.exit(0 if json.load(open(os.environ["RULE"]))["gate"]["passed"] else 1)'; then
  eval_qwen "$V3/projected/mapB/main" "$V4/eval_keep_all"
  apply_m4 "$V4/applied"
  eval_qwen "$V4/applied/mapB/main" "$V4/eval_m4"
  for comparison in category category_matched; do
    apply_m4 "$V4/$comparison" --external-comparator "$comparison"
    eval_qwen "$V4/$comparison/mapB/main" "$V4/eval_$comparison"
    CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_compare \
      --baseline "$V4/eval_keep_all/extra/per_sample.json" \
      --policy "$V4/eval_$comparison/extra/per_sample.json" --groups "$V3/images.csv" \
      --bootstrap 10000 --assert-population --output "$V4/paired_$comparison.json"
  done
  RANDOM_ARGS=()
  for seed in $(seq 0 99); do
    apply_m4 "$V4/random_$seed" --seed "$seed"
    eval_qwen "$V4/random_$seed/mapB/main" "$V4/eval_random_$seed"
    RANDOM_ARGS+=(--random-policy "$seed=$V4/eval_random_$seed/extra/per_sample.json")
  done
  CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_compare \
    --baseline "$V4/eval_keep_all/extra/per_sample.json" --policy "$V4/eval_m4/extra/per_sample.json" \
    --groups "$V3/images.csv" --bootstrap 10000 --assert-population \
    "${RANDOM_ARGS[@]}" --output "$V4/paired_m4.json"
  CUDA_VISIBLE_DEVICES='' python -B - <<'PY'
import os
from pathlib import Path
from rd_hallucination.common import write_json
from rd_hallucination.m3_common import read_json
root = Path(os.environ['V4'])
paired = read_json(root/'paired_m4.json')
operational = read_json(root/'analysis/report.json')['failures']['operational_failure']
assert paired['samples_N'] == 201 and paired['groups_N'] == 84
assert paired['overall']['Acc']['group']['estimate'] == 0
success = paired['val_success'] and not operational
write_json(root/'final_verdict.json', dict(success=success,
    verdict='inconclusive (operational failure)' if operational else 'success' if success else 'no success claim',
    metric_criterion_passed=paired['val_success'], operational_failure=operational))
PY
fi
```

Category reference is the frozen train precision with rho=.40; matched retention
uses the same precisions to keep the highest-ranked categories at exactly the
M4 count in each eligible image, with unknown precision first and alphabetical
ties. This is a descriptive count match, without GT access or threshold tuning.
The 100 random seeds preserve the target count in every image; their range is
a randomization range, not a bootstrap CI. Primary paired inference uses all
84 groups; row CIs are secondary. Success requires upper CHAIR-delta group CI
<0 and point delta Cover >=-.02 **and** no operational failure. Official scores
are separate from fixed-population R5/E1 metrics. Report all, including failures.

## CPU regression command

Server (old layout, choose a new basetemp if already used):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -B -m pytest \
  rd_hallucination/tests -q -p no:cacheprovider --basetemp=rd_hallucination/.test_tmp/m4_server_001
```

Requested local command from repository root:

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/m4impl2
```
