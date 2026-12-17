# Step 1 M2: val-image multi-sample self-consistency

Layout note: commands and recorded paths below use the original/server layout `<repo>/rd_hallucination` with `PYTHONPATH=<repo>`. For the relocated local package use `PYTHONPATH=<repo>/peicyuan`, prefix package file paths with `peicyuan/`, and keep cwd at the repo root for `baseline_data/...` defaults. See [README.md](README.md) for local setup.

This is the agreed server workflow for the existing image-only validation manifest.
Train feasibility was skipped; k=2 is fixed and untuned. Do not select k on validation results.
Main run: N=3, k=2. Smoke: five image rows, N=2, k=2.
Every detection plan uses `--temperature 0.7 --top-p 0.9 --top-k 20`.
The greedy baseline is separate from the N sampled runs.

The server snapshot generation_config is top_k=20, top_p=0.8, temperature=0.7,
repetition_penalty=1.0 (verified by Claude on 2026-12-14 02:08).
Explicit top_k=20 preserves that top-k behaviour; the agreed sampling override sets top_p=0.9.
Records must show `do_sample: true`, `temperature: 0.7`, `top_p: 0.9`, `top_k: 20`,
`top_k_explicit: true`, integer base `seed` and integer `sample_index`.

Verdicts use the majority of valid votes, with ties (including all-invalid 0-0) going to
Likely Manipulated. All-invalid records keep n_valid_verdicts=0 and set all_invalid=true in
m2_provenance and the diagnostic CSV; they have no eligible artifact voters and all 27 flags False.
Artifacts vote only from each sample's own Manipulated verdict plus a valid/valid-equivalent mapper;
keep votes >= k. An Authentic aggregate also has all flags False.
The aggregator rejects invalid/missing sampling tags, inconsistent base seed/index within a directory,
duplicate seeds or indices across directories, and duplicate resolved directory paths.
Retry final_seed may differ and is not used for this guard.

## 0. Server environment (every shell)

These commands describe server execution; the local fix and tests use CPU mocks only.
Copy the uncommitted code to the server before running this workflow.

```bash
cd ~/cvpdl/final
set -euo pipefail
export REPO="$PWD/repo" MEDIA="$PWD/TriDF/1_DATA" GT="$PWD/TriDF/2_GT_Final"
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MD=models/Qwen3-VL-8B-Instruct
export RUNS="$HOME/cvpdl/final/runs/m2_img"
export VAL="$RUNS/val_img.csv"
export MAN="$RUNS/manifest"
test -d "$MEDIA" && test -d "$GT" && test -d "$HOME/.cache/huggingface/hub"
cd "$REPO"
```

Use the step-0 models/revisions/packages: detector `0c351dd0...`, mapper `b968826d...`,
torch 2.8.0+cu128, transformers 4.57.6. `--cache-dir "$HOME/.cache/huggingface/hub"`
is mandatory on every plan. `--gpus 0` means the first visible GPU after CUDA_VISIBLE_DEVICES.
Use a new run directory. Resume only with the identical complete configuration, including manifest,
models, prompts, token budget, sampling settings, seed and index. The existing launcher checks sampling
settings only; complete resume configuration validation is not implemented.

## 1. Verify the existing val-image manifest

The server manifest `~/cvpdl/final/runs/m2_img/manifest` was built from
`runs/m2_img/val_img.csv`. Reuse it; do not rebuild over it.
Assert 201 rows: 102 fake + 99 real, all images in the main batch, with matching crosswalk population.

```bash
python -B - <<'EOF'
import csv, os
from collections import Counter
from pathlib import Path
from rd_hallucination.manifest import select_val
with open(os.environ['VAL'], encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))
with open(Path(os.environ['MAN']) / 'crosswalk.csv', encoding='utf-8', newline='') as f:
    crosswalk = list(csv.DictReader(f))
for group in (rows, crosswalk):
    assert len(group) == 201
    assert Counter(r['label'] for r in group) == {'fake': 102, 'real': 99}
    assert all(r['task'].startswith('img_') for r in group)
assert len(select_val(os.environ['VAL'])) == 201
assert all(r['batch'] == 'main' and r['modality'] == 'image' for r in crosswalk)
assert {(r['task'], r['sample_path'], r['label']) for r in rows} == {
    (r['task'], r['sample_path'], r['label']) for r in crosswalk}
print('201 val images: 102 fake + 99 real; crosswalk matches')
EOF
```

## 2. Five-row image smoke: N=2, k=2

Create a separate five-row CSV, manifest and crosswalk from the verified image CSV.
The fixed smoke selection is three fake + two real images.

```bash
python -B - <<'EOF'
import csv, os, random
from pathlib import Path
with open(os.environ['VAL'], encoding='utf-8', newline='') as f:
    reader = csv.DictReader(f)
    headers, rows = reader.fieldnames, list(reader)
rng = random.Random(42)
selected = rng.sample([r for r in rows if r['label'] == 'fake'], 3)
selected += rng.sample([r for r in rows if r['label'] == 'real'], 2)
with (Path(os.environ['RUNS']) / 'smoke5.csv').open('x', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(selected)
EOF
python -B -m rd_hallucination.manifest --val "$RUNS/smoke5.csv" --benchmark-root "$MEDIA" --output "$RUNS/manifest_smoke5"
python -B - <<'EOF'
import csv, os
from pathlib import Path
for path in (Path(os.environ['RUNS']) / 'smoke5.csv',
             Path(os.environ['RUNS']) / 'manifest_smoke5/crosswalk.csv'):
    with path.open(encoding='utf-8', newline='') as f:
        assert len(list(csv.DictReader(f))) == 5, path
EOF
export SM="$RUNS/smoke_001"
test ! -e "$SM"; mkdir -p "$SM"
export CUDA_VISIBLE_DEVICES=0
for i in 0 1; do
  python -B -m rd_hallucination.m2_detect plan --manifest "$RUNS/manifest_smoke5" --run "$SM" \
    --cache-dir "$HOME/.cache/huggingface/hub" --n 2 --temperature 0.7 --top-p 0.9 --top-k 20 \
    --only-sample "$i" > "$SM/cmds_s$i.sh"
done
bash -e "$SM/cmds_s0.sh" 2>&1 | tee "$SM/log_s0.txt"
bash -e "$SM/cmds_s1.sh" 2>&1 | tee "$SM/log_s1.txt"
python -B -m rd_hallucination.m2_aggregate --sample-dir "$SM/s0" --sample-dir "$SM/s1" --k 2 --output "$SM/agg_k2"
```

Before continuing, inspect per-record m2_sampling tags (s0: seed=1000/index=0; s1: seed=2000/index=1),
`B/m2_config/*.json`, responses, timing logs, `m2_diagnostics.csv` and `m2_report.json`.
All five identical responses warrant investigation; diversity is not guaranteed.
`m2_aggregate_config.json` must have missing_records=[]. Apply the section 5 evaluation chain to smoke with
AGG="$SM/agg_k2", VAL="$RUNS/smoke5.csv" and MAN="$RUNS/manifest_smoke5" before the main run.
Restore VAL and MAN to the full image population afterward.

## 3. Main val-image run: N=3

Each sample index i retains seed 1000+1000*i and directory s{i}. Samples may run sequentially on one GPU
or on whichever GPU frees up; keep each index's seed and directory. Run its mapper after detection completes.
The example below runs sequentially; choose CUDA_VISIBLE_DEVICES for the available GPU in each shell.
Detection keeps the step-0 token budget (256), prompt and collect handling. The mapper stays greedy,
thinking off, with the same step-0 model and settings.

```bash
export VAL="$RUNS/val_img.csv" MAN="$RUNS/manifest"
export N=3
export R="$RUNS/val_img_001"
test ! -e "$R"; mkdir -p "$R"
for i in $(seq 0 $((N-1))); do
  python -B -m rd_hallucination.m2_detect plan --manifest "$MAN" --run "$R" \
    --cache-dir "$HOME/.cache/huggingface/hub" --n "$N" --temperature 0.7 --top-p 0.9 --top-k 20 \
    --only-sample "$i" --stage detect > "$R/cmds_det_s$i.sh"
  python -B -m rd_hallucination.m2_detect plan --manifest "$MAN" --run "$R" \
    --cache-dir "$HOME/.cache/huggingface/hub" --n "$N" --only-sample "$i" --stage mapper > "$R/cmds_map_s$i.sh"
done
export CUDA_VISIBLE_DEVICES=0
for i in $(seq 0 $((N-1))); do
  bash -e "$R/cmds_det_s$i.sh" 2>&1 | tee "$R/log_det_s$i.txt"
  bash -e "$R/cmds_map_s$i.sh" 2>&1 | tee "$R/log_map_s$i.txt"
done
```

The image-only manifest has no realvideo commands. Mapper input must end in
`B/main/models/Qwen3-VL-8B-Instruct`; mapper output is `mapB/main`.
Record per-index timings and aggregate diversity. Do not assume sampling is bitwise deterministic.

## 4. Aggregate with fixed, untuned k=2

```bash
export K=2
export AGG="$R/agg_k$K"
SD=(); for i in $(seq 0 $((N-1))); do SD+=(--sample-dir "$R/s$i"); done
python -B -m rd_hallucination.m2_aggregate "${SD[@]}" --k "$K" --output "$AGG"
python -B -m rd_hallucination.m2_report --diagnostics "$AGG/m2_diagnostics.csv" --n "$N" --k "$K"
```

Output is one official-looking detection/mapper run pair under `$AGG/B/main` and `$AGG/mapB/main`,
plus diagnostics, report and config. The aggregator refuses a nonempty output directory.
Inspect missing_records (must be empty), all_invalid flags, mapper exclusions, eligible denominators,
verdict disagreement and pairwise artifact Jaccard. Per-record m2_provenance retains the vote details.

## 5. Main-batch evaluation chain

Use exactly the matching CSV and crosswalk. No realvideo arguments and no handled-list are needed;
all aggregate mapper records have complete checklists. Type-A is outside M2.

```bash
export O="$AGG/eval"
mkdir -p "$O"
X="$MAN/crosswalk.csv"
cd "$REPO"
python -B -m rd_hallucination.validate --input "main=$AGG/mapB/main" --output "$O/B_validation.json"
python -B -m rd_hallucination.check_sets --val "$VAL" --crosswalk "$X" --loaded "main=$AGG/B/main/tasks" \
  --predictions "main=$AGG/B/main/$MD" --mapping "main=$AGG/mapB/main" --type B --output "$O/B_A1.json"
cd "$REPO/TriDF/3_Benchmark"
python -B -m inference.convert_mapping_result_to_eval_csv --input-root "$AGG/mapB/main" --output-root "$O/convB/main" \
  --model Qwen3-VL-8B-Instruct --benchmark typeb_oeq --modality image --prefer-source-id > "$O/convB_main.log" 2>&1
python -B -m inference.cal_score --eval-root "$O/convB/main" --gt-root "$GT" --benchmark-task typeb_oeq \
  --output "$O/B_official.csv" > "$O/B_official.log" 2>&1
python -B -m inference.eval_accuracy "$AGG/B/main/$MD" --strict --output "$O/B_acc.csv" > "$O/B_acc.log" 2>&1
cd "$REPO"
python -B -m rd_hallucination.metrics --crosswalk "$X" --predictions "main=$AGG/B/main/$MD" \
  --mapping "main=$AGG/mapB/main" --gt-root "$GT" --type B --output "$O/B_extra"
```

Read the A1 population gate first (main: 201 for the full run, five for smoke), then validation,
accuracy, official scores and extra metrics, including gt_unmatched_N. Compare with a greedy baseline
restricted to this same 201-image population/crosswalk. Train feasibility was skipped and k was not tuned;
disclose both in reporting. This runbook does not establish GPU feasibility or real-run quality.
