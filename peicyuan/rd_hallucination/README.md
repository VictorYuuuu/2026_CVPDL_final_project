# Step 0 — Phase 1 CPU tools

Layout note: locally the package is now `<repo>/peicyuan/rd_hallucination/`. Run commands from the repo root with `PYTHONPATH=<repo>/peicyuan` so that `baseline_data/...` defaults resolve against the repo root. The server copy keeps the old layout (`~/cvpdl/final/repo/rd_hallucination/` alongside `~/cvpdl/final/repo/TriDF/`), with `PYTHONPATH=<repo>`. Server runbooks and historical reports retain their server/original paths. `ROOT` finds the nearest ancestor containing `TriDF/3_Benchmark` and raises a clear error if none exists; `OFFICIAL` remains that benchmark directory.

Frozen contract: `C:/Users/user/Desktop/CVPDL/final project/specs/spec_step0_baseline.md` (2026-12-11).
Amendment 1 takes precedence: `C:/Users/user/Desktop/CVPDL/final project/specs/spec_step0_amendment1.md` (dual-column real collects).
Amendment 2 takes precedence over both: `C:/Users/user/Desktop/CVPDL/final project/specs/spec_step0_amendment2.md` (thinking-disabled mapper and explicit cache directory).
Amendment 3 takes precedence over all three: `C:/Users/user/Desktop/CVPDL/final project/specs/spec_step0_amendment3.md` (machine-checked score equivalence and consumer scopes).
Official checkout: `TriDF/`, commit `f041a19c4b292f83233a72b48e3241b4867c7ad7`.
CPU tests and command planners do not load models. `mapper_launch` is a separate execution entry point for an authorized GPU run; it patches the verified method in memory and invokes the official runner. Unit tests use synthetic collect files, media placeholders, mapper outputs, fake tokenizers and fake runners. A10 reads the local `1_DATA/` collect CSVs and team split without opening real media or GT. Original collects remain in gitignored `1_DATA/`; only filtered derivatives are written under gitignored results. The server smoke and its mapper failure are reported in Amendment 2; this CPU implementation has not rerun inference or produced new baseline results.

Run commands from `C:/Users/user/Desktop/2026_CVPDL_final_project` with Python 3.12.4. PowerShell setup:

```powershell
$py = 'C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = Join-Path (Get-Location).Path 'peicyuan'  # absolute package parent; preserve when changing cwd
$cache = Join-Path (Get-Location) 'models'  # explicit cache for planning; choose a writable server path for GPU runs
```

Use a fresh output directory or filename for each invocation. Writers refuse existing outputs. No dependency installation is needed in the supplied environment. Parser/scorer imports use the local upstream checkout; official loader integration also imports installed `torch` through its media utilities, with media verification disabled and no GPU calls or model loading. Test package versions and final output are recorded in `PHASE1_REPORT.md`.

## Tools and contracts

| Module | Purpose |
| --- | --- |
| `manifest` | Select visual fake val rows and real rows with `eval_real=1`; filter original collect rows; write crosswalk and task/modality counts. |
| `acceptance` | A10 CSV-only set and batch/task/ID/path equality, expected full-val counts, per-task/batch report. |
| `check_sets` | A1 equality gate for val, crosswalk, official loaded manifests, predictions and mapper source paths, including path/ID pairing and duplicates. |
| `validate` | Classify valid / valid-equivalent / missing-keys / error / empty before conversion, using the official 27-key taxonomy. |
| `metrics` | Per-sample CSV/JSON and sample-macro E1, E2, E3 by modality, task and overall. |
| `reliability sample` | Fixed-seed task-stratified selection of 100 Type-B responses, materialized for an official mapper rerun. |
| `reliability compare` | Artifact × sample agreement, per-artifact rates and every disagreement. |
| `audit` | Task × label stratified 50-response workbook; blank human columns, official definitions, hidden mapper reveal sheet. |
| `truncation.truncation_proxy` | A8 re-encoded token length ≥ limit−5, using a supplied tokenizer; no model/tokenizer download. |
| `run_detection`, `run_type_a`, `run_mapper`, `convert`, `score`, `pipeline accuracy` | Print exact official commands with `--dry-run`. They never execute inference or scoring. |
| `mapper_launch` | Guard and patch Qwen3TextWrapper's template call with enable_thinking=False, then execute official mapper main with unchanged argv. Tested only with fake inference in this CPU task. |

### Manifest and identity

The real collect CSVs are now available locally. A10 was run successfully with:

```powershell
& $py -B -m rd_hallucination.manifest --val baseline_data/splits/v1/val.csv --benchmark-root 1_DATA --output peicyuan/rd_hallucination/results/amendment1_a10_001
& $py -B -m rd_hallucination.acceptance --val baseline_data/splits/v1/val.csv --manifest peicyuan/rd_hallucination/results/amendment1_a10_001 --output peicyuan/rd_hallucination/results/amendment1_evidence_001/A10_verified.json
```

These output paths already exist after acceptance; choose unused paths for a rerun. A10 is a CSV-only check, not a real-media loader run. Regenerate the manifests against the actual media root before Phase 2 on another machine.

Input layout: `<benchmark-root>/<task>/fake_collect.csv` (or `collect.csv`) and `real_collect.csv`. Media columns follow the official resolver (`fake_image`, `real_image`, `fake_mp4`, `real_mp4`, aliases, and task-inferred `fake_data`/`real_data`). All other columns, original `idx` strings (including leading zeros) and row order survive. A single leading `<task>/` is removed from the selected media column, leaving task-relative paths. Existing task-relative paths stay unchanged. Canonical path is always `<task>/<remaining-path>`.

No `--max-samples` filtering is used. Missing selected paths, duplicate selected paths/runner IDs, or absent/blank original `idx` cause failure before any output is created. Absent `idx` is refused because the official fallback uses *filtered* row positions, which cannot preserve original IDs. This limitation must be resolved explicitly if real collects lack `idx`.

The original task directory must contain a discovery sentinel (`fake_collect.csv` or `collect.csv`). Filtered files live separately. Absolute `--collect-name` and `--real-collect-name` point to them, one official runner command per task/batch; media still resolve against the original task directory. This avoids upstream edits, staging links, and media copying. Crosswalk fields include `batch`, canonical `sample_path`, task, `runner_sample_id`, label, modality, `eval_real`, original row number. Real runner IDs are `real-<idx>`.

`main` files retain their original columns under `<manifest>/<task>/`. For `vid_face_reenactment`, `vid_face_swapping`, and `vid_human_img2video`, official image-first resolution selects `real_image`. Their additional selected mp4s go under `<manifest>/realvideo/<task>/`; real collect headers are exactly `idx,real_video`, and the fake collect is a header-only zero-row `idx,fake_video` file. The official detection loader accepts that empty fake file, then loads the real videos with its video prompt, as verified by a synthetic integration test. Only Type-B has a `realvideo` batch.

Every identity is `(batch, task, runner_sample_id)` and every A1 population is `(batch, canonical sample_path)`, with pairwise ID/path checks. A main real image and its realvideo counterpart may share the same task/runner ID. They must never be merged into one official mapper/converter input tree, where upstream would deduplicate them.

Loader identity tests cover image/video aliases, generic data columns, original order, preserved IDs, exact single-prefix removal, excluded real rows and missing val paths. Files are synthetic byte placeholders: they test loader population and hashing, not media decoding.

Expected actual val populations, asserted in tests: Type-B fake 102 image + 160 video = 262; Type-B real 99 + 181 = 280; combined 201 + 341 = 542; Type-A fake 262. Five image and nine video tasks, no audio.

A10: main = 489 Type-B (262 fake + 227 real), realvideo = 53 Type-B (all real), Type-A = 262 main fake; missing/extra = 0. Task-based modality is used even when a video task supplies a real image. The three dual-column tasks contain 53 such images; the real CSVs also contain 14 image-only real samples in `vid_id_preserving_generation`, so the actual total of real images in video tasks is **67**, not 53. This reporting discrepancy with the amendment's aggregate wording is recorded in PHASE1_REPORT; the requested populations and modality assignments remain intact.

### Mapping validation and A1 gate

Use the *model output directory*, which contains task summaries and task subdirectories with per-sample records. Directory readers skip aggregate JSON arrays and `summary__*` files to avoid double counting; directly supplied JSON arrays and JSONL files are also supported. Malformed JSON and duplicate identities fail closed.

Official records have no batch tag. Repeated CLI input arguments accept `main=PATH` / `realvideo=PATH` and tag records in memory, without changing official output files. Untagged legacy input defaults to main; explicit conflicting tags fail. The same convention applies to validation, A1, metrics, reliability and audit. Python APIs accept top-level `batch`, `sample.batch` or `sample.media_meta.source_batch`; explicit tags must agree.

```powershell
$manifest = 'peicyuan/rd_hallucination/results/amendment1_a10_001'
$mainPred = 'main=runs/B01/main/models/Qwen3-VL-8B-Instruct'
$rvPred = 'realvideo=runs/B01/realvideo/models/Qwen3-VL-8B-Instruct'
$mainMap = 'main=runs/B01/mapping/main'
$rvMap = 'realvideo=runs/B01/mapping/realvideo'
& $py -B -m rd_hallucination.validate --input $mainMap --input $rvMap --output peicyuan/rd_hallucination/results/step0/B01_validation.json
& $py -B -m rd_hallucination.check_sets --crosswalk "$manifest/crosswalk.csv" --loaded main=runs/B01/main/tasks --loaded realvideo=runs/B01/realvideo/tasks --predictions $mainPred --predictions $rvPred --mapping $mainMap --mapping $rvMap --type B --output peicyuan/rd_hallucination/results/step0/B01_A1.json
```

`validate` exits 1 if any invalid row is unhandled. `valid` and `valid-equivalent` are acceptable without a handled entry. All-False with every key present is valid; `{}` is missing-keys, blank is empty, any `[ERROR]` is error. The official taxonomy comes from `TriDF/3_Benchmark/inference/runner/vote_parser_robustness.py:109` (`ARTIFACTS`), normalization from line 112 (`_normalize_artifact`), and parsing from lines 156–202 (`parse_artifact_map`); all are imported, not copied. Do not pass validation reports into the converter.

A missing-keys response becomes `valid-equivalent` only when the amendment's nonempty lenient parse has no non-taxonomy True key, no conflicting values among keys normalizing to the same taxonomy category, and exactly the official parser's values after missing categories default to False. Positive-only responses, typo-False checklists and Python-literal all-False dictionaries can qualify. The lenient parser follows only the frozen literal-dict / line-regex rules and supplies equivalence evidence; downstream maps always come from the official parser. Validator rows retain `missing_keys` and `non_taxonomy_false_keys`; the CLI prints all five status counts separately. Complete official maps retain `valid` under the frozen rule, which only reclassifies missing-keys records.

An optional `--handled-list handled.json` is a JSON array with `batch`, `task`, `runner_sample_id`, `response_sha256` (from the validation report), and a nonempty `resolution`. Missing batch in a legacy acknowledgment means main. Each acknowledgment binds batch and exact response, so neither a stale entry nor the other batch's same-ID/same-text failure can be acknowledged accidentally. Existing handled lists remain accepted for any status; entries on `valid-equivalent` rows set `redundant=true` and are counted as redundant without error. Handling does not assign equivalence or change parser values. Handled non-valid records stay excluded from primary extra metrics; the sensitivity option below can additionally score their official parse. Non-taxonomy True claims remain score-affecting, official behaviour retained.

The A1 command also reports invalid detection headlines. Missing prediction/mapping records cause set failure, rather than disappearing from the denominator. Official accuracy must then run with `--strict`, so present invalid headlines count as incorrect; a missing expected record must first be repaired/represented in the summary, never silently accepted by a reduced-population strict report.

The default A1 view is `team-split` (all 542); `--view official` explicitly filters to main (489). Always pass the full inputs when validating the team-split view.

### Extra metrics

E1/E2/E3 tables default to `scope=valid_or_equivalent`. Every extra-metric row reports `valid_equivalent_N` (equivalent records in that eligible subset, before GT exclusions) and `handled_excluded_N` (handled non-valid records excluded from that subset's scoring population). `invalid_mapping_N` counts statuses outside valid/valid-equivalent. Overall/modality/task/batch grouping is now in `grouping`, with the specific value in `group`. Accuracy views keep their existing `scope` and populations.

Pass `--handled-list handled.json --include-handled-official-parse` to `metrics` to retain all primary rows and additionally emit `scope=official_parse_all` sensitivity rows. These also score handled non-valid records using the official map with missing keys False, subject to the same metric subset and GT requirements; their `handled_excluded_N` is zero. Unhandled invalid records still fail closed, even with this flag. The default is off. `per_sample` files retain `validation_status` and `handled`; handled invalid per-sample scores are populated only with the sensitivity option. Official converter, cal_score and accuracy outputs are unchanged.

```powershell
& $py -B -m rd_hallucination.metrics --crosswalk "$manifest/crosswalk.csv" --predictions $mainPred --predictions $rvPred --mapping $mainMap --mapping $rvMap --gt-root D:/TriDF_GT --type B --output peicyuan/rd_hallucination/results/step0/B01_extra
& $py -B -m rd_hallucination.metrics --crosswalk "$manifest/crosswalk.csv" --predictions main=runs/A01/main/models/Qwen3-VL-8B-Instruct --mapping main=runs/A01/mapping/main --gt-root D:/TriDF_GT --type A --output peicyuan/rd_hallucination/results/step0/A01_extra
```

GT uses the official `GroundTruthStore`: `<task>.csv` and optional `<task>_com.csv`; exact sample-path lookup then runner question-ID fallback. Official truth-cell semantics are retained (`[]`, blank, False, etc. are absent). Scoring vocabulary is the intersection of mapper keys and GT columns, matching `cal_score`.

All rates are fractions 0–1. Compute per sample, then mean; do not pool artifact counts. For nonempty GT: Cover = matches/GT count; CHAIR = 1−matches/predicted count; Hal = 1 if CHAIR > 0; F0.5 uses precision 1−CHAIR and beta²=0.25. **An empty mapped list has CHAIR=1 and Hal=1**, including Type-A and E1. GT artifact count zero and unmatched GT are excluded and reported separately; real GT is not required and is marked not-applicable. The official Type-B false-negative classification penalty is retained in per-sample diagnostics.

E1 selects fake Type-B responses classified `Likely Manipulated`. `subset_N` includes all eligible rows; `N` counts valid or valid-equivalent, GT-matched, GT-nonempty scored rows (plus handled non-valid rows in the optional sensitivity scope). `detection_Acc` covers the whole team-split group (fake + real, both batches), with invalid headlines counted wrong; `official_view_Acc` and both denominator fields are also shown. E2 merges all selected real `eval_real=1` responses across both batches, irrespective of detection prediction, then also reports Authentic, Manipulated and invalid-headline strata. It measures whether an answer **claims any category**, plus mean distinct category count. It cannot establish absence of blur/noise or other phenomena in real media. E3 is Type-A CHAIR/Hal **without classification penalty**; the empty-list penalty remains. Empty subsets are `N/A` in summary CSV and JSON `null`.

Both accuracy views are explicit `metric=Acc` rows in the summary and in `accuracy_views.json`: **official-view (main only)**, N=489 on full val; **team-split view (main + realvideo)**, N=542. Counts and accuracy are sample-weighted across the batches, not means of batch means. Results are also grouped by batch. The additional 53 real videos have no artifact GT and do not change official fake-sample Cover/CHAIR/Hal/F0.5 or E1 explanatory scores. No actual accuracies can be reported until inference exists.

`per_sample.csv` contains batch, canonical path, runner ID, task, label, response, detection prediction, mapper/GT categories, validation status, GT status and per-sample metrics. `extra_metrics.csv`/JSON include population counts, scored N, invalid mappings, unmatched GT, zero-GT exclusions and real-image counts within video tasks. Official final metrics are computed only by the official converter/scorer commands below; extra metrics do not replace them.

### Repeatability and blind human audit

```powershell
& $py -B -m rd_hallucination.reliability sample --input $mainPred --input $rvPred --n 100 --seed 42 --output peicyuan/rd_hallucination/results/step0/repeat100_inputs
& $py -B -m rd_hallucination.run_mapper --dry-run --batch main --input-root peicyuan/rd_hallucination/results/step0/repeat100_inputs/main --output runs/repeat100_mapping --cache-dir $cache
& $py -B -m rd_hallucination.run_mapper --dry-run --batch realvideo --input-root peicyuan/rd_hallucination/results/step0/repeat100_inputs/realvideo --output runs/repeat100_mapping --cache-dir $cache
& $py -B -m rd_hallucination.reliability compare --first $mainMap --first $rvMap --selection peicyuan/rd_hallucination/results/step0/repeat100_inputs/selection.csv --second main=runs/repeat100_mapping/main --second realvideo=runs/repeat100_mapping/realvideo --output peicyuan/rd_hallucination/results/step0/repeatability.json
& $py -B -m rd_hallucination.audit --predictions $mainPred --predictions $rvPred --mapping $mainMap --mapping $rvMap --n 50 --seed 42 --output peicyuan/rd_hallucination/results/step0/audit50.xlsx
```

`reliability compare` accepts valid and valid-equivalent outputs on either side, using official values with missing categories False. If either side remains invalid, the pair is listed in `excluded_invalid` with `first_status` and `second_status` and excluded from artifact agreement, whether handled or unhandled. `N` is all matched pairs; `N_compared` and `N_excluded` show the agreement population. `response_identical_N` counts exact raw-response matches across all identity/path-checked pairs, including excluded ones. An all-excluded comparison reports null agreement and per-artifact rates. Identity-set and source-path mismatches still fail.

For audit inputs containing handled invalid mappings, add `--handled-list handled_merged.json` to the audit command above. This accepts one JSON array: merge batch-specific arrays into one file, preserving every entry's batch/hash/resolution. Valid and valid-equivalent rows need no entry; unhandled invalid selected records fail before the workbook is saved. The hidden `Mapper reveal` sheet adds `validation_status` and shows official values with missing categories False. The blind sheet has no validation status. Handling acknowledges a mapping failure; it does not repair the mapper's dropped True claim.

Without `--selection`, the first comparison input must contain **only those selected 100 mappings**. The selection option joins full first-run inputs by `(batch, task, runner_sample_id)` and checks canonical paths too. Comparison requires equal identity sets and matching paths, excludes invalid pairs as described above, and reports disagreements without failing simply because values differ. Selection is invariant to input order: sorted identities, fixed-seed shuffles, at least one sample per batch×task stratum, then proportional largest-deficit allocation. Materialized paths are `<output>/<batch>/<task>/<id>.json`; each batch must be mapped separately. It refuses undersized populations or sample sizes smaller than stratum count. Audit stratifies batch × task × fake/real, includes both labels, omits batch/task/label from the visible blind sheet, preserves full response text, supplies official definitions, and hides mapper judgments and batch-aware identities in `Mapper reveal`. Hidden sheets are a blind-review convenience, not access control; unhide only after human judgments. Formula-like response strings remain text. Real human audit and model repeatability checks remain unrun.

Use `--selection selection.csv` on `reliability compare` to filter a full first run and require the second run to match that selection exactly.

For A4, the same sampler supports `--n 10` only if the input population contains no more than ten batch×task strata; alternatively supply a separately selected ten-response manifest. No Type-B generation repeat has been run in Phase 1.

### Truncation proxy

```python
from rd_hallucination.truncation import truncation_proxy
result = truncation_proxy(response_text, tokenizer, limit=256)  # 512 for Type-A
# result: reencoded_length, limit, near_limit_proxy
# Report mean(near_limit_proxy) over the intended response population.
```

This uses `tokenizer.encode(..., add_special_tokens=False)`. It is a proxy, not an observed generation finish reason or exact truncation rate. Tests use a fake tokenizer only.

## Phase 2/3 command planning (dry-run only)

```powershell
& $py -B -m rd_hallucination.run_detection --dry-run --manifest $manifest --run runs/B01 --cache-dir $cache
& $py -B -m rd_hallucination.run_type_a --dry-run --manifest $manifest --run runs/A01 --cache-dir $cache
& $py -B -m rd_hallucination.run_mapper --dry-run --batch main --input-root runs/B01/main/models/Qwen3-VL-8B-Instruct --output runs/B01/mapping --cache-dir $cache
& $py -B -m rd_hallucination.run_mapper --dry-run --batch realvideo --input-root runs/B01/realvideo/models/Qwen3-VL-8B-Instruct --output runs/B01/mapping --cache-dir $cache
& $py -B -m rd_hallucination.convert --dry-run --batch main --input-root runs/B01/mapping/main --output runs/B01/eval --type B
& $py -B -m rd_hallucination.convert --dry-run --batch realvideo --input-root runs/B01/mapping/realvideo --output runs/B01/eval --type B
& $py -B -m rd_hallucination.score --dry-run --input-root runs/B01/eval/main --gt-root D:/TriDF_GT --output peicyuan/rd_hallucination/results/step0/B01_official.csv --type B
& $py -B -m rd_hallucination.pipeline accuracy --dry-run --batch main --input-root runs/B01/main/models/Qwen3-VL-8B-Instruct --output peicyuan/rd_hallucination/results/step0/B01_official_view_accuracy.csv
```

Detection defaults to `--batch all`, printing 14 main task commands and three realvideo commands; `--batch main` or `--batch realvideo` restricts it. Run roots become `<run>/main` and `<run>/realvideo`. Type-A only prints main commands. Mapper and converter require one batch per call (default main); their output root becomes `<output>/<batch>`, while input root is already the explicit per-batch directory. Never pass a mixed-batch root into official mapper or converter. Official score/accuracy accept main only; team-split accuracy comes from `metrics` with both tagged inputs. They have no official batch flag, so the planners implement separation through paths without modifying upstream.

For Type-A, rerun main mapper/convert/score with the A01 paths and `--type A` on convert/score. There is no Type-A detection accuracy. Planners print PowerShell and POSIX commands, exact official module names and required cwd `TriDF/3_Benchmark`. Paths are made absolute before changing cwd. Set `PYTHONDONTWRITEBYTECODE=1` and `CUDA_VISIBLE_DEVICES=0`. Detection and Type-A fix seed 42, model `Qwen/Qwen3-VL-8B-Instruct`, token limits 256/512, 16 frames, and one GPU. Mapper fixes local `Qwen/Qwen3-8B`, response field, 1024 tokens; official runner fixes per-attempt seed to 42+attempt and clears generation overrides. No unsupported mapper seed flag is invented. Converter uses `--prefer-source-id`. Official-view accuracy runs **once** over the main model directory's top-level task summaries with `--strict`, without recursion.

These are command planners: there is deliberately no execute switch on the planning scripts. The separate `mapper_launch` entry point executes the official mapper and is for authorized Phase 2/3 use only. Commands are not an end-to-end acceptance gate: run `validate` and `check_sets` before conversion/accepting scores. Run inference and mapper in separate processes so models unload between phases. Use fresh run paths. Phase 2 needs image/video five-sample manifests, a printed actual processor prompt (including a realvideo video-prompt check for A9), single-3090 peak allocated/reserved/process VRAM and elapsed time measurement. Any OOM or >24 GiB requires stopping; do not reduce frames/resolution or quantize. Phase 3 full-val execution requires explicit user approval. No GPU actions were performed in this local implementation task.

## Amendment 2: launcher, cache and smoke contract

The frozen amendment reports that the first local Qwen3-8B mapper smoke exhausted its 1024-token budget in thinking mode, leaving Type-B 4/10 and Type-A 3/6 valid. Those are historical server observations, not results from the corrected launcher. Do not reuse their run directories, combine them with new outputs, or label them as thinking-disabled.

Verified source references in the pinned official checkout:

- `inference/wrappers/qwen.py:406-425`: `_build_prompt(self, prompt: str) -> str`; lines 415-419 call `apply_chat_template` without `enable_thinking`. Lines 420-425 contain the exception/no-template fallback paths.
- `inference/wrappers/qwen.py:442-452`: generation uses that prompt and greedy decoding (`do_sample=False`, temperature 0.0).
- `inference/runner/eval_hallucination_from_analysis_text.py:405-407,482-484`: each sample clears system_hint, user_prefix and generation_overrides, so a user prefix is not a solution.
- That runner's `main()` is at line 523; lines 576-600 forward cache/loading settings, build the wrapper and dispatch local inference. Its `--cache-dir` is at line 344.
- `inference/cli/run_detection.py:83` and `run_perception.py:69`: default cache `/project/aimm/benchmark/models`. All detection/Type-A/mapper planners now require `--cache-dir`; none silently uses that default.

`mapper_launch` verifies the live method's signature and SHA256 of its dedented, normalized source before changing the class. Expected method-source SHA256 is `f7c3251f1ba8c4ad4430a4753d3e630136d425349bd666935da2b357721dcbae`, reviewed against official commit `f041a19c4b292f83233a72b48e3241b4867c7ad7`. It compiles the verified method in memory with exactly one AST addition: `enable_thinking=False` on the existing template call. Messages, tokenize=False, add_generation_prompt=True and official fallbacks stay intact. Missing/changed targets or unverifiable source stop with a clear nonzero error before importing the runner. This intentionally requires review if upstream source changes, even if a change looks harmless. No upstream file or tokenizer object is modified. The original class method is restored when the runner returns or raises. The official argv is passed through unchanged.

The launcher prints this configuration plus the verified official reference commit before dispatch:

> mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens

Use that exact caption on **every result table** derived from this mapper, including official score tables assembled manually. Extra/per-sample metric CSVs/JSON include `mapper_configuration`; agreement reports carry it at the root; audit workbooks show it in Definitions and print headers. These captions describe the required configuration, not automatic proof about arbitrary supplied files: use only validated outputs from a fresh thinking-disabled run. Historical files and reports are not retroactively relabeled.

### Exact cwd / PYTHONPATH contract

The absolute package parent must already be on PYTHONPATH before Python resolves `-m rd_hallucination.mapper_launch`: `<repo>/peicyuan` locally, or `<repo>` for the old server layout. Repository discovery searches ancestors of the package for `TriDF/3_Benchmark`. The tested execution cwd is `<repo>/TriDF/3_Benchmark`. After its own import, the launcher inserts `<repo>/TriDF/3_Benchmark` into sys.path, using its installed file location, so `inference.*` imports resolve to that checkout. It does not change cwd or argv. Planners make path arguments absolute before the cwd change, print the required PYTHONPATH root, and select the launcher for mapper commands.

For an authorized server run, substitute absolute paths (this command was **not** executed against a real model here):

```bash
REPO=/absolute/path/to/the/team/repo
MODEL_CACHE=/absolute/writable/path/to/model_cache
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cd "$REPO/TriDF/3_Benchmark"
python -B -m rd_hallucination.mapper_launch \
  --input-root "$REPO/runs/smoke/B/main/models/Qwen3-VL-8B-Instruct" \
  --output-dir "$REPO/runs/smoke/amend2_mapping/main" \
  --backend local --model-id Qwen/Qwen3-8B --analysis-field response \
  --max-new-tokens 1024 --modalities image video --cache-dir "$MODEL_CACHE"
```

Unlike the planner's `--output` root (which gets `/main` or `/realvideo` appended), the launcher's `--output-dir` is the exact official output directory. Use a separate call/directory for realvideo and for Type-A. Detection, Type-A and mapper planning require a nonblank cache path in both the Python API and CLI; relative cache paths are resolved against the planning cwd. The actual cache must be writable by the server process. Frozen model IDs, seeds, greedy decoding, token limits and frame count have not changed.

### Smoke A1 must use a subset val CSV

A full-val gate must not be applied to a smoke subset. Create a separate CSV listing exactly the selected canonical rows from team val, retaining task, label and eval_real; never edit `baseline_data/splits/v1/val.csv`. Build the smoke manifests and check their outputs against that same subset:

```powershell
$smokeVal = 'runs/smoke/subset_val.csv'
$smokeManifest = 'peicyuan/rd_hallucination/results/smoke_manifests_amend2'
& $py -B -m rd_hallucination.manifest --val $smokeVal --benchmark-root D:/actual_media_root --output $smokeManifest
& $py -B -m rd_hallucination.check_sets --val $smokeVal --crosswalk "$smokeManifest/crosswalk.csv" --loaded main=runs/smoke/B/main/tasks --predictions main=runs/smoke/B/main/models/Qwen3-VL-8B-Instruct --mapping main=runs/smoke/amend2_mapping/main --type B --output peicyuan/rd_hallucination/results/smoke_A1_amend2.json
```

The example is a main-only smoke subset. If the subset includes realvideo, also pass `--loaded realvideo=... --predictions realvideo=... --mapping realvideo=...` for its separate outputs. The default team-split view then checks all selected batches. For a main-only official-view check, use `--view official`. Type-A uses the same subset val plus `--type A`, its fake-only outputs and corresponding loaded manifests.

## Unit tests

Step 1 Z follows the frozen r0+r1+r2 specification; execution commands are in
[STEP1_Z_RUNBOOK.md](STEP1_Z_RUNBOOK.md). Z2 repairs the frozen category-filter
checklist; Z1 measures spatial specificity as a candidate GT-support signal.
Image-level GT does not validate localization. **All Z val results are exploratory**:
Z was designed after observing val Cover loss and category prevalence (adaptive
reuse). Policies are selected and frozen on train before new val inference.
Passing the repair gate is separate from a zoom benefit over the independently
selected full-image policy. The descriptive upscaled subsets never select policies.

```powershell
New-Item -ItemType Directory -Path peicyuan/rd_hallucination/.test_tmp -Force | Out-Null
& $py -B -m pytest peicyuan/rd_hallucination/tests -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/review_amend2_001
```

Choose a new `--basetemp` on reruns so pytest does not replace a prior directory. Coverage includes the original 39 tests plus template kwargs/output equivalence, all official fallback paths, source/signature/missing-target rejection, fatal CLI exit, unchanged argv, class restoration, required cache paths, launcher planning, result captions and an actual `python -B -m rd_hallucination.mapper_launch` subprocess from the official cwd. That subprocess imports the real Qwen class and verifies its source, but substitutes a fake runner and tokenizer; no model or GPU inference is run. Cacheprovider is disabled and bytecode writes remain disabled.
