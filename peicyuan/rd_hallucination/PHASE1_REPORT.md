# Phase 1 report — CPU-only Step 0

Layout note: commands and recorded paths below use the original/server layout `<repo>/rd_hallucination` with `PYTHONPATH=<repo>`. For the relocated local package use `PYTHONPATH=<repo>/peicyuan`, prefix package file paths with `peicyuan/`, and keep cwd at the repo root for `baseline_data/...` defaults. See [README.md](README.md) for local setup.

Implemented the frozen spec's Phase 1 tooling. No model was loaded, no GPU API or inference runner was called, no network was used, and no package was installed. No real TriDF media or GT were used. Official parser, data loaders, converter and scorer were exercised only with synthetic data. The real team `val.csv` was read for the population assertions.

## Execution record

- Cwd: `C:/Users/user/Desktop/2026_CVPDL_final_project`.
- Branch: `exp/claude/20261211-tridf-rd` (unchanged).
- Work start: `2026-12-11T21:47:37.8611526+08:00`, the first explicitly recorded wall-clock timestamp. Initial read-only exploration began shortly before this; its exact start was not captured.
- Final pytest start: `2026-12-11T21:59:13.1584238+08:00`.
- Final pytest end: `2026-12-11T21:59:19.0176704+08:00`.
- Final pytest exit code: **0**; **30 passed in 4.75s**. Full final pytest output is included below, untruncated, and saved separately as UTF-8 `pytest_phase1.txt`.
- Runtime: Windows, Python 3.12.4, pytest 9.1.1, pluggy 1.6.0, anyio 4.14.1, pandas 2.2.3, numpy 2.4.6, openpyxl 3.1.5, torch 2.5.1+cu121, Pillow 12.3.0. Torch is imported by official loader media utilities; no model or CUDA functionality is invoked.
- Upstream commit: `f041a19c4b292f83233a72b48e3241b4867c7ad7`; `git -C TriDF status --short` is empty after testing. Bytecode writes were disabled before upstream imports and in subprocesses.
- `baseline_data/splits/v1/val.csv` SHA256: `6a974157eafe1fcc92239ff1df3c9c05998f68f55269961a2ffabda10ca32161`. No tracked files in `baseline_data/` changed.
- No commit, push, branch operation, remote operation, or explicit file deletion was performed. Git emitted a nonfatal permission warning when reading the user's global ignore file; no configuration was changed.

Exact final test command, after creating the local temporary parent directory:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& 'C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe' -B -m pytest rd_hallucination/tests -v -ra --basetemp=rd_hallucination/.test_tmp/final_001
```

The final run piped output through `Tee-Object -FilePath rd_hallucination/pytest_phase1.txt`, captured `$LASTEXITCODE`, and recorded timestamps in `test_run_metadata.json`. Use a new basetemp directory when repeating the command. Early iterations: first run had 13 passed / 7 fixture setup errors because the basetemp parent directory had not been created; creating that parent fixed setup. Subsequent completed runs passed 20, 26, then 30 tests as coverage grew. An earlier negative planner CLI test omitted `--dry-run` only to verify argparse rejection; it exited before command planning or any official invocation. That negative invocation was removed from the final suite to keep all planner invocations explicitly in dry-run mode.

## Files created

Repo root: `.gitignore` only.

Under `rd_hallucination/`:

- `__init__.py`, `common.py`, `official.py`: package, strict IO/canonical identities, upstream CPU parser integration.
- `manifest.py`, `check_sets.py`: filtered collects/crosswalk/counts and A1 population/identity gate.
- `validate.py`: mapper validation and hash-bound handled-list support.
- `metrics.py`: per-sample diagnostics, E1/E2/E3, grouped summaries and explicit exclusions.
- `reliability.py`, `audit.py`, `truncation.py`: stratified sample materialization, artifact agreement, blind audit workbook and tokenizer proxy.
- `pipeline.py`, `run_detection.py`, `run_type_a.py`, `run_mapper.py`, `convert.py`, `score.py`: dry-run-only official command planners; accuracy is `pipeline accuracy`.
- `tests/conftest.py`, `tests/test_phase1.py`: 30 CPU/synthetic tests.
- `README.md`: contracts, exact commands, definitions, limitations and future work.
- `pytest_phase1.txt`, `test_run_metadata.json`, `PHASE1_REPORT.md`: final validation evidence and this report.

Ignored local `.test_tmp/` holds synthetic fixtures and workbooks from testing. There are no real-data results under `results/step0/`.

## Design and validation by deliverable

1. **Manifest (§3.1).** Read original per-task collects and visual val selection, preserving original `idx`, other columns and row order. Strip exactly one task prefix in the chosen media field. Refuse missing selected paths, duplicate selected paths/IDs and unstable missing/blank original IDs before writing output. Crosswalk includes task/runner ID, canonical path, label, modality, eval_real and original row. Per-task and per-modality counts are written. Absolute filtered collect paths are supported by the official loader; one official command per task keeps the original media root, requiring neither upstream changes nor staging media. Tests call both official Type-A and Type-B discovery/loaders with synthetic on-disk media, image/video aliases and generic fake_data/real_data formats, verifying exact path sets, IDs, real-prefix behavior and row order.

2. **Mapper validator (§4.2).** Uses the official parser and exact 27-key artifact list, including keys for nonvisual artifacts because the official mapping prompt always requests them. Complete all-False output is valid; missing keys, `[ERROR]`, and blank output remain separate. Invalid rows produce exit 1 unless their exact task/ID/response hash has a nonempty handling resolution. Empty inputs and malformed data fail closed. Unit tests include actual validator CLI exit codes. No invalid output is rewritten to all-False.

3. **E1/E2/E3 (§5).** Sample-macro arithmetic, overall/image/video/task reports, N/A for empty subsets, and per-sample CSV/JSON diagnostics. E1 reports eligible subset size, scored N, and whole-group strict detection Acc. E2 reports all selected real answers and Authentic/Manipulated/invalid-headline strata, claim rate and distinct-category mean. E3 reports Type-A CHAIR/Hal without classification penalty. Official empty-list CHAIR=1/Hal=1 is preserved. Official GroundTruthStore handles original/commercial GT and path-then-ID lookup. Only shared GT/mapper artifact columns contribute. GT-unmatched and zero-artifact exclusions are counted. Hand-computed cases and official converter/scorer comparisons cover the formulas, Type-B penalty, E1 subset and Type-A no-classification-penalty behavior.

4. **Repeatability (§6.1).** Seed-42, input-order-invariant task stratification selects 100 responses. Minimum one per stratum, then proportional largest-deficit quotas. Materializes an official mapper-compatible task tree and selection CSV. Comparison can filter the first full run by this selection, requires matching valid populations, and reports every artifact×sample cell, overall/per-artifact agreement and disagreements. Synthetic one-cell change yields 2699/2700 agreement. A disagreement is reported, not treated as an execution failure.

5. **Human audit (§6.2).** Default 50 responses, task×label stratification, both real/fake required. Workbook includes response text, blank human judgments for all categories, official artifact definitions and a hidden separate mapper/identity reveal sheet. Visible audit rows omit identity and source label to support blinding. Formula-like responses are stored as literal strings. Workbook tests reopen the file and check row counts, definitions, hidden status, dropdowns, preserved response text and judgments. This implements a generator; no real human audit has occurred. Validation is structural, not an Excel application render review.

6. **Truncation proxy (§7 A8).** Supplied tokenizer's encode with add_special_tokens=False; flag length ≥ limit−5. Fake-tokenizer boundary tests cover 256 and 512 limits. No tokenizer or model download. README explicitly distinguishes the proxy from actual truncation/finish reason.

7. **Phase 2/3 entry scripts.** Require --dry-run, print official argv for the correct upstream cwd, never execute. Detection/Type-A fix seed 42, token limits 256/512, video frames 16 and Qwen3-VL-8B-Instruct. Mapper fixes local Qwen3-8B, response field and 1024 tokens; official seed behavior is documented rather than inventing a nonexistent mapper CLI flag. Converter uses --prefer-source-id. cal_score is official. Accuracy is one nonrecursive invocation over the model directory's task summaries with --strict. Tests validate flags and exercise mapper command printing only; official synthetic converter/scorer testing is separate from these planners.

8. **Tests / A1.** Final 30 tests cover real, misclassified fake, empty map list, missing keys, error output, empty subset, GT missing/zero, exact loader identity, equal-count/different-set rejection, swapped path-ID pairs, record readers and deduplication failures, deterministic sampling, audit structure, token boundaries, CSV N/A and command settings. Real val test asserts 102/160 fake, 99/181 real, 542 total, 262 Type-A, five image tasks and nine video tasks. `check_sets` additionally supplies a reusable CLI gate for all four pipeline populations plus the crosswalk.

9. **README.** Contains full CPU and future dry-run commands, detailed data contracts, official versus extra metrics, what has not been run and GPU-stage requirements.

10. **Git ignore.** Excludes upstream clone, runs, models, common media/data/GT/shard directories, weight files, caches, virtual environments, local result directories and .env. Does not hide tracked team split files.

## Deviations, limitations and Phase 2 risks

- No frozen-spec behavior was intentionally changed. Missing original idx is a conservative hard failure instead of allowing upstream's filtered-row fallback to change IDs. If real collects lack stable idx, stop that manifest part and agree on a stable-ID contract before proceeding.
- Entry scripts are command planners with no execute mode in Phase 1. They do not automate validation or grant GPU/full-val authorization. Acknowledged invalid mappings remain explicitly excluded from extra metrics; acknowledgments do not repair official converted scores. A corrected run or documented consistent exclusion is required before accepting final metrics.
- Real collect schemas, media availability/decoding and GT joins cannot yet be verified. Official GT lookup may fall back to question_id and merges commercial GT with upstream precedence. Inspect real join counts and zero-GT exclusions in Phase 2. Do not infer population identity merely from matching totals.
- Official runner can silently skip nonexistent media; run the A1 loaded-manifest check before accepting inference/scoring. Invalid detection headlines count wrong, while missing expected records fail A1 and must be repaired/represented before trusting strict accuracy.
- One command per task reloads the tested model for each task. This is compatible with unmodified official flags and preserves exact populations, but may add startup time. Models must run sequentially, with fresh output directories.
- Official mapper scans summary and individual JSON files but deduplicates task/sample IDs. Our directory reader deliberately uses individual records only; explicit selected rerun trees prevent accidental extra populations. Recheck the final mapper path/ID crosswalk before conversion.
- No GPU memory limit was tested. Phase 2 still needs image and video five-sample smoke runs, an actual processor prompt inspection, installed video dependencies, all three requested peak VRAM measurements, stage timing, and A4 generation repeat checks. Stop on OOM or >24 GiB; do not change frames, resolution or precision/quantization to get through it.
- Actual 100-response mapper repeatability, actual 50-response audit package, human review, tokenizer truncation rates, official baseline results and steven aggregate comparisons remain unrun. No full-val GPU work is authorized by this implementation report; Phase 3 requires user approval.
- The workbook generator uses the supplied openpyxl dependency and is checked by reopening synthetic outputs. Native Excel rendering was not performed. Hidden reveal sheets are not security controls; full response strings remain available in the cells.
- The only recorded setup failure was the first pytest temporary-directory parent issue described above; all final tests pass. No dependency was missing. No upstream modification was needed.

## Full final pytest output

```text
============================= test session starts =============================
platform win32 -- Python 3.12.4, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\user\Desktop\2026_CVPDL_final_project
plugins: anyio-4.14.1
collecting ... collected 30 items

rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[img_editing-fake_image-real_image] PASSED [  3%]
rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[vid_generation-fake_mp4-real_mp4] PASSED [  6%]
rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[img_generation-fake_data-real_data] PASSED [ 10%]
rd_hallucination/tests/test_phase1.py::test_real_val_a1_population PASSED [ 13%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[all-false] PASSED [ 16%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[missing-key] PASSED [ 20%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[error] PASSED   [ 23%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[empty] PASSED   [ 26%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[whitespace] PASSED [ 30%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[empty-dict] PASSED [ 33%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[error-with-complete-map] PASSED [ 36%]
rd_hallucination/tests/test_phase1.py::test_validator_handled_is_specific PASSED [ 40%]
rd_hallucination/tests/test_phase1.py::test_metrics_hand_calculated_macro_empty_misclassification PASSED [ 43%]
rd_hallucination/tests/test_phase1.py::test_metrics_real_misclassified_gt_missing_empty PASSED [ 46%]
rd_hallucination/tests/test_phase1.py::test_a1_equal_counts_are_not_equal_sets PASSED [ 50%]
rd_hallucination/tests/test_phase1.py::test_repeatability_sampling_and_one_cell_change PASSED [ 53%]
rd_hallucination/tests/test_phase1.py::test_truncation_proxy_fake_tokenizer PASSED [ 56%]
rd_hallucination/tests/test_phase1.py::test_audit_blind_and_reveal PASSED [ 60%]
rd_hallucination/tests/test_phase1.py::test_official_converter_and_scorer_synthetic PASSED [ 63%]
rd_hallucination/tests/test_phase1.py::test_pipeline_frozen_flags_and_no_execution PASSED [ 66%]
rd_hallucination/tests/test_phase1.py::test_validation_cli_exit_codes_and_handled PASSED [ 70%]
rd_hallucination/tests/test_phase1.py::test_strict_record_reader_no_silent_drop_or_duplicates PASSED [ 73%]
rd_hallucination/tests/test_phase1.py::test_repeatability_selection_tree_and_cli_filter PASSED [ 76%]
rd_hallucination/tests/test_phase1.py::test_a1_full_identity_pairing PASSED [ 80%]
rd_hallucination/tests/test_phase1.py::test_metrics_uses_only_shared_artifact_columns PASSED [ 83%]
rd_hallucination/tests/test_phase1.py::test_metrics_cli_na_and_per_sample_csv PASSED [ 86%]
rd_hallucination/tests/test_phase1.py::test_manifest_refuses_unstable_or_duplicate_ids[] PASSED [ 90%]
rd_hallucination/tests/test_phase1.py::test_manifest_refuses_unstable_or_duplicate_ids[009] PASSED [ 93%]
rd_hallucination/tests/test_phase1.py::test_e1_e3_differential_official_scoring[A] PASSED [ 96%]
rd_hallucination/tests/test_phase1.py::test_e1_e3_differential_official_scoring[B] PASSED [100%]

============================= 30 passed in 4.75s ==============================
```

Report completed: 2026-12-11T22:00:52.098015+08:00

## Amendment 1

Implemented `spec_step0_amendment1.md` after reading it fully. This section supersedes the original report where batch identity, real-collect availability, run layout or accuracy populations changed. Scope remains Phase 1, CPU only. No network, GPU operations, model loading/downloads, installation, commits or pushes. No real media or GT were opened. Original collect files remain only in gitignored `1_DATA/`; filtered derivatives are under gitignored results.

### Execution record and exact commands

- Cwd for every command below: `C:/Users/user/Desktop/2026_CVPDL_final_project`.
- Amendment work start: `2026-12-11T22:05:38.6180398+08:00`.
- Python: `C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe` (3.12.4). Package versions are unchanged from the original report.
- Final tests: **39 passed in 4.98s**, exit **0**. All original 30 test cases remain and pass; assertions referring to identity tuples or hidden workbook columns were updated for batch. Nine new amendment tests pass.

```powershell
$py = 'C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $py -B -m rd_hallucination.manifest --val baseline_data/splits/v1/val.csv --benchmark-root 1_DATA --output rd_hallucination/results/amendment1_a10_001
& $py -B -m rd_hallucination.acceptance --val baseline_data/splits/v1/val.csv --manifest rd_hallucination/results/amendment1_a10_001 --output rd_hallucination/results/amendment1_evidence_001/A10_verified.json
& $py -B -m pytest rd_hallucination/tests -v -ra --basetemp=rd_hallucination/.test_tmp/amendment1_final_001
```

The pytest command was piped through `Tee-Object -FilePath rd_hallucination/pytest_amendment1.txt`, capturing the exit code and timestamps in `amendment1_test_run_metadata.json`. Its log was converted to UTF-8 without removing output. All output directories/files were new when executed; use unused paths for reruns.

| Check | Start (Asia/Taipei) | End | Exit code |
| --- | --- | --- | ---: |
| A10 manifest builder | 2026-12-11T22:10:55.3839758+08:00 | 2026-12-11T22:10:58.7515241+08:00 | 0 |
| A10 CSV identity verifier | 2026-12-11T22:16:38.9334011+08:00 | 2026-12-11T22:16:42.1108324+08:00 | 0 |
| Combined pytest | 2026-12-11T22:17:16.9203563+08:00 | 2026-12-11T22:17:22.9239466+08:00 | 0 |

Before the combined run, the original 30 tests and the nine new tests passed separately. No test failed during this amendment implementation. An initial attempt to assemble this documentation through a PowerShell inline Python string failed with a quoting-related SyntaxError before writing anything; the report was then appended with the patch tool. This did not affect source data, acceptance or tests.

### Changes and loader verification

Changed `common.py`, `manifest.py`, `check_sets.py`, `validate.py`, `metrics.py`, `reliability.py`, `audit.py`, `pipeline.py`, `README.md`, and `tests/test_phase1.py`. Added `acceptance.py`, `tests/test_amendment1.py`, `pytest_amendment1.txt`, and `amendment1_test_run_metadata.json`. This report is appended, preserving original evidence. No amendment edit was needed to the root `.gitignore`, which already excludes `1_DATA/` and results.

- **Manifest:** main retains existing task-level filtered file locations and original columns. The three amended tasks additionally get `realvideo/<task>/real_collect.csv` with exactly `idx,real_video`, plus a header-only `idx,fake_video` fake collect. Original idx and row order survive. Exactly one task prefix is stripped from the selected media field. Crosswalk and counts include batch; duplicate checks use batch/task/runner ID.
- **Official loader:** read the unmodified resolver and loader in `inference/dataio/samples.py`. Image-first resolution selects `real_image` from a dual-column collect. A video-only real collect selects `real_video` with video modality. A zero-row fake collect returns an empty list but does not stop real-row loading with no max_samples limit. The public official detection-loader synthetic test verifies zero fake + one real mp4, ID real-007, video modality and exact equality with the official video prompt. Main real-image loading is separately checked against the image prompt. No upstream modification or workaround was needed. A9 actual processor/model prompt printing remains Phase 2 work.
- **Identity:** all matching/merging uses `(batch, task, runner_sample_id)`. A1 populations use `(batch, canonical path)`, plus complete path/ID pairing checks. Official records lack batch fields, so repeated `main=PATH` / `realvideo=PATH` CLI inputs tag records in memory without modifying official outputs. Legacy untagged records default to main. Explicit conflicting tags fail. Loaded task-manifest arrays use the same input convention.
- **Validation:** handling acknowledgments are also batch-bound. Same-ID, same-text failures in different batches cannot share a handling acknowledgment. The full 27-key requirement remains unchanged.
- **Metrics:** E2 merges both batches and all selected real responses. Realvideo rows are real and GT-not-applicable, so they do not affect E1 explanatory metrics or official fake-sample Cover/CHAIR/Hal/F0.5. Type-A remains main/fake only. Reporting modality follows task names, including video-task real images. Both accuracy views and their denominators are explicitly labeled in summaries and `accuracy_views.json`; invalid detection headlines count wrong. Grouping also includes batch.
- **Reliability/audit:** stratification is batch × task (audit additionally label). Selection paths are `<batch>/<task>/<id>.json`; selection CSV and agreement cells include batch and canonical paths. Comparison checks path/ID pairs. Hidden audit reveal sheets include batch. Same task/real-ID across batches coexists without collisions.
- **Planners:** detection prints separate main/realvideo run roots: 14 main + 3 realvideo task commands for full val. Type-A prints only 14 main commands. Mapper/converter calls operate one batch at a time and namespace output under `<output>/<batch>`. A mixed official input tree could deduplicate same task/IDs and must not be used. Official scorer and accuracy use main; team-split accuracy comes from the batch-aware join. Frozen model, seed, token, frame, parser and strict settings remain intact.

### A10: actual official collect CSV acceptance

Manifest directory: `rd_hallucination/results/amendment1_a10_001/`; crosswalk: `crosswalk.csv`. Verified report: `rd_hallucination/results/amendment1_evidence_001/A10_verified.json`. Acceptance compares val batch/path sets, filtered-collect-derived batch/task/ID/path pairs and crosswalk pairs. Type-A fake sets are verified separately. It does not open media or check real-media existence. Only filtered derivatives were written; original collect files were not copied elsewhere.

| Batch | Type-B fake | Type-B real | Type-B total | Type-A fake |
| --- | ---: | ---: | ---: | ---: |
| main | 262 | 227 | 489 | 262 |
| realvideo | 0 | 53 | 53 | 0 |
| Combined | 262 | 280 | **542** | **262** |

**Missing 0, extra 0**, with exact sets and path/ID pairs checked. Type-B modality totals remain image=201 and video=341. Main has image=201 and video=288; realvideo adds video=53. Type-A remains image=102 + video=160 = 262. Video-task real population is main=128 + realvideo=53 = 181.

| Batch | Task | Fake | Real | Type-B | Type-A |
| --- | --- | ---: | ---: | ---: | ---: |
| main | img_editing | 14 | 17 | 31 | 14 |
| main | img_face_swapping | 20 | 33 | 53 | 20 |
| main | img_facial_attribute | 28 | 17 | 45 | 28 |
| main | img_generation | 23 | 15 | 38 | 23 |
| main | img_id_preserving_generation | 17 | 17 | 34 | 17 |
| main | vid_editing | 7 | 4 | 11 | 7 |
| main | vid_face_reenactment | 15 | 21 | 36 | 15 |
| main | vid_face_swapping | 18 | 18 | 36 | 18 |
| main | vid_full-body_puppetry | 13 | 7 | 20 | 13 |
| main | vid_human_img2video | 21 | 14 | 35 | 21 |
| main | vid_human_scene_generation | 14 | 14 | 28 | 14 |
| main | vid_id_preserving_generation | 20 | 14 | 34 | 20 |
| main | vid_lip-syncing | 28 | 19 | 47 | 28 |
| main | vid_talking_head_synthesis | 24 | 17 | 41 | 24 |
| realvideo | vid_face_reenactment | 0 | 21 | 21 | 0 |
| realvideo | vid_face_swapping | 0 | 18 | 18 | 0 |
| realvideo | vid_human_img2video | 0 | 14 | 14 | 0 |

### Real-image count discrepancy in the amendment

The three named dual-column tasks contain exactly **53 real images**: reenactment 21, face_swapping 18, img2video 14. However, `1_DATA/vid_id_preserving_generation/real_collect.csv` has only `idx,real_image` and contributes **14 additional** selected jpg/png real samples. All video tasks therefore contain **67 real images**, all in main: 53 from the three amended tasks + 14 from id-preserving generation.

The verified report exposes both `dual_column_video_task_real_image_N=53` and `video_task_real_image_N=67`. The amendment's aggregate annotation that main video-task real samples include only 53 images is incomplete. That annotation is reported as a discrepancy rather than repeated as a fact; the spec owner should correct it. No populations, batch assignments, task-based modalities, source data or frozen spec were changed to fit the annotation. The secondary batch remains exactly the requested 53 mp4s from the three named tasks.

### Both accuracy views

| View | Full-val population | Computation |
| --- | --- | --- |
| official-view (main only) | 489 = 262 fake + 227 real | One nonrecursive official eval_accuracy --strict pass over main task summaries; batch-aware metrics also report the same main-only fraction. |
| team-split view (main + realvideo) | 542 = 262 fake + 280 real | Correct predictions across both batches / all 542 expected identities, joined by batch/task/ID and verified paths; invalid headlines count wrong. |

Actual baseline accuracies remain **not run / unavailable** because inference is outside Phase 1. The synthetic merged-accuracy test verifies main 2/2=1.0 versus combined 2/3, checks main against the official strict evaluator, and verifies combined E2 claim rate 1/2 with mean distinct category count 0.5. These are fixtures, not baseline estimates. Batch aggregation uses sample counts, not an unweighted mean of batch accuracies.

### Preservation and Phase 2 risks

- Before/after SHA256 inventories match for **all 33 files in 1_DATA plus all 10 files in baseline_data: 43 unchanged files**. Inventories are in the ignored evidence directory. No upstream modifications; bytecode writes remain disabled. `git -C TriDF status --short` is empty. No commit or push.
- A10 proves CSV-level population coverage only. Real-media existence/decoding, GT matching, actual processor prompts, GPU memory and model repeatability still need Phase 2 verification. A9 loader/resolver behavior is proven with synthetic media; actual prompt inspection remains pending.
- Regenerate manifests against the server's actual media root for Phase 2; local A10 config intentionally points at CSV-only `1_DATA/`. Map both batches separately and validate/A1-check before conversion/acceptance. Keep fresh run directories and tag batch inputs explicitly.
- The 67-versus-53 annotation is the only new spec/data discrepancy. It does not alter the agreed batch behavior or acceptance counts.
- No real mapper repeatability, human audit, baseline scores or GPU measurements were produced. Original single-3090 memory/stop conditions and Phase 3 approval requirements remain unchanged.

### Dry-run planner evidence and full amendment pytest output

The following captured planner invocations all used `--dry-run`, exited 0 and only printed official commands. Detection printed 17 commands, Type-A 14, and each other planner one. The printed official inference/mapper/convert/score commands were not executed. The original unit test independently exercises the official converter/scorer on synthetic data. Exact argv, cwd, start/end times and exit codes for all eight planner invocations follow, then the full **untruncated** 39-test pytest output.

```json
[
  {
    "name": "detection",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_detection",
      "--dry-run",
      "--manifest",
      "rd_hallucination/results/amendment1_a10_001",
      "--run",
      "runs/amendment1_B_plan"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.126124+08:00",
    "end": "2026-12-11T22:18:09.202246+08:00",
    "exit_code": 0,
    "official_command_N": 17
  },
  {
    "name": "type_a",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_type_a",
      "--dry-run",
      "--manifest",
      "rd_hallucination/results/amendment1_a10_001",
      "--run",
      "runs/amendment1_A_plan"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.203246+08:00",
    "end": "2026-12-11T22:18:09.281587+08:00",
    "exit_code": 0,
    "official_command_N": 14
  },
  {
    "name": "mapper_main",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_mapper",
      "--dry-run",
      "--batch",
      "main",
      "--input-root",
      "runs/amendment1_B_plan/main/models/Qwen3-VL-8B-Instruct",
      "--output",
      "runs/amendment1_B_plan/mapping"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.281587+08:00",
    "end": "2026-12-11T22:18:09.353036+08:00",
    "exit_code": 0,
    "official_command_N": 1
  },
  {
    "name": "mapper_realvideo",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_mapper",
      "--dry-run",
      "--batch",
      "realvideo",
      "--input-root",
      "runs/amendment1_B_plan/realvideo/models/Qwen3-VL-8B-Instruct",
      "--output",
      "runs/amendment1_B_plan/mapping"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.354038+08:00",
    "end": "2026-12-11T22:18:09.424129+08:00",
    "exit_code": 0,
    "official_command_N": 1
  },
  {
    "name": "convert_main",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.convert",
      "--dry-run",
      "--batch",
      "main",
      "--input-root",
      "runs/amendment1_B_plan/mapping/main",
      "--output",
      "runs/amendment1_B_plan/eval"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.425128+08:00",
    "end": "2026-12-11T22:18:09.500306+08:00",
    "exit_code": 0,
    "official_command_N": 1
  },
  {
    "name": "convert_realvideo",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.convert",
      "--dry-run",
      "--batch",
      "realvideo",
      "--input-root",
      "runs/amendment1_B_plan/mapping/realvideo",
      "--output",
      "runs/amendment1_B_plan/eval"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.501307+08:00",
    "end": "2026-12-11T22:18:09.568801+08:00",
    "exit_code": 0,
    "official_command_N": 1
  },
  {
    "name": "score_main",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.score",
      "--dry-run",
      "--batch",
      "main",
      "--input-root",
      "runs/amendment1_B_plan/eval/main",
      "--gt-root",
      "not_available_GT",
      "--output",
      "rd_hallucination/results/step0/planned_official.csv"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.569806+08:00",
    "end": "2026-12-11T22:18:09.636319+08:00",
    "exit_code": 0,
    "official_command_N": 1
  },
  {
    "name": "accuracy_main",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.pipeline",
      "--dry-run",
      "accuracy",
      "--batch",
      "main",
      "--input-root",
      "runs/amendment1_B_plan/main/models/Qwen3-VL-8B-Instruct",
      "--output",
      "rd_hallucination/results/step0/planned_official_view_accuracy.csv"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-11T22:18:09.638086+08:00",
    "end": "2026-12-11T22:18:09.704722+08:00",
    "exit_code": 0,
    "official_command_N": 1
  }
]
```

```text
============================= test session starts =============================
platform win32 -- Python 3.12.4, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\user\Desktop\2026_CVPDL_final_project
plugins: anyio-4.14.1
collecting ... collected 39 items

rd_hallucination/tests/test_amendment1.py::test_official_video_only_real_and_zero_fake PASSED [  2%]
rd_hallucination/tests/test_amendment1.py::test_dual_collect_manifest_loader_and_a10_metadata PASSED [  5%]
rd_hallucination/tests/test_amendment1.py::test_two_batch_a1_rejects_batch_and_path_swaps PASSED [  7%]
rd_hallucination/tests/test_amendment1.py::test_merged_e2_and_both_accuracy_views PASSED [ 10%]
rd_hallucination/tests/test_amendment1.py::test_two_batch_invalid_detection_counts_wrong PASSED [ 12%]
rd_hallucination/tests/test_amendment1.py::test_tagged_inputs_and_batch_bound_validation PASSED [ 15%]
rd_hallucination/tests/test_amendment1.py::test_batch_aware_repeatability_selection_and_audit PASSED [ 17%]
rd_hallucination/tests/test_amendment1.py::test_batch_planners_separate_outputs_and_type_a PASSED [ 20%]
rd_hallucination/tests/test_amendment1.py::test_batch_cli_merge_metrics_and_a1 PASSED [ 23%]
rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[img_editing-fake_image-real_image] PASSED [ 25%]
rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[vid_generation-fake_mp4-real_mp4] PASSED [ 28%]
rd_hallucination/tests/test_phase1.py::test_manifest_official_loader_identity[img_generation-fake_data-real_data] PASSED [ 30%]
rd_hallucination/tests/test_phase1.py::test_real_val_a1_population PASSED [ 33%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[all-false] PASSED [ 35%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[missing-key] PASSED [ 38%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[error] PASSED   [ 41%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[empty] PASSED   [ 43%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[whitespace] PASSED [ 46%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[empty-dict] PASSED [ 48%]
rd_hallucination/tests/test_phase1.py::test_validator_a3[error-with-complete-map] PASSED [ 51%]
rd_hallucination/tests/test_phase1.py::test_validator_handled_is_specific PASSED [ 53%]
rd_hallucination/tests/test_phase1.py::test_metrics_hand_calculated_macro_empty_misclassification PASSED [ 56%]
rd_hallucination/tests/test_phase1.py::test_metrics_real_misclassified_gt_missing_empty PASSED [ 58%]
rd_hallucination/tests/test_phase1.py::test_a1_equal_counts_are_not_equal_sets PASSED [ 61%]
rd_hallucination/tests/test_phase1.py::test_repeatability_sampling_and_one_cell_change PASSED [ 64%]
rd_hallucination/tests/test_phase1.py::test_truncation_proxy_fake_tokenizer PASSED [ 66%]
rd_hallucination/tests/test_phase1.py::test_audit_blind_and_reveal PASSED [ 69%]
rd_hallucination/tests/test_phase1.py::test_official_converter_and_scorer_synthetic PASSED [ 71%]
rd_hallucination/tests/test_phase1.py::test_pipeline_frozen_flags_and_no_execution PASSED [ 74%]
rd_hallucination/tests/test_phase1.py::test_validation_cli_exit_codes_and_handled PASSED [ 76%]
rd_hallucination/tests/test_phase1.py::test_strict_record_reader_no_silent_drop_or_duplicates PASSED [ 79%]
rd_hallucination/tests/test_phase1.py::test_repeatability_selection_tree_and_cli_filter PASSED [ 82%]
rd_hallucination/tests/test_phase1.py::test_a1_full_identity_pairing PASSED [ 84%]
rd_hallucination/tests/test_phase1.py::test_metrics_uses_only_shared_artifact_columns PASSED [ 87%]
rd_hallucination/tests/test_phase1.py::test_metrics_cli_na_and_per_sample_csv PASSED [ 89%]
rd_hallucination/tests/test_phase1.py::test_manifest_refuses_unstable_or_duplicate_ids[] PASSED [ 92%]
rd_hallucination/tests/test_phase1.py::test_manifest_refuses_unstable_or_duplicate_ids[009] PASSED [ 94%]
rd_hallucination/tests/test_phase1.py::test_e1_e3_differential_official_scoring[A] PASSED [ 97%]
rd_hallucination/tests/test_phase1.py::test_e1_e3_differential_official_scoring[B] PASSED [100%]

============================= 39 passed in 4.98s ==============================
```

Amendment 1 report completed: 2026-12-11T22:21:23.000856+08:00

## Amendment 2

**Verdict: implemented and CPU-verified**, without edits to upstream, baseline_data or source collect CSVs. This section supersedes older mapper commands/cache assumptions in this report; prior sections and logs are preserved as history. Read the frozen `spec_step0_amendment2.md` fully before implementation. The user-authorized change is thinking-disabled local Qwen3-8B mapping with an explicit cache, not a model/decoding/token/frame change.

Mapper configuration for every new result table:

> mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens

### Findings against the actual official source

Verified official checkout commit with `git -C TriDF rev-parse HEAD`: `f041a19c4b292f83233a72b48e3241b4867c7ad7`.

- `TriDF/3_Benchmark/inference/wrappers/qwen.py:406-425` defines `_build_prompt(self, prompt: str) -> str`. Lines 407-410 build messages; lines 415-419 call `apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` without enable_thinking. Lines 420-425 preserve the exception/no-template fallback. The method can be patched in process without touching upstream.
- `qwen.py:442-452` calls that method and sets greedy generation (`do_sample=False`, temperature 0.0). The launcher changes neither generation kwargs nor the 1024-token budget.
- `TriDF/3_Benchmark/inference/runner/eval_hallucination_from_analysis_text.py:405-407,482-484` clears system_hint, user_prefix and generation_overrides per sample. Adding a prefix outside the loop is not the selected solution.
- That runner defines `main()` at line 523, accepts `--cache-dir` at line 344, forwards it to loading kwargs at lines 576-585, constructs the wrapper at 587-592 and dispatches local inference at 594-600. The launcher calls this official main with unchanged argv.
- `TriDF/3_Benchmark/inference/cli/run_detection.py:83` and `run_perception.py:69` default cache to `/project/aimm/benchmark/models`. Planners now require the caller's explicit cache for detection, Type-A and mapper.

The server smoke failure rates and timing in Amendment 2 are supplied historical observations, not measurements from this task. No new real inference was run locally.

### Changes

- Added `mapper_launch.py`. It verifies the live target exists, has the reviewed signature, and matches the SHA256 of the reviewed dedented/normalized method source: `f7c3251f1ba8c4ad4430a4753d3e630136d425349bd666935da2b357721dcbae`. It compiles that verified method in memory with one AST addition, `enable_thinking=False`, to the existing template call. Original messages, template kwargs and fallback branches remain unchanged. No tokenizer object, source file or official runner argv is changed.
- Verification errors print a clear `[FATAL] Thinking-disabled mapper was not started` message and exit 2 before importing/invoking the runner. A missing target, changed signature, changed source, unavailable source or repeated patch is refused. After a successful patch, stdout records the exact mapper configuration and official reference commit; runner main then executes. The original class method is restored when the runner returns or raises.
- Updated `pipeline.py`: both `run_mapper` and `pipeline mapper` print `python -B -m rd_hallucination.mapper_launch`. Added mandatory nonblank `--cache-dir` for detection/Type-A/mapper planning in the Python API and CLI; paths are expanded/resolved before the cwd change and forwarded to the official CLI. Models, seed, greedy settings, token limits, 16 frames, batches and manifests remain unchanged. Planner stdout also identifies the required repo-root PYTHONPATH.
- Added the shared mapper caption in `common.py`. New metric/per-sample CSV/JSON tables include mapper_configuration; agreement reports carry the same description, and audit workbooks display it in Definitions and print headers. Official converter/scorer output formats remain upstream-owned; any manually assembled result tables must show the documented caption. Configuration labels do not establish provenance for arbitrary old files: the README explicitly forbids relabeling/mixing pre-amendment thinking-on smoke outputs with new results.
- Updated `README.md` with the exact launcher/cwd/PYTHONPATH contract, explicit cache examples, source references, new result caption and smoke subset-val A1 command. The source code for check_sets did not need changing: its existing --val option is used with a separate subset CSV, never the full-val CSV for a smoke population.
- Added `tests/test_amendment2.py` (26 tests). Updated cache arguments in the existing two test files while preserving all 39 prior test cases and their behavioral assertions. Added `pytest_amendment2.txt` and `amendment2_test_run_metadata.json`. This Amendment 2 section is appended to the existing report.

All changes are within rd_hallucination. No original file or pre-existing result was deleted; no dependency installation, git staging, commit, push or network operation occurred.

### Exact import/cwd contract and execution verification

For `python -B -m rd_hallucination.mapper_launch`, PYTHONPATH must contain the absolute directory holding both rd_hallucination/ and TriDF/. The server cwd is `<repo>/TriDF/3_Benchmark`. PYTHONPATH must be set before Python starts; after its own import, the launcher adds that checkout's official benchmark root to sys.path, anchored by its own file location. It never changes cwd or argv. The README gives a complete POSIX launch example with explicit absolute input/output/cache paths.

A subprocess test executes the actual `-m rd_hallucination.mapper_launch` entry point from the actual official cwd. It imports the real Qwen3TextWrapper and source-verifies its real method, but replaces the heavy official runner with a fake module and uses a fake tokenizer. It verifies enable_thinking=False, exact forwarded argv, stdout caption/commit and cwd. A separate subprocess verifies missing-target exit 2. No actual runner inference, model construction/loading, download or GPU method is invoked. The tests are integration checks of launch/patch/dispatch, not a GPU smoke rerun.

### Test commands, cwd, timestamps and exit codes

Work start: `2026-12-12T17:15:27.2470446+08:00`. Command cwd: `C:/Users/user/Desktop/2026_CVPDL_final_project`. Python: `C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe` (3.12.4). Preliminary new-test-only run: 26 passed in 16.28s, exit 0. Full final suite: **65 passed in 11.43s**, exit **0** (39 existing + 26 new).

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& 'C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe' -B -m pytest rd_hallucination/tests -q -p no:cacheprovider --basetemp=rd_hallucination/.test_tmp/amendment2_final_001
```

The final command's stdout/stderr were captured through `Tee-Object -FilePath rd_hallucination/pytest_amendment2.txt`; timestamps and exit code were captured immediately. The log was converted to UTF-8 without dropping content. Its full output is reproduced below. A new basetemp was used, cacheprovider was disabled, and bytecode writing was disabled for every upstream import/subprocess. Choose a different new basetemp for a rerun.

| Check | Start (Asia/Taipei) | End | Exit |
| --- | --- | --- | ---: |
| Full pytest | 2026-12-12T17:23:17.9286814+08:00 | 2026-12-12T17:23:30.5248356+08:00 | 0 |

### Planner verification

The following four commands were executed as dry-run planners only. Their exact argv and cwd are included below. No printed inference/mapper command was executed. Detection prints 17 commands (14 main + 3 realvideo), Type-A 14 main commands, and each mapper entry one command. All contain the explicit cache; mapper outputs select the launcher and retain local Qwen/Qwen3-8B, response field, 1024 tokens, image/video modalities and separate batch output roots. Planner logs/metadata are in gitignored `results/amendment2_evidence_001/`.

| Planner | Start | End | Exit | Printed commands |
| --- | --- | --- | ---: | ---: |
| detection | 2026-12-12T17:23:57.265518+08:00 | 2026-12-12T17:23:57.358313+08:00 | 0 | 17 |
| type_a | 2026-12-12T17:23:57.359312+08:00 | 2026-12-12T17:23:57.449907+08:00 | 0 | 14 |
| mapper_entry | 2026-12-12T17:23:57.450957+08:00 | 2026-12-12T17:23:57.544389+08:00 | 0 | 1 |
| pipeline_mapper | 2026-12-12T17:23:57.544389+08:00 | 2026-12-12T17:23:57.623775+08:00 | 0 | 1 |

```json
[
  {
    "name": "detection",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_detection",
      "--manifest",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\rd_hallucination\\results\\amendment1_a10_001",
      "--run",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_B_plan",
      "--cache-dir",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\models\\amendment2_planned_cache",
      "--dry-run"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-12T17:23:57.265518+08:00",
    "end": "2026-12-12T17:23:57.358313+08:00",
    "exit_code": 0,
    "printed_command_N": 17
  },
  {
    "name": "type_a",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_type_a",
      "--manifest",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\rd_hallucination\\results\\amendment1_a10_001",
      "--run",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_A_plan",
      "--cache-dir",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\models\\amendment2_planned_cache",
      "--dry-run"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-12T17:23:57.359312+08:00",
    "end": "2026-12-12T17:23:57.449907+08:00",
    "exit_code": 0,
    "printed_command_N": 14
  },
  {
    "name": "mapper_entry",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.run_mapper",
      "--batch",
      "main",
      "--input-root",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_B_plan\\main\\models\\Qwen3-VL-8B-Instruct",
      "--output",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_B_plan\\mapping",
      "--cache-dir",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\models\\amendment2_planned_cache",
      "--dry-run"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-12T17:23:57.450957+08:00",
    "end": "2026-12-12T17:23:57.544389+08:00",
    "exit_code": 0,
    "printed_command_N": 1
  },
  {
    "name": "pipeline_mapper",
    "command": [
      "C:\\Users\\user\\AppData\\Local\\Programs\\Python\\Python312\\python.exe",
      "-B",
      "-m",
      "rd_hallucination.pipeline",
      "mapper",
      "--batch",
      "realvideo",
      "--input-root",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_B_plan\\realvideo\\models\\Qwen3-VL-8B-Instruct",
      "--output",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\runs\\amendment2_B_plan\\mapping",
      "--cache-dir",
      "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project\\models\\amendment2_planned_cache",
      "--dry-run"
    ],
    "cwd": "C:\\Users\\user\\Desktop\\2026_CVPDL_final_project",
    "start": "2026-12-12T17:23:57.544389+08:00",
    "end": "2026-12-12T17:23:57.623775+08:00",
    "exit_code": 0,
    "printed_command_N": 1
  }
]
```

### Preservation, limitations and risks

- Before/after SHA256 inventories match for **all 165 protected files** under TriDF (excluding its .git internals), baseline_data and 1_DATA, with equal inventories and contents. `git -C TriDF status --short` is empty. The inventories are in the ignored evidence directory. Root git diff --check also passed; no git config, index, history or remote state was changed.
- The exact-source guard is intentionally strict. A different upstream method/signature must be reviewed and re-pinned; it will not silently run with thinking enabled. The logged commit is the reviewed official reference, tied to the verified method; this is not a hash attestation of every runtime dependency.
- The actual installed server tokenizer, CUDA/model execution, checkpoint/cache availability and improved checklist validity/latency have not been tested here. Run a fresh authorized server smoke through the launcher, inspect stdout, validate every mapper output, and use the smoke subset CSV for A1 before accepting scores. An official process exit 0 alone is insufficient.
- Official fallback behavior is deliberately preserved: a missing/throwing template uses the original plain-text fallback. CPU tests prove preservation, not that every tokenizer/version will produce a complete checklist. All 27 keys still require validation.
- Result captions describe the required protocol, not independent proof about arbitrary supplied legacy records. Do not relabel historical thinking-on results. Keep old smoke outputs separate and use fresh output directories.
- No existing frozen model IDs, greedy settings, seeds, token limits, frame count, populations, batching or metric arithmetic changed. Original single-3090 memory constraints and Phase 3 approval requirements remain in force. No GPU work was performed by this task.

### Full final pytest output (untruncated)

```text
.................................................................        [100%]
65 passed in 11.43s
```

Amendment 2 report completed: 2026-12-12T17:25:55.717323+08:00


## Amendment 3

Verdict: implemented and CPU-verified against the frozen `spec_step0_amendment3.md`. This section supersedes earlier statements that all incomplete official maps are invalid or that compare/audit require only complete maps. Existing report sections and evidence are retained as history. No network, model/tokenizer downloads, GPU calls, inference, dependency installation, commit, push, or explicit deletion was performed.

Mapper: Qwen3-8B, greedy, thinking disabled (enable_thinking=False), 1024 tokens.

### Findings and official source references

- Branch verified: `exp/claude/20261211-tridf-rd`. Official checkout commit: `f041a19c4b292f83233a72b48e3241b4867c7ad7` (`git -C TriDF rev-parse HEAD`, exit 0). No project AGENTS.md was found. The supplied baseline policy and task scope were followed.
- Imported, never copied: `TriDF/3_Benchmark/inference/runner/vote_parser_robustness.py:109` (`ARTIFACTS`), `:112-116` (`_normalize_artifact`), `:156-202` (`parse_artifact_map`). The parser drops unknown keys and returns only parsed canonical values. `TriDF/3_Benchmark/inference/convert_mapping_result_to_eval_csv.py:355-364` uses that parser and fills missing taxonomy keys with False. The equivalence check therefore needs neither an upstream edit nor a replacement downstream parser.
- The amendment explicitly supersedes base spec section 4.2's completeness gate. No conflict with existing code or the base spec required stopping an implementation part. Manifests, A1 identity/path checks, mapper configuration, score arithmetic, accuracy populations and official tools remain unchanged.
- Supplied frozen-amendment server observations: positive-only B 7 / A 21; typo-False/Python-literal all-False B 6 / A 10; noncanon-True B 7 / A 6. The latter group is **score-affecting, official behaviour retained**. These counts were not recomputed locally; server outputs and handled lists were not accessed or changed. No new baseline metric values are claimed.

### Changes

- `validate.py`: one exact lenient-parser function (first-to-last brace span, literal evaluation after bare boolean replacement, then only the specified line regex); machine equivalence requires nonempty evidence, no unknown True key, no conflicting canonical values across normalized evidence keys, and equality to official values with missing categories False. Only missing-keys can become valid-equivalent; error, empty and complete-valid classification precedence is preserved. All downstream artifact maps remain official maps.
- Validator CLI exits 0 for valid-equivalent without a handled entry and prints all five status counts, plus redundant count. Rows preserve missing_keys, add non_taxonomy_false_keys and redundant, and retain unchanged batch/task/ID/exact-response-SHA256/resolution acknowledgment binding. A redundant handled entry is accepted without error.
- `metrics.py`: E1/E2/E3 primary rows include valid-equivalent, with `scope=valid_or_equivalent`, per-eligible-subset `valid_equivalent_N` and `handled_excluded_N`. These counts are before GT exclusions; GT unmatched/zero counts remain separate. `grouping` stores the former all/modality/task/batch grouping and `group` its value. `--include-handled-official-parse` retains primary rows and additionally emits `scope=official_parse_all` rows, scoring handled invalid records with the official map and normal subset/GT rules. Sensitivity handled_excluded_N is zero. Unhandled failures still refuse final metrics. Per-sample diagnostics now retain handled status; invalid per-sample scores remain null unless sensitivity is requested. Accuracy rows retain their existing grouping scope, population and values and are emitted once.
- `reliability.py`: valid-equivalent accepted on either side; missing official values default False. Non-valid pairs are recorded under excluded_invalid with both statuses and excluded from overall/per-artifact agreement. N is all matched pairs, N_compared/N_excluded give denominators, and response_identical_N counts raw text equality over all identity/path-checked pairs, including excluded pairs. All-excluded rates are null. Identity/path mismatches still fail.
- `audit.py`: accepts valid, valid-equivalent and hash-bound handled invalid selected records; unhandled invalid records fail before saving. One merged `--handled-list` JSON array is supported. validation_status is appended only to the hidden Mapper reveal sheet; official missing values display False. The blind sheet stays unchanged.
- `README.md`: updated precedence, statuses, evidence, redundant entries, metric scopes/counts/sensitivity flag, compare exclusions/raw-text denominator, and merged audit handled-list usage. Official parser line references are included.

### Existing test changes and new tests

All **65 existing cases** remain; none removed. Exactly two existing assertions were updated:

1. `tests/test_phase1.py::test_validator_a3[missing-key]`: the one-key all-False JSON response now expects valid-equivalent instead of missing-keys.
2. `tests/test_amendment1.py::test_merged_e2_and_both_accuracy_views`: overall-row selection reads grouping for extra metrics and legacy scope for accuracy. Numerical assertions and accuracy expectations are unchanged.

Added **24 cases** in `tests/test_amendment3.py`:

- Seven fixtures: positive-only, typo-False, Python all-False, noncanon-True, conflicting normalized duplicate, error and empty.
- Eight exact lenient-parser fixtures: JSON span, literal conversion, first/last braces, line fallback, empty-dict early return, exact regex, rejected extra syntax, failed-literal fallback.
- Official/lenient value mismatch and classification precedence; equivalence evidence, redundant handling and stale hash; validator CLI exit/status/redundant counts.
- E1/E2/E3 equivalent inclusion, subset-specific exclusions and sensitivity denominators (A and B); metrics CLI JSON/CSV scopes and sensitivity values.
- Compare invalid exclusions/official values/raw response text and unchanged path gate; all-excluded null rates.
- Audit handled-invalid and equivalent success, unhandled/stale rejection, hidden-only status, official False defaults, blind human cells and actual CLI handled-list use.

A conflicting duplicate in these tests is two distinct keys in L normalizing to one taxonomy key (for example Noise and NOISE), as specified by the canonical conflict check. The prescribed dictionary construction itself retains Python's last-value semantics for identical raw keys; no extra raw-text duplicate heuristics were added.

### Verification commands and execution record

Cwd for all commands: `C:/Users/user/Desktop/2026_CVPDL_final_project`.
Python: `C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe`.
First explicitly captured task timestamp: `2026-12-13T01:53:43.1056981+08:00`; initial read-only exploration preceded it and was not separately timed.
One full-suite run was executed. No test-only run, failure, skip or rerun was needed.

Exact PowerShell command (fresh basetemp, bytecode disabled, pytest cache disabled):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$testStart = Get-Date -Format o
& 'C:/Users/user/AppData/Local/Programs/Python/Python312/python.exe' -B -m pytest rd_hallucination/tests -q -p no:cacheprovider --basetemp=rd_hallucination/.test_tmp/amendment3_full_001 2>&1 | Tee-Object -FilePath rd_hallucination/pytest_amendment3_full_001.txt
$testExit = $LASTEXITCODE
$testEnd = Get-Date -Format o
[PSCustomObject]@{cwd=(Get-Location).Path;start=$testStart;end=$testEnd;exit_code=$testExit;command="PYTHONDONTWRITEBYTECODE=1 python -B -m pytest rd_hallucination/tests -q -p no:cacheprovider --basetemp=rd_hallucination/.test_tmp/amendment3_full_001"} | ConvertTo-Json | Set-Content -Encoding UTF8 rd_hallucination/amendment3_full_001_metadata.json
exit $testExit
```

The Tee-Object log was subsequently converted from PowerShell UTF-16 to UTF-8 without dropping output. Metadata is preserved in `amendment3_full_001_metadata.json`.

Full-suite start: `2026-12-13T01:56:55.0799486+08:00`. End: `2026-12-13T01:57:14.8401673+08:00`. Exit code: **0**. Result: **89 passed (65 existing + 24 new)**.

Full pytest output, untruncated:

```text
........................................................................ [ 80%]
.................                                                        [100%]
89 passed in 17.87s
```

Additional read-only verification: `git -C TriDF status --short` (exit 0, clean), `git diff --check` (exit 0). Git emitted a nonfatal permission warning reading the global ignore file; no git configuration was changed. Because rd_hallucination is untracked, git diff does not cover its files; a direct changed-source whitespace/conflict-marker check is also recorded below. A before/after SHA256 inventory checked 322 pre-existing files, including all 292 protected files under TriDF (excluding .git internals), baseline_data and rd_hallucination/results: **zero protected content changes**. No pre-existing inventoried file was deleted. Only the authorized source/test/README changes above and this appended report changed existing package files. Evidence files and test fixtures were created outside results in new paths.

### Risks and limits

- CPU tests use synthetic mapper outputs, GT and workbooks. Actual server record revalidation, metric regeneration, greedy repeatability and human review were not run here. In particular, the amendment's 44 equivalent and 13 noncanonical-True records are supplied observations, not a new acceptance measurement.
- Extra-metric consumers that previously read scope=all/modality/task/batch must now use grouping for E1/E2/E3 and scope for valid_or_equivalent/official_parse_all. Accuracy views keep their prior format.
- Unknown True claims remain dropped under official behaviour. Handled sensitivity and audit reveal expose the official result; neither repairs the mapper response. Workbook checks reopen synthetic files with openpyxl; no native Excel rendering or human judgment occurred. Hidden sheets remain a blinding convenience, not access control.
- The lenient grammar and classification boundary are intentionally frozen. Complete official maps retain valid, and only missing-keys maps are tested for equivalence. Broadening syntax or preserving duplicate raw-key history would require a spec decision.

Amendment 3 report completed: 2026-12-13T02:00:14.774162+08:00.

Final direct source/document check: nine changed/new source, test and README files have no trailing whitespace or merge-conflict markers; report has one Amendment 3 section and includes the exact successful pytest log. Check exit code 0.


## Step 1 P0

Frozen basis: `C:/Users/user/Desktop/CVPDL/final project/specs/spec_step1_method.md`
Section 3 and only the verifier portion of section 1 M1 step 2. Step-0 baseline and amendments
1-3 were consulted. Branch: `exp/claude/20261211-tridf-rd`; official TriDF commit
`f041a19c4b292f83233a72b48e3241b4867c7ad7`. This is CPU implementation and mocked
validation only; no network, GPU inference, weights/tokenizer downloads, commit,
push, or shared-state changes occurred. All pre-existing uncommitted work survives.

### Findings and implemented behaviour

- Recomputed train TF population exactly matches the frozen spec: **8,331**
  artifact questions, yes/no **4,350/3,981**, **1,944** canonical media paths,
  all fake and all locations null. Train group IDs have zero intersection with
  val, test_id and test_ood. Only split identities, never held-out media/answers,
  are inspected for this disjointness check. No discrepancy/contradiction found.
- Seed-42 proportional Hamilton sample: **1,000** questions, **368 image / 632
  video**. All **68** population strata are recorded; **63** receive questions,
  **5** receive zero. Reports include those five as N=0 with undefined metrics
  null. The sample preserves original bank wording for audit, but verifier
  questions consistently use the frozen `Is there ...` wording.
- P0b train eligibility matches step 0: fake plus real with eval_real=1, visual
  tasks only. Population **4,007**, sample **100**: **50 fake / 50 real**,
  **36 image-task / 64 video-task**, **91 main / 9 realvideo**. All 28 task x label
  strata are represented. No detector, mapper, or verifier was run on this machine.
- `verify.py` composes the official Qwen wrapper. Its entire messages,
  chat-template, vision packing, processor/device transfer, payload truncation,
  and text decoding path executes unchanged. The model proxy requests raw
  logits and returns `.sequences` as a Tensor, preserving upstream slicing.
  It returns greedy answer, q, mass, candidate logits, exact IDs, full tokenizer
  inspection decision, prompt/hint, and generate-call count.
- Six case/leading-space variants per yes/no label are inspected without special
  tokens. Unique single-token alternatives are summed. If any variant is not
  single-token, explicit lowercase yes/no sequences (no leading space/EOS)
  are scored by raw conditional logits, with disjoint-prefix validation. This
  fallback costs three generate calls and records sequence-probability semantics.
- `p0.py` supplies train-only selection, claims preparation, and resumable
  exclusive per-question JSON records. Resume binds manifest content, media root,
  official commit and settings; corrupt, foreign or partial files fail closed.
  Missing media fails before model load. Detector empty/error text and unresolved
  mapper failures stop claim preparation. Every official True claim is verified;
  no GT is passed to the verifier prompt or generation.
- `p0_report.py` reports TF accuracy/recall/specificity/invalid rate/AUROC/mass by
  modality and stratum, plus claimed-artifact q distributions/AUROC, real claims,
  counts per sample, validation/GT exclusions, and descriptive deletion and
  sample-macro CHAIR/Cover at 0.3/0.4/0.5/0.6/0.7 plus baseline. Detection is fixed;
  shared-vocabulary and empty/classification penalties follow official scoring.
  No threshold is chosen and no filtered mapper output is written.
- Primary claims scope accepts valid and valid-equivalent. Hash-bound handled
  invalid rows are verified but excluded from primary metrics and counted;
  optional official-parse sensitivity includes them. Zero-claim samples remain
  in denominators. Real images in video tasks use source image preprocessing
  while keeping task-based report grouping, matching amendment 1.
- `p0_timed.py` wraps official server commands, logs command/cwd/start/end/exit,
  complete stdout/stderr and one-second sampled whole-GPU VRAM. Verifier attempts
  additionally log wall time, peak allocated/reserved bytes and actual call counts.
- `STEP1_P0_RUNBOOK.md` contains exact server commands from `~/cvpdl/final`, a
  five-question smoke first, 1,000-question P0a, 100-sample P0b, official step-0
  detector/mapper settings, amendment-3 validation, resume and report commands,
  expected outputs, costs, and stop conditions. It cites official file:line
  provenance. Server execution remains pending.

Mapper configuration for P0b reports: **mapper: Qwen3-8B, greedy, thinking disabled
(enable_thinking=False), 1024 tokens**.

### Local commands and verification evidence

Cwd for all commands: `C:\Users\user\Desktop\2026_CVPDL_final_project`. Local Python:
`C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe` (3.12; new files also parse under Python 3.11 grammar).
All Python invocations use `-B`; pytest additionally has
`PYTHONDONTWRITEBYTECODE=1`, no pytest cache provider, and a fresh basetemp.

Successful selection commands (exit 0, outputs outside results):

```powershell
python -B -m rd_hallucination.p0 select-tf --output rd_hallucination/p0_evidence_001/tf_selection
python -B -m rd_hallucination.p0 select-claims --output rd_hallucination/p0_evidence_001/claim_selection
```

Their manifests/counts are in `p0_evidence_001/`; exact population checks and
sampler counts also run in the tests. No server commands in the runbook were run.

Final exact suite command (environment prefix below uses POSIX notation;
PowerShell equivalent is `$env:PYTHONDONTWRITEBYTECODE='1'`):

```text
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest rd_hallucination/tests -q -p no:cacheprovider --basetemp=rd_hallucination/.test_tmp/p0_full_003
```

Recorded argv uses the absolute Python executable above. Start:
`2026-12-13T21:57:14.486745+08:00`. End: `2026-12-13T21:57:42.843700+08:00`. Exit code: **0**.
Full pytest output, untruncated:

```text
........................................................................ [ 66%]
....................................                                     [100%]
108 passed in 27.23s
```

**89 existing + 19 new = 108 passed.** Existing test files are unchanged. New
coverage includes exact prompt/hint vs official guide/bank; q/mass and extreme
logits; case/space deduplication and multisequence fallback; actual official
image/video preprocessing call parity with mocked model/processor; deterministic
proportional allocation and real-population counts; train membership;
resume skip/binding/corruption checks; toy report arithmetic (ties, null metrics,
invalid text, real/handled/empty/classification penalties); and official-parser
claims preparation, source modality, detector-error rejection.

Two earlier full suites also passed; each new full run followed a substantive
change (error guard, then inclusion of unsampled report strata):

| run | start | end | exit | result |
|---|---|---|---:|---|
| p0_full_001 | 2026-12-13T21:54:54.710612+08:00 | 2026-12-13T21:55:24.636179+08:00 | 0 | 108 passed |
| p0_full_002 | 2026-12-13T21:55:54.453887+08:00 | 2026-12-13T21:56:23.157463+08:00 | 0 | 108 passed |
| p0_full_003 | 2026-12-13T21:57:14.486745+08:00 | 2026-12-13T21:57:42.843700+08:00 | 0 | 108 passed |

Exact commands for the earlier full suites are the final command with
`p0_full_001` / `p0_full_002` as basetemp. Each has its complete stdout and exact
argv/cwd/start/end/exit in `pytest_p0_full_00N.txt` and
`p0_full_00N_metadata.json`. Final evidence:
`pytest_p0_full_003.txt`, `p0_full_003_metadata.json`.

Exploratory focused commands used the same flags with
`rd_hallucination/tests/test_p0.py` and basetemp `p0_focused_001` (exit 1:
13 passed, two test assumptions failed: old fixture tuple shape and expectation
that proportional sampling represents every rare stratum) then `p0_focused_002`
(exit 0: 19 passed). Both assumptions were corrected before full-suite validation;
no existing test was relaxed and no safety check was bypassed.

Read-only checks: `git branch --show-current` reports the requested branch;
`git -C TriDF status --short` is clean; `git diff --check` exits 0. Git emitted a
nonfatal global-ignore permission warning; git settings were not changed. Since
this package is untracked, direct new-source whitespace/conflict-marker checks
and a SHA256 inventory also cover files that git diff cannot see.

### Preservation and limits

Before implementation, SHA256 inventory recorded **430** pre-existing files
(excluding git internals, bytecode and test temp files), including **397** protected
files under TriDF, baseline_data and rd_hallucination/results. Before this report
append: **zero changed, zero deleted**, including every protected file. Only this
append changes a pre-existing file. Evidence: `p0_before_inventory.json`,
`p0_integrity_001.json`; final inventory verification follows this append.

No GPU discrimination metrics, real tokenizer IDs, bf16 inference correctness,
actual remote VRAM/runtime, or repeated-generation reproducibility have been
measured here. Mock parity tests establish reuse of official functions/arguments,
not real-model numeric equivalence. Remote smoke and repeat checks are required.
Raw generation logits add up to roughly 0.3 GiB at 512 tokens/152k vocabulary,
plus working memory; monitor smoke before scaling. The official frame path
truncates the default vision payload to 16; it is not new uniform frame sampling.
The five-item proportional smoke currently contains only yes GT (2 images / 3
videos) and is for execution checks only. Actual balanced accuracy and no
specificity come from the full diagnostic, not this smoke. The runbook provides
cost bounds and a repeat check; no remote cost estimate is presented as measured.

Interpretation remains frozen: **not mentioned does not mean GT no**; real media can contain
actual blur/noise; q scoring is gray-box. Poor balanced accuracy/no specificity
must be reported to the user before any decision to implement M1. No M1 filtering,
Threshold selection, C1/C2, bootstrap, C4 execution, or M2 was implemented.

Final inventory check: `p0_integrity_002.json` confirms only PHASE1_REPORT.md
changed among the 430 pre-existing files, zero deletions and zero protected
changes. New source/runbook whitespace and conflict-marker checks passed.
