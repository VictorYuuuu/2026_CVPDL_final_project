# FROZEN 2026-12-16 (Codex round 1 APPROVE-with-changes, session 01a27aab-d058-7bd0-9d9a-c1c1e102e2ed; all 5 findings adopted in r1; r1 overrides r0).

# Step 1 EXT: one-shot test_id run of the W4 text explanations — DRAFT r0

Author: Claude (slides session), 2026-12-16 ~01:15. User: "這個session 先跑吧". Report due 2026-12-16.
Purpose: the explanation step has DEV-only, exploratory numbers. Run the FROZEN final pipeline once on image test_id and report whatever comes out.
This is a confirmatory repeat of two DEV findings, not a search for a better score. Nothing is tuned; no second run whatever the result.

## Already seen before this spec (disclosure)
Teammate's published test_id aggregates; from his score file: accuracy 604/672, 321 fakes + real images called fake, 1,709 listed items (1,657 on fakes,
52 on reals). NOT seen: any GT region, any GT artifact agreement per item computed by us, any generated text on test.

## Pipeline (decided by the user 2026-12-15, unchanged)
1. Verdict + artifact list: teammate's own output, `image_final_A_test_id_scores.npz` at commit b41e5f7. fake iff S_MQT > 0; listed iff C_ICB > 0.
   Artifact column order from `results/image_final.json` (route A `artifacts`); abort if it does not equal our IMAGE_ARTIFACTS as a set, and map BY NAME.
2. Region hint: no-image region prior ONLY (planned fallback: test hidden states were not provided, so the region head / merged version is not run).
   Same recipe as ex_region.fit_arrays' prior (shrink 2 to artifact, 5 to task; p > .5, argmax fallback), counts from ALL image fakes in split v1
   train.csv (DEV put back, as planned). val and test rows never enter it. Assert train/test group_id disjoint.
3. Writer: Qwen3-VL-8B, prompt W4 verbatim via ex_w4.w4_prompt, greedy, seed 42, 512 tokens, batch 1. Condition W4 only. No gray, W1, W2, W3 on test.
4. Mapper: Qwen3-8B, existing blind prose mapper, unchanged.
Same pinned model revisions, same ex_w4/ex_write/ex_region code (sha256 equal laptop/server) as runs/ex_r4.

## Items
Every (image, listed artifact) with verdict fake, test_id images, fakes AND reals (1,709 expected; abort if different). GT status via
ex_region.gt_regions: scorable / no_region / absent. Images with label real: status `real_image`, GT never consulted. Prompts contain no GT.

## Metrics (group_id bootstrap, 2000 draws, seed 0, shared draws; existing functions)
claim = nonempty parsed final Regions line (as in DEV absent test).
- E1 (primary): on fakes, claim rate for GT-absent vs GT-present (scorable + no_region), difference present - absent with 95% CI; also the
  difference standardized to the absent items' artifact x task mix (cells with both), as in analysis/absent_score.py.
  Reading fixed now: the text is called usable as verification only if the CI of the MATCHED difference is above 0 AND matched difference >= .20.
  If the CI is above 0 but smaller than .20: "weak signal, not usable as evidence". If CI includes 0: "no clear discrimination".
- E2 (primary): on scorable items, Jaccard to GT regions for line and prose; references prior and all-12; contrasts W4 - prior.
  Reading fixed now: agreement shows compliance with the hint, never correctness of the described defect.
- Secondary: claim rate on real images called fake (N=52 expected); keep rate of hinted regions in GT / not in GT and difference;
  share of listed items on fakes present in GT; parse failures, truncation, conflicts; E1 excluding parse failures; per-artifact and per-task counts.
DEV numbers are shown next to test numbers as context, no test between them.

## Failure rules
No smoke on test. Format was gated on DEV with the same code. If W4 line parse failure > 10%, report "failed format", still report, do not rerun.
Crash: `--resume` with identical config only. Scoring bugs may be fixed with the generated records frozen, each fix logged.
No generated text is read by Claude before scoring finishes. Afterwards, show examples only by a fixed-seed draw (seed 0: 4 absent, 4 scorable, 2 real_image).

## Compute
One free GPU (0 or 2), launched with nohup setsid, about 1,709 x 3.1-3.5 s writer + 0.6 s mapper: 1.8-2 h.
Output runs/ex_test_id (new). Per-item outputs stay on the server and the laptop backup, not on GitHub.

## Implementation
Two new scripts only, in `final project/analysis/`: `ext_build.py` (builds the r4-schema bundle split='test_id' that ex_w4.load_w4_bundle accepts) and
`ext_score.py` (reuses ex_analyze / ex_w4 / absent_score logic), plus `ext_selftest.py` (CPU, synthetic). No edits to the package.
Out of scope: test_ood, video, prompt changes, region head.

---
# r1 (Claude, adopts Codex findings 1-5; written before any test GT was read or any test text generated)
R1.1 E1 wording. Let D = matched present - absent claim difference. Outcomes, fixed now:
 (a) CI of D above 0 and D >= .20: "meets the prespecified empirical discrimination threshold"; (b) CI above 0, D < .20: "weak signal";
 (c) CI includes 0: "no clear discrimination shown" (NOT proof of none); (d) CI wholly below 0: "reversed"; (e) interval unavailable or support
 insufficient: "descriptive only". Both absolute claim rates are always reported next to it. No outcome says a described defect is correct.
R1.2 Sufficient support for (a)-(d): >= 30 absent items on fakes, in >= 10 groups, in cells shared with present items, and >= 90% valid bootstrap
 draws. Otherwise (e). Report absent/present item and group counts, shared-cell counts and valid draws.
R1.3 E2 and keep rates use scorable items only. no_region and real_image are never treated as negative region annotation.
R1.4 Prior. Every image fake in train.csv is inspected; only its SCORABLE (image, artifact) pairs enter Y (absent / no_region never become zero rows).
 pa = (sum Y[artifact] + 2*mean Y)/(n_artifact+2); p = (sum Y[artifact, task] + 5*pa)/(n_cell+5); then ex_region.select_regions. Train fakes without a GT row: abort.
R1.5 Bundle carries both W4 and W4-gray prompt entries (loader contract, PROFILE unchanged), but writer and mapper get `--conditions W4` explicitly.
R1.6 Build records sha256 of npz, image_final.json, train.csv, test_id.csv, each GT csv, and its own code; canonical() on every path; test items must be in
 test_id.csv with matching label and eval set; train and test_id group_ids disjoint over all image rows. Item selection and hints never read test GT;
 GT is attached only after both are fixed.
R1.7 Resume continues intact records. An unreadable record file from a crash may be moved aside (logged) so that only it is regenerated.

## r1.1 (2026-12-16, implementation fix before any generation; no test GT read)
First launch stopped while reading test_id.csv: 162 real image rows carry split = "test_id+test_ood" (documented in baseline_data/README.md). ext_build.py now
accepts a row if the wanted split is one of the '+'-separated values; the self-test fixture covers it. Selection, hints, prompts and metrics unchanged.
