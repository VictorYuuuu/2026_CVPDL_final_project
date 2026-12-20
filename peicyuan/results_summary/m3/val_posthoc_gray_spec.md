# Post-hoc: M3 verifier signals on val (gray / blur / orig / sham)

Date: 2026-12-20. Requested by the team member after the report draft.
Reason: the report (Sec. III-D) states gray-image AUROC 0.81 from train only; reviewers may ask why no val.

Status: POST-HOC, DESCRIPTIVE. The M3 train gate failed on 2026-12-14, so under the frozen M3 spec
this val run was not planned. Nothing is selected, tuned or gated on these numbers. Report next to train
as "post-hoc check on validation".

Population: existing val claims `~/cvpdl/final/runs/m3/V/claims` (201 val images, 349 claims; built
2026-12-14 for the category branch). No new detection/mapper inference.

Run (unchanged package code, frozen P0 settings): `m3_ablate --kinds blur gray sham`, then
`p0 run` x {orig, blur, gray, sham} on one free GPU, output under `V/posthoc_20261220/`.

Analysis: `join_runs` + `groups_for` + `auc_report` from `rd_hallucination.m3_analyze` (same functions as the
train report), group bootstrap 2000, groups from `V/images.csv`. No policy fitting (m3_analyze.analyze refuses
non-train, by design; we do not call it).

Reading fixed now: report AUROC of q_orig, s_blur, q_blur, q_gray, s_gray with group CIs, pooled and as
auc_report gives them. The report sentence changes only if val q_gray differs from 0.81 enough to alter
"predicts hallucination" (we will state the val value whatever it is).
