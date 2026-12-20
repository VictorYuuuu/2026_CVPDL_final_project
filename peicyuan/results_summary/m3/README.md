# M3 (blur-contrast claim filter) + category-prior comparator — 2026-12-14

Frozen spec: `final project/specs/spec_step1_m3.md` (r0+r1+r2; Codex review 2 rounds, session
01a27261-41f4-7251-aa9a-1f39141fd4cd). Code: `m3_ablate.py`, `m3_project.py`, `m3_analyze.py`, `m3_apply.py`,
`m3_compare.py`, `p0.py` (val population + group audit); tests 198 passed on server. Exploratory follow-up on a
reused val population (proposed after M2; category comparator motivated by inspecting val GT statistics in
`../descriptive_20261214/`) — disclosed.

## Phase T (train, 200 images: 103 fake / 97 real, 177 groups, seed 42, image tasks only)
- Selection re-run with the new group-disjointness audit: byte-identical; audit passed.
- Mapper validation 187 valid / 9 valid-equivalent / 4 missing-keys → acknowledged (P0b precedent, not
  repaired): `T/handled_reviewed.json` (3 noncanon-true, 1 pyliteral-true); excluded from primary population.
- 303 claims; verifier (official TF question, q = p_yes/(p_yes+p_no)) on original / blur / gray / sham roots,
  ~4 min each, GPU0. Loader audit: qwen_vl_utils 0.0.14, PIL content sniffing, no EXIF transposition.
- Scored claims (fake, primary, GT): 243 = 106 GT-supported / 137 unsupported; 54 groups represented.

| signal (AUROC for "claim GT-supported") | estimate | group-bootstrap 95% CI |
|---|---|---|
| q_orig (= P0 rule) | 0.540 | [0.469, 0.611] |
| **s_blur = q_orig − q_blur (M3 primary)** | **0.536** | [0.475, 0.596] |
| s_blur − q_orig | −0.004 | [−0.086, +0.090] |
| q_blur | 0.502 | [0.431, 0.575] |
| s_gray | 0.540 | [0.476, 0.606] |
| q_gray (descriptive only) | **0.807** | [0.746, 0.858] |
| q_sham | identical to q_orig (re-encoding has no effect) | |

**Gate: FAILED** ("insufficient evidence under this protocol"): AUROC(s_blur) < 0.65 and not above q_orig.
No M3 val run (no GPU used for Phase V).
Reading: removing high-frequency evidence does not change the verifier's ranking of supported vs unsupported
claims. The strong q_gray AUROC means the verifier's answer on an evidence-free gray image encodes a
*category prior* (which artifact types the GT tends to contain) — the same structure the category comparator
exploits. Per the frozen spec q_gray is descriptive only.

Train policies (R5 population, 99 fake samples; baseline Cover 0.192, CHAIR 0.810, F0.5 0.181):
best feasible M3 τ=−0.35 → CHAIR 0.806 (Δ−0.003 [−0.010, +0.002]); best q_orig policy = keep_all;
**category prior ρ=0.40 → Cover 0.176 (Δ−0.016), CHAIR 0.645, F0.5 0.270** → qualifies for val.
Train category precisions (supported/claimed): Unnatural Texture 43/43, Blurriness 13/13, Anatomical 21/25,
Unrealistic Background 13/21, Color 2/5, Spatial 2/10, Blending 4/25, Shadow 2/29, Lighting 1/37, Noise 0/13,
Reflection 0/7 … (full table `T/analysis/frozen_rule.json`). Rule drops categories with precision < 0.40.

## Phase V (val, 201 images / 84 groups; category branch only; CPU)
Step-0 greedy outputs projected onto the 201 identities (A1 sets_equal true, both runs); Acc unchanged 152/201.

| | step-0 baseline | category prior (ρ=0.40, train-fitted) | Δ (group 95% CI) |
|---|---|---|---|
| R5 Cover (97 fake) | 0.214 | 0.173 | **−0.041 [−0.059, −0.024]** |
| R5 CHAIR | 0.765 | 0.583 | **−0.182 [−0.235, −0.130]** |
| R5 F0.5 | 0.226 | 0.310 | **+0.084 [+0.057, +0.111]** |
| E1 CHAIR (50, predicted fake) | 0.545 | 0.192 | −0.353 [−0.413, −0.291] |
| official macro Cover | 0.227 | 0.188 | |
| official macro CHAIR | 0.756 | 0.583 | |
| official Hal rate | 1.000 | 0.725 | |
| official macro F0.5 | 0.236 | 0.316 | |

**Pre-registered val success: NOT met** — CHAIR CI is below 0, but point ΔCover −0.041 < −0.02 (on train it was
−0.016). F0.5 improves clearly. Interpretation: the filter mostly learns which categories TriDF annotators
label (annotation coverage), not better visual grounding; report as a benchmark-prior baseline that any
grounding method should beat. Compare LBYJ on Qwen3-VL-8B (full TriDF, different mapper): CHAIR −0.05,
Cover −0.07, F0.5 ≈ 0.

## M2 with group bootstrap (recomputed, `../m2_group_bootstrap.py`)
Cover Δ−0.041 [−0.066, −0.018], CHAIR Δ+0.010 [−0.009, +0.030], F0.5 Δ−0.019 [−0.038, +0.000] (97 fake, 68 groups).
(`m3_compare` refuses M2 because M2's aggregate rewrote mapper records, changing the acceptance mask; the
baseline-defined population is used instead.)

## Post-hoc val check of the verifier signals (2026-12-20; descriptive, not gated)
Spec `val_posthoc_gray_spec.md`; scripts `../scripts/m3_posthoc_gray_val.sh`, `../scripts/m3_posthoc_gray_val_analyze.py`
(unchanged `m3_analyze` helpers, no fitting); aggregate report `val_posthoc_gray_report.json`. Val claim population
built on 2026-12-14 (201 images, 349 claims); 279 primary claims scored (121 GT-supported / 158 not), 84 groups.

| AUROC ("claim GT-supported") | val (post-hoc) | train (above) |
|---|---|---|
| q_orig | 0.592 [0.527, 0.660] | 0.540 |
| **q_gray** | **0.816 [0.755, 0.865]** | **0.807 [0.746, 0.858]** |
| s_gray | 0.559 [0.504, 0.625] | 0.540 |
| s_blur | 0.498 [0.419, 0.571] | 0.536 |
| q_gray within one artifact type (5 types with both classes) | 0.42–0.59 | — |

q_sham == q_orig again. q_gray replicates on val, but within a single artifact type it is at chance:
the gray-image answer ranks artifact **types** (category prior), not images.
