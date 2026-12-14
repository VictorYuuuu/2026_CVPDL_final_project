# M2 (multi-sample self-consistency) — val images, 2026-12-14

Population: TriDF split v1 val, image tasks only, 201 samples (102 fake + 99 real), same population as the
step-0 greedy baseline image column. Detector Qwen3-VL-8B-Instruct, Type-B prompt, 256 tokens; mapper Qwen3-8B
greedy, thinking off (step-0 settings).
Sampling: N=3, do_sample=True, T=0.7, top_p=0.9, top_k=20 (explicit; equals model default), seeds 1000/2000/3000.
Aggregation: majority verdict (invalid excluded, ties incl. 0-0 -> fake); artifacts voted only by samples with
verdict fake and valid mapper; keep >= k. **k=2 fixed in advance, not tuned. Train feasibility check skipped
(deadline; user decision 2026-12-14).**

Run: server `~/cvpdl/final/runs/m2_img/val_img_001/` (script `val_img_001.sh`, 02:23–03:51, GPU0/1/2 in parallel,
all EXIT 0). Smoke `smoke_001/` (5 images, N=2) passed before launch. Code reviewed by Codex in 2 rounds
(`final project/codex/step1/m2_review/NEGOTIATION_LOG.md`), fixes F1–F4, 161 tests passed on laptop and server.

Gates: A1 sets_equal true (201), mapper validation 201 valid, missing_records [], invalid votes 0.

## Main result (official cal_score, fake images; `val_img_001/agg_k2/eval/B_official.csv`)

| | step-0 greedy | M2 k=2 |
|---|---|---|
| Acc (eval_accuracy strict, 201) | 0.756 | 0.756 |
| macro Cover | 0.227 | 0.174 |
| macro CHAIR | 0.756 | 0.772 |
| macro F0.5 | 0.236 | 0.209 |

## Paired comparison vs step-0 (`m2_compare.py`, paired bootstrap 10,000, per-sample rows of `B_extra`)

Rows: (task, sample_path) matched, 201/201. Cover/CHAIR/F0.5 over fake rows with metric present in both runs.

| run | Acc all | Acc real | Acc fake | Cover fake | CHAIR fake | F0.5 fake |
|---|---|---|---|---|---|---|
| M2 k=2 (main) | 0.756→0.756 Δ0 [−.015,+.015] | 0.980→0.970 | 0.539→0.549 | 0.214→0.173 **Δ−.041 [−.065,−.019]** | 0.765→0.776 Δ+.010 [−.009,+.030] | 0.226→0.207 Δ−.019 [−.038,.000] |

Transitions: fake wrong→ok 1, real ok→wrong 1; all other 199 unchanged.

## Descriptive diagnostics (NOT used to choose anything; k stays 2)

| run | Acc all | Acc fake | Cover fake | CHAIR fake | F0.5 fake |
|---|---|---|---|---|---|
| single sample s0 | 0.731 | 0.471 | Δ−.037 [−.067,−.010] | Δ+.033 [−.002,+.067] | Δ−.036 |
| single sample s1 | 0.756 | 0.549 | Δ−.033 [−.055,−.010] | Δ+.007 | Δ−.014 |
| single sample s2 | 0.761 | 0.569 | Δ−.007 [−.037,+.023] | Δ−.007 | Δ+.002 |
| aggregate k=1 (union) | 0.756 | 0.549 | Δ+.027 [+.004,+.052] | Δ+.012 [−.015,+.036] | Δ−.005 |
| aggregate k=3 (unanimous) | 0.756 | 0.549 | Δ−.098 [−.132,−.067] | Δ+.025 [−.015,+.066] | Δ−.053 |

(Single-sample rows exclude each run's 3 missing-keys mapper records: `analysis/handled_s*.json`, not repaired.)

Diversity (`report.txt`): verdict disagreement 7.0% of records; mean pairwise artifact Jaccard 0.644 (56 records
with >=2 eligible samples); 9 mapper-excluded samples out of 169 fake-verdict samples.

**Vote count vs GT** (`vote_vs_gt.json`; fake samples with GT artifacts and all 3 samples eligible):
111 claimed artifacts in GT, 164 not in GT. AUROC of vote count = **0.575**.
Precision by votes: 1/3 → 0.361 (26/72), 2/3 → 0.277 (18/65), 3/3 → 0.486 (67/138).

## Reading

1. Sampling itself costs a little per run (single sampled runs: Cover −0.007…−0.037 vs greedy).
2. Raising the agreement threshold removes correct and hallucinated claims at similar rates: Cover falls
   monotonically (k=1 +0.027, k=2 −0.041, k=3 −0.098) while CHAIR does not fall (all Δ ≥ 0).
3. Agreement across samples barely separates correct from hallucinated claims (AUROC 0.575), the same
   level as P0 self-verification (AUROC 0.58–0.62). Hallucinated artifacts are *self-consistent*:
   71 claims repeated in 3/3 samples are not in GT.
4. Verdicts are stable under sampling (7% disagreement), so majority voting cannot move accuracy.

Conclusion: M2 is a negative result on val images. Together with P0, intrinsic signals of the same model
(verification answers, cross-sample agreement) do not identify its hallucinated artifacts.

Limitations: N=3 only; one temperature; images only; k untuned; train feasibility skipped; bootstrap over
samples only (not over seeds).
