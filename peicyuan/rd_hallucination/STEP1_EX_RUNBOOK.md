# Step 1 EX r3

Implement the frozen `spec_step1_ex.md`, r3 adding only the unbracketed parser
format and its diagnostic rate. The r2 prompts remain frozen. BI/H and TriDF
remain unchanged. No fine-tuning, test split, or scored val run.
CPU preparation ports the own art24 probe and prior from `analysis/region_probe.py`.
This runbook is for the offline server; commands assume the launcher already sets
`CUDA_VISIBLE_DEVICES=2`. Do not substitute physical GPU 2 inside model settings:
the wrapper uses the single visible device, logical GPU 0.

Run stages in order, in the same shell. Do not run writer and mapper concurrently.
Every output directory must be new; stage 2 creates EX with the original frozen
head/scaler/prior. Keep `runs/ex` and `runs/ex_r2` intact; this amendment uses
`runs/ex_r3`. Inference supports
`--resume` with the same arguments and output. Never remove an output to restart.
Record files use exclusive creation; a partially written JSON fails closed and
must be investigated. An inference exception produces an error telemetry record
and stops; a later resume retries the missing successful call. No automatic
prompt edits, retries with changed prompts, or skipped records.

## 1. Tests and server environment (CPU)

```bash
set -euo pipefail
export REPO="$HOME/cvpdl/final/repo"
export H="$HOME/cvpdl/final/runs/h_full"
export BI="$HOME/cvpdl/final/runs/bi"
export EX="$HOME/cvpdl/final/runs/ex_r3"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export GT="$HOME/cvpdl/final/TriDF/2_GT_Final"
export CACHE="$HOME/.cache/huggingface/hub"
export TRAIN="$HOME/cvpdl/final/runs/m3/T/splits/train.csv"
export VAL="$HOME/cvpdl/final/runs/m3/T/splits/val.csv"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
cd "$REPO"
: "${CUDA_VISIBLE_DEVICES:?The launcher must set CUDA_VISIBLE_DEVICES=2}"
test "$CUDA_VISIBLE_DEVICES" = 2
test ! -e "$EX"
test -f "$TRAIN" && test -f "$VAL"
test -f "$BI/train/dry_run/per_image.json"
test -f "$BI/val/per_image.json"
export WRITER_REV="$(cat "$CACHE/models--Qwen--Qwen3-VL-8B-Instruct/refs/main")"
export MAPPER_REV="$(cat "$CACHE/models--Qwen--Qwen3-8B/refs/main")"
CUDA_VISIBLE_DEVICES= python -B -m pytest "$REPO/rd_hallucination/tests" \
  -q -p no:cacheprovider \
  --basetemp="$REPO/rd_hallucination/.test_tmp/ex_server_$(date +%Y%m%d_%H%M%S)"
```

The frozen H membership supplies FIT/DEV/val identities and group_id, and is
already bound by H to the train/val CSVs above. EX uses H's checked feature loader;
it does not repartition the CSVs. A5 inputs are the final per-image exports, not
aggregate reports or raw ICB lists. `bi_analyze.py` writes the DEV export to
`train/dry_run/per_image.json` and the val export to `val/per_image.json`.

## 2. Reuse the frozen region fit (CPU)

```bash
test -f "$HOME/cvpdl/final/runs/ex/region.json"
mkdir "$EX"
cp -p "$HOME/cvpdl/final/runs/ex/region.json" "$EX/region.json"
```

Reuse the original `region.json` byte-for-byte; no refit or tuning is part of r3.
It contains 12 C=0.1 logistic coefficients, the FIT-only scaler and
the artifact/task prior (artifact shrinkage 2, task shrinkage m=5), plus SHA-256
and input provenance. No constant-class replacement is allowed; stop that part
if a region cannot be fit. FIT/evaluation groups must be disjoint. No GPU is used.

## 3. DEV items, hints and prompts (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_region items \
  --h "$H" --gt "$GT" --bi "$BI/train/dry_run/per_image.json" \
  --split DEV --output "$EX"
```

`DEV/items.json` freezes one fake-image/listed-quality-artifact item with nonempty
GT regions. Counts distinguish listed GT-absent, GT-present without regions,
and scorable artifacts. Both hints are recomputed on these exact items with
strict p > .5 and argmax fallback. `DEV/prompts.json` freezes every writer prompt
and the blind mapper template. The items manifest binds the head/scaler/prior
file and prompt file by SHA-256 before generation. Keep the same H/BI/GT inputs:
r3 changes no item selection, head, prior, hints, conditions, prompts, mapper or metrics.

## 4. Smoke writer: five DEV images (GPU)

```bash
python -B -m rd_hallucination.ex_write write \
  --items "$EX/DEV/items.json" --media-root "$MEDIA" --cache "$CACHE" \
  --revision "$WRITER_REV" --conditions W1 W2 W3 W1-gray --limit-images 5 \
  --output "$EX/smoke_writer"
```

The first five DEV image paths in sorted order supply all their scorable items
in every condition. W1-gray uses RGB (128,128,128) at the original image size.
Writer: Qwen3-VL-8B-Instruct, greedy, batch 1, max_new_tokens=256, one artifact per
model call. The exact text after the hint line in every condition is:

> In 2-3 sentences, describe where this artifact is visible and what looks wrong. Describe only what you can see; if you cannot see it, say so.
>
> After the description, write exactly one final line: Regions: [names chosen from: {12 names}]. If you cannot see the artifact, leave the brackets empty.

`{12 names}` expands to the same comma-separated region vocabulary. The two
sentences above are separated by one newline, without a blank line in the prompt.
W1/W1-gray have identical text. W2/W3 differ only in the hint sentence.

## 5. Smoke mapper: fresh process (GPU)

```bash
python -B -m rd_hallucination.ex_write map \
  --items "$EX/DEV/items.json" --writer "$EX/smoke_writer" --cache "$CACHE" \
  --revision "$MAPPER_REV" --conditions W1 W2 W3 W1-gray --limit-images 5 \
  --output "$EX/smoke_mapper"
```

Mapper: Qwen3-8B, greedy, batch 1, 1024 tokens, using the verified
`mapper_launch.install_prompt_patch` with enable_thinking=False. Only prose
after removing Regions lines and the artifact name enter the frozen prompt.
It receives no image, hint, condition or GT. JSON parse failures score empty;
unknown region names are dropped and counted. Explicit [] abstentions are counted
separately from parse failures. R2 Regions parsing is rule-based: use the last
Regions span, at line start or at the end of prose, only if whitespace or a single
final period follows it. Trailing text means failure, scored as empty. All
Regions lines/spans, including earlier and malformed spans, are removed from
mapper prose. `parsed.regions_lines` counts spans; `parsed.conflict` flags multiple
spans whose sets differ. Identical sets (including reordered names/duplicates)
are not conflicts. A malformed span cannot establish set equality and is counted
as a conflict when other spans are present. Conflicts still use the last valid
terminal span for scoring.

R3 additionally accepts an unbracketed list such as `Regions: Background, Object`
only when the marker starts the last nonblank line (indentation is allowed).
Trim each comma-separated name and optionally remove one final period; every
name must exactly match one of the 12 region names. An empty list, any unknown
name, extra text, or an unbracketed list embedded in prose is a parse failure.
Bracketed behavior, including dropping unknown names and explicit [] abstentions,
is unchanged. `parsed.bracketless` is true only for an accepted unbracketed final
answer; conflict comparison uses the parsed sets as before.

## 6. Smoke report (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_analyze smoke-report \
  --items "$EX/DEV/items.json" --writer "$EX/smoke_writer" \
  --mapper "$EX/smoke_mapper" --output "$EX/smoke_report"
```

Read `smoke_report/report.md` for writer/mapper seconds per item and the full DEV
projection. R2 also reports `multiple_regions_rate` (fraction of outputs with
`regions_lines > 1`) and `conflict_rate` by condition, in Markdown and JSON.
Both rates use all writer outputs in the condition as denominator, including
parse failures. Timing excludes process startup, snapshot hashing, model load and IO.
R3 adds `bracketless_rate` in both formats: accepted unbracketed answers divided
by all writer outputs in the condition. Failed unbracketed attempts do not count
as bracketless successes.
No smoke score is used to change prompts. If more than 10% of Regions lines are
unparseable in a condition, stop and log an explicit format amendment before any
prompt change; preserve original frozen outputs and use a new output namespace.
The report flags this condition but never changes prompts or authorizes itself.

## 7. Full DEV writer, four conditions (GPU)

```bash
python -B -m rd_hallucination.ex_write write \
  --items "$EX/DEV/items.json" --media-root "$MEDIA" --cache "$CACHE" \
  --revision "$WRITER_REV" --conditions W1 W2 W3 W1-gray \
  --output "$EX/dev_writer"
```

## 8. Full DEV mapper, fresh process (GPU)

```bash
python -B -m rd_hallucination.ex_write map \
  --items "$EX/DEV/items.json" --writer "$EX/dev_writer" --cache "$CACHE" \
  --revision "$MAPPER_REV" --conditions W1 W2 W3 W1-gray \
  --output "$EX/dev_mapper"
```

Each process freezes its immutable 40-hex model snapshot and SHA-256 hashes of
all snapshot files, source code, items, prompts, selected record keys and relevant
media/source records. Each successful call writes one sealed JSON record with
raw text, parsed regions, prompt, token counts, truncation, seconds, call count
and peak CUDA bytes. Resume rejects changed models, media, code or inputs and
skips completed calls. Snapshot hashing reads the cached weights on CPU; it can
take time. Both snapshots are copied into analysis provenance, not downloaded.

## 9. DEV analysis and mapper audit (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_analyze dev \
  --items "$EX/DEV/items.json" --writer "$EX/dev_writer" \
  --mapper "$EX/dev_mapper" --output "$EX/dev_report"
```

Read `dev_report/report.md` and `report.json`. Jaccard is primary; precision,
recall, predicted/GT cardinalities and all contrasts appear overall and for GT
sizes 1 / 2-5 / 6-12. References: head, prior, all-12. The 2000 group_id bootstrap
draws use multiplicity, paired across every method and contrast, item-level means.
An empty prediction against a nonempty GT scores zero for all three metrics.
Empty strata are NA. Diagnostics include prose/line agreement, hint compliance,
wrong-hint correction (strictly closer to GT), cannot-see phrase rate, explicit
abstention counts, unknown names, parse failures and truncation by condition.
R2 adds `multiple_regions_rate` and `conflict_rate` here with the same definitions
and denominators as the smoke report. The >10% parse-failure gate remains unchanged.
R3 adds `bracketless_rate` here with the same definition and denominator as smoke.

Send `mapper_audit.csv` to the human auditor: 40 fixed-seed outputs, 10 per
condition, including an explicit abstention in each condition where available.
It hides condition and GT and has blank human annotation columns. Keep
`mapper_audit_key.json` separate. If fewer than 10 items per condition exist,
stop the audit/report part and report infeasibility rather than inventing rows.

Claims are conditional on a correct, region-annotated listed artifact. Region
agreement does not establish correctness of the described defect. W2/W3 regions
were given, so agreement can show compliance. W1 > W1-gray supports image-content
sensitivity (possibly anatomy/layout), not defect perception. A useful-localization
claim requires W1 to beat both the prior and all-12. No within-cell AUROC rerun.

## 10. Val selection and items: exactly 12 examples (CPU, after DEV)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_region items \
  --h "$H" --gt "$GT" --bi "$BI/val/per_image.json" \
  --split val --examples 12 --seed 0 --output "$EX"
```

Select from H val fakes that final A5 calls fake, before opening GT or considering
feature availability. Selection shuffles paths within each task with seed 0 and
round-robins tasks (redistributing exhausted strata). The chosen paths are frozen
in `val/items.json`. No GT-present/scorable filter is used for example artifacts.
Missing features in a selected image stop this part; they do not trigger a redraw.
An image with no listed quality artifact still appears on the page without a
writer call. GT is read only afterward to annotate already selected examples.

## 11. Val W1 and W2 examples writer (GPU)

```bash
python -B -m rd_hallucination.ex_write write \
  --items "$EX/val/items.json" --media-root "$MEDIA" --cache "$CACHE" \
  --revision "$WRITER_REV" --conditions W1 W2 --output "$EX/val_writer"
```

## 12. Val examples mapper, fresh process (GPU)

```bash
python -B -m rd_hallucination.ex_write map \
  --items "$EX/val/items.json" --writer "$EX/val_writer" --cache "$CACHE" \
  --revision "$MAPPER_REV" --conditions W1 W2 --output "$EX/val_mapper"
```

## 13. Readable unscored examples page (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_analyze examples \
  --items "$EX/val/items.json" --writer "$EX/val_writer" \
  --mapper "$EX/val_mapper" --media-root "$MEDIA" --output "$EX/val_examples"
```

Open `val_examples/report.md` in a Markdown viewer with access to the image paths.
The page shows all 12 paths, embedded image links, each listed quality artifact,
W1/W2 verbatim text, Regions-line and prose regions, head regions and GT regions
when present. It is marked examples/unscored. No val metrics are computed.

## Local required verification

From this checkout, the prescribed POSIX command is:

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests/test_ex.py -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/ex_r3
```

On Windows PowerShell, set the same three environment variables with `$env:`
and run the identical `python -B -m pytest ...` argument vector. New EX tests use
synthetic CPU fixtures and do not require network or git history. The existing
BI suite includes a `git show` source-equivalence test; it is preserved unchanged
under the new-files-only rule. A checkout without that historical object may
fail that pre-existing test, which must be reported rather than bypassed.

# r4 addendum: W4 / W4-gray on the r3 DEV items (exploratory)

Spec: amendment r4 of `spec_step1_ex.md`. r3 DEV scores were seen, so this is
exploratory and there is one prompt revision only. `runs/ex_r3` is read-only input
and is never written; all output goes to the new `runs/ex_r4`. Same shell setup as
section 1 (same exports, launcher sets `CUDA_VISIBLE_DEVICES=2`), plus:

```bash
export SRC="$HOME/cvpdl/final/runs/ex_r3"
export EX4="$HOME/cvpdl/final/runs/ex_r4"
test -f "$SRC/DEV/items.json" && test -d "$SRC/dev_writer" && test -d "$SRC/dev_mapper"
test ! -e "$EX4"
CUDA_VISIBLE_DEVICES= python -B -m pytest "$REPO/rd_hallucination/tests/test_ex.py" \
  "$REPO/rd_hallucination/tests/test_ex_w4.py" -q -p no:cacheprovider \
  --basetemp="$REPO/rd_hallucination/.test_tmp/ex_r4_server_$(date +%Y%m%d_%H%M%S)"
```

## r4.1 Items and prompts (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_w4 items \
  --source "$SRC/DEV/items.json" --output "$EX4"
```

Writes `$EX4/DEV/items.json` and `prompts.json`: the same 253 rows and item_ids as
the source, binding the source items file by SHA-256, with the new prompts. Both
conditions use the same text. After the unchanged first line (artifact and
definition) it is exactly:

> Check these regions one by one: {prior regions}.
> For each region, write one short sentence that names the region and says what looks wrong there. Describe only what you can see. If a region looks normal, or is not in the image, say so.
> After the description, write exactly one final line: Regions: [only the regions where you can see the artifact, chosen from: {12 names}]. If you cannot see the artifact, leave the brackets empty.

`{prior regions}` are comma-separated (", "), as in W3. W4-gray is the same prompt
on a uniform gray (128,128,128) image of the original size. Writer
`max_new_tokens` is 512 (recorded in the config and used by the engine); the
mapper stays at 1024. Parser r3, mapper prompt, GT and metrics are unchanged.

## r4.2 Smoke: five DEV images (GPU, then CPU)

```bash
python -B -m rd_hallucination.ex_w4 write \
  --items "$EX4/DEV/items.json" --media-root "$MEDIA" --cache "$CACHE" \
  --revision "$WRITER_REV" --conditions W4 W4-gray --limit-images 5 \
  --output "$EX4/smoke_writer"
python -B -m rd_hallucination.ex_w4 map \
  --items "$EX4/DEV/items.json" --writer "$EX4/smoke_writer" --cache "$CACHE" \
  --revision "$MAPPER_REV" --conditions W4 W4-gray --limit-images 5 \
  --output "$EX4/smoke_mapper"
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_w4 smoke-report \
  --items "$EX4/DEV/items.json" --writer "$EX4/smoke_writer" \
  --mapper "$EX4/smoke_mapper" --output "$EX4/smoke_report"
```

Run the writer and mapper as separate processes. `smoke_report/report.json` has
`format_failure_over_10_percent` (any condition above 10% unparseable Regions
lines), plus writer truncation rate (512 tokens, one sentence per region). If it is
true, stop and report; no further prompt iteration is allowed.

## r4.3 Full DEV (GPU, then CPU)

```bash
python -B -m rd_hallucination.ex_w4 write \
  --items "$EX4/DEV/items.json" --media-root "$MEDIA" --cache "$CACHE" \
  --revision "$WRITER_REV" --conditions W4 W4-gray --output "$EX4/dev_writer"
python -B -m rd_hallucination.ex_w4 map \
  --items "$EX4/DEV/items.json" --writer "$EX4/dev_writer" --cache "$CACHE" \
  --revision "$MAPPER_REV" --conditions W4 W4-gray --output "$EX4/dev_mapper"
CUDA_VISIBLE_DEVICES= python -B -m rd_hallucination.ex_w4 dev \
  --items "$EX4/DEV/items.json" --source-items "$SRC/DEV/items.json" \
  --r3-writer "$SRC/dev_writer" --r3-mapper "$SRC/dev_mapper" \
  --writer "$EX4/dev_writer" --mapper "$EX4/dev_mapper" --output "$EX4/dev_report"
```

`dev` stops unless the r3 writer/mapper configs bind (items_file_sha256) to the
source items file, the r4 items bind to the same source file, and the r3 outputs
are the complete four-condition DEV run. `--resume` works as in r3 (same arguments).

## r4.4 Report

`dev_report/report.json` (sealed) and `report.md`: line and prose Jaccard,
precision, recall for W4, W4-gray and r3's W1, W3, prior, all-12, overall and by GT
size 1 / 2-5 / 6-12; contrasts W4 - W3 (primary), W4 - prior, W4 - W4-gray; the same
diagnostics as r3 (hint = prior for W3, W4, W4-gray). Keep-rate diagnostic, for W4
and W4-gray, line and prose, over (item, hinted region) pairs: share of hinted
regions kept, keep rate for hinted regions in GT and not in GT with N, and their
difference. The CI uses the same 2000 group_id draws (seed 0, multiplicity),
pooled over pairs. Only that difference speaks to seeing; Jaccard gains alone are
compliance. A 20-row mapper audit sheet (10 per r4 condition, GT and condition
hidden) and its key are written next to the report. No val run in r4.

Local verification:

```bash
PYTHONPATH=peicyuan PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= python -B -m pytest peicyuan/rd_hallucination/tests/test_ex.py peicyuan/rd_hallucination/tests/test_ex_w4.py -q -p no:cacheprovider --basetemp=peicyuan/rd_hallucination/.test_tmp/ex_r4
```
