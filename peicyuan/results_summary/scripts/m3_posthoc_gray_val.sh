#!/bin/bash
# Post-hoc val run of M3 verifier signals (spec: final project/specs/spec_posthoc_gray_val.md). Commands copied from STEP1_M3_RUNBOOK.md.
# On the server the analysis script below is this repo's scripts/m3_posthoc_gray_val_analyze.py; spec: ../m3/val_posthoc_gray_spec.md
set -euo pipefail
export PATH="$HOME/cvpdl/envs/cvpdl-final/bin:$PATH"
export REPO="$HOME/cvpdl/final/repo"
export MEDIA="$HOME/cvpdl/final/TriDF/1_DATA"
export PYTHONPATH="$REPO:$REPO/TriDF/3_Benchmark"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export V="$HOME/cvpdl/final/runs/m3/V"
P="$V/posthoc_20261220"
GPU="${GPU:-0}"
cd "$REPO"
test ! -e "$P"; mkdir -p "$P"
CUDA_VISIBLE_DEVICES='' python -B -m rd_hallucination.m3_ablate \
  --manifest "$V/claims/manifest.json" --data-root "$MEDIA" \
  --kinds blur gray sham --output "$P/ablations"
for kind in orig blur gray sham; do
  root="$MEDIA"; if [ "$kind" != orig ]; then root="$P/ablations/$kind"; fi
  CUDA_VISIBLE_DEVICES=$GPU python -B -m rd_hallucination.p0 run \
    --manifest "$V/claims/manifest.json" --data-root "$root" \
    --cache-dir "$HOME/.cache/huggingface/hub" --question-variant official \
    --output "$P/verify_$kind"
done
CUDA_VISIBLE_DEVICES='' python -B "$HOME/cvpdl/final/runs/m3/posthoc_gray_val_analyze.py" "$V"
touch "$P.done"
