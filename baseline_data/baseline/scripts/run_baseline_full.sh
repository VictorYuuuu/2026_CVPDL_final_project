#!/bin/bash
# Qwen3-VL-8B \u5168\u90e8\u8cc7\u6599\u63a8\u8ad6\uff08\u5716\u7247 + \u5f71\u7247\uff09\uff0c\u4f9d\u8ad6\u6587\u8a2d\u5b9a
set -e
cd ~/cvpdl_final/TriDF-code
export FORCE_QWENVL_VIDEO_READER=decord
M=Qwen/Qwen3-VL-8B-Instruct

MODALITIES="img vid" bash scripts/run_perception_tf_baseline.sh $M ""
MODALITIES="img vid" bash scripts/run_perception_mc_baseline.sh $M ""
for MOD in image video; do
  TYPEA_OEQ_MODALITY_FILTER=$MOD bash scripts/run_typea_oeq_baseline.sh $M ""
  TYPEB_OEQ_MODALITY_FILTER=$MOD bash scripts/run_typeb_oeq_baseline.sh $M ""
done
echo "\u5168\u90e8\u5b8c\u6210\uff1a$(date)"
