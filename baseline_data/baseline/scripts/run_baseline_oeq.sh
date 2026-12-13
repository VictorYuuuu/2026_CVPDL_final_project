#!/bin/bash
# \u53ea\u8dd1\u958b\u653e\u5f0f\u984c\uff08Type-A\u3001Type-B\uff0c\u5716\u7247+\u5f71\u7247\uff09\uff0c\u5df2\u5b8c\u6210\u7684\u6a23\u672c\u6703\u81ea\u52d5\u8df3\u904e
set -e
cd ~/cvpdl_final/TriDF-code
export FORCE_QWENVL_VIDEO_READER=decord
M=Qwen/Qwen3-VL-8B-Instruct
for MOD in image video; do
  TYPEA_OEQ_MODALITY_FILTER=$MOD bash scripts/run_typea_oeq_baseline.sh $M ""
  TYPEB_OEQ_MODALITY_FILTER=$MOD bash scripts/run_typeb_oeq_baseline.sh $M ""
done
echo "\u958b\u653e\u5f0f\u984c\u5168\u90e8\u5b8c\u6210\uff1a$(date)"
