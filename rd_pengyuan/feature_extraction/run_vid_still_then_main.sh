#!/bin/bash
# 影片（.112 GPU 0＋1，Qwen3-VL-8B bf16 一份模型拆兩張卡），三段依序執行：
#   1) 官方清單裡 747 張靜態圖（2 幀短片，--only-still）→ runs/hidden/vid_bf16/<task>.still.npz，約 1.7 小時
#   2) 用新版程式重抽 vid_editing 前 3 支，和主流程結果逐位元比對（影片路徑沒變，應完全相同）
#   3) 從 .part.npz 續跑主流程（已完成的任務會跳過），約 12 小時
R=/home/graduate/pengyuang/tridf
PY=$R/venv/bin/python
MM="0:9GiB,1:10GiB"
cd $R/rd_pengyuan
echo "[stage] still start $(date) extract_av.py sha256=$(sha256sum extract_av.py | cut -c1-16)"
CUDA_VISIBLE_DEVICES=0,1 $PY -u extract_av.py --modality video --only-still --check 1 --max-memory "$MM" \
  --log-every 25 --save-every 25
echo "[stage] still exit=$? $(date)"
CUDA_VISIBLE_DEVICES=0,1 $PY -u extract_av.py --modality video --tasks vid_editing --limit 3 --tag vid_bf16_recheck \
  --max-memory "$MM" --log-every 1
echo "[stage] recheck exit=$? $(date)"
$PY cmp_recheck.py $R/runs/hidden/vid_bf16_recheck/vid_editing.limit3.npz $R/runs/hidden/vid_bf16/vid_editing.npz
echo "[stage] main resume $(date) extract_av.py sha256=$(sha256sum extract_av.py | cut -c1-16)"
CUDA_VISIBLE_DEVICES=0,1 $PY -u extract_av.py --modality video --max-memory "$MM" --log-every 25 --save-every 25
echo "[stage] main exit=$? $(date)"
