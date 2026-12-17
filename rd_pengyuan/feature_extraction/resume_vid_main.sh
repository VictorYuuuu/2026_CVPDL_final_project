#!/bin/bash
# 影片抽取崩潰後續跑：同一個抽取工作（extract_av.py 主流程），從 .part.npz 接續，已完成的任務會跳過。
# 【預估時間】依剩餘筆數，約 21–37 s/筆；佔 .112 GPU 0＋1（一份 Qwen3-VL-8B bf16 拆兩張 2080 Ti）。
# 啟動：tmux new -d -s vid_resume "bash ~/tridf/rd_pengyuan/resume_vid_main.sh 2>&1 | tee -a ~/tridf/logs/vid_chain.log"
R=/home/graduate/pengyuang/tridf
PY=$R/venv/bin/python
MM="0:9GiB,1:10GiB"
cd $R/rd_pengyuan
if nvidia-smi -i 0,1 --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "[stage] resume refused: GPU 0/1 busy $(date)"; nvidia-smi -i 0,1 --query-compute-apps=pid,used_memory --format=csv,noheader; exit 9
fi
echo "[stage] main resume $(date) extract_av.py sha256=$(sha256sum extract_av.py | cut -c1-16)"
CUDA_VISIBLE_DEVICES=0,1 $PY -u extract_av.py --modality video --max-memory "$MM" --log-every 25 --save-every 25
echo "[stage] main exit=$? $(date)"
