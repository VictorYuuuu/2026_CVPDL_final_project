#!/bin/bash
# 影片比較（只用 CPU，不佔 GPU）：讀入檢查 → v1.3b 步驟 1（train＋val 對照論文）與選層 → 自動凍結 v1.3c → final（test_id、test_ood 各一次）
# 【預估時間】讀入檢查約 3 分；交叉驗證（3 層選層＋選出層的完整評估）約 20–40 分；final 約 15–25 分；合計約 1 小時。不佔 GPU，限 16 執行緒。
# 影片抽取（extract_av.py）全部結束後才手動啟動一次：tmux new -d -s vid_eval "bash run_video_eval.sh 2>&1 | tee -a results/video_eval.log"
set -u
R=/home/graduate/pengyuang/tridf
PY=$R/venv/bin/python
D=$R/rd_pengyuan; P=$D/protocol; O=$D/results
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p $O; cd $D
echo "[stage] precheck $(date '+%F %T')"
$PY -u precheck_video.py --require-all || { echo "[stage] precheck FAILED rc=$? $(date '+%F %T')"; exit 2; }
sha256sum $R/runs/hidden/vid_bf16/vid_*.npz > $O/video_features.sha256
echo "[stage] cv start $(date '+%F %T')"
$PY -u av_eval.py --modality video --mode cv --out $O/video_cv.json || { echo "[stage] cv FAILED rc=$? $(date '+%F %T')"; exit 1; }
echo "[stage] cv done $(date '+%F %T')"
$PY -u video_gate.py $O/video_cv.json $P; rc=$?
if [ $rc -ne 0 ]; then echo "[stage] gate stop rc=$rc $(date '+%F %T')"; exit $rc; fi
L=$(cat $O/video_selected_layer.txt)
echo "[stage] final start L$L $(date '+%F %T')"
$PY -u av_eval.py --modality video --mode final --layer $L --protocol $P/eval_protocol_v1.3c_note.md --out $O/video_final.json
echo "[stage] final exit=$? $(date '+%F %T')"
