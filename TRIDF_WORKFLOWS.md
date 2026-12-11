# CVPDL Final · TriDF

> 本分支保留既有實驗流程。這裡的 `rd_handoff/` JSONL 是早期影像切分。團隊比較請統一使用 `baseline-data-split` 分支的 `baseline_data/splits/v1/`。本分支的實驗入口目前使用 JSONL，尚未接上團隊 v1 的 CSV。

重現 TriDF Table 3 的 Qwen3-VL-8B-Instruct Type-B OEQ 真偽判斷，使用官方提示、推論與 accuracy evaluator。

## 執行 baseline

官方程式使用 commit `f041a19c4b292f83233a72b48e3241b4867c7ad7`。新工作區先執行以下指令。若已經有 `TriDF/`，從第二行開始。

```powershell
git clone https://github.com/j1anglin/TriDF.git TriDF
git -C TriDF checkout --detach f041a19c4b292f83233a72b48e3241b4867c7ad7
python -m venv .venv
.\.venv\Scripts\python -m pip install -r TriDF/requirements.txt
```

建議在可執行 Qwen3-VL-8B-Instruct 的環境跑推論。PyTorch 和 CUDA 的版本應依實際 GPU 環境安裝。

每位需要下載資料的組員先從 [TriDF Hugging Face](https://huggingface.co/datasets/j1anglin/TriDF) 申請存取。取得權限並登入 HF CLI 後，下面只準備 `img_editing` 供冒煙測試。

```powershell
.\.venv\Scripts\python -m pip install -U huggingface_hub
.\.venv\Scripts\hf auth login
.\.venv\Scripts\hf download j1anglin/TriDF --repo-type dataset --local-dir TriDF --include "1_DATA/img_editing/*" "media_shards/media_shards.json" "tool/download_and_extract_media.py"
Push-Location TriDF
..\.venv\Scripts\python tool/download_and_extract_media.py --manifest-file media_shards/media_shards.json --dataset-root . --shards img_editing
Pop-Location
.\.venv\Scripts\python run_baseline.py --tasks img_editing --max-samples 10 --output runs/smoke
```

推論 JSON 寫入 `runs/smoke/inference/`，逐任務和整體 accuracy 寫入 `runs/smoke/accuracy.csv`。官方 loader 先取假樣本，因此限制 10 筆時可能全是假樣本。冒煙測試只用來檢查流程，已檢視樣本及其同組樣本應放入 validation。每次用新的輸出目錄。

## 對照論文 Table 3

取得官方資料的 `1_DATA` 清單後，用同一支官方解包工具還原對應模態的全部 shards。全影像模式另外需要用資料卡的 `tool/fetch_celebamaskhq_real_data.py` 補齊 `img_face_swapping` 中未隨附的 143 張 CelebAMask-HQ 真圖。補齊影像或影片模態後執行對應指令。

```powershell
.\.venv\Scripts\python run_baseline.py --paper image --output runs/paper-image
.\.venv\Scripts\python run_baseline.py --paper video --output runs/paper-video
```

論文 Type-B accuracy 參考值為影像 **62.07%**、影片 **43.30%**。程式會輸出本機分數與差值，並列出實際納入的樣本數、真樣本數。請檢查官方 loader 是否回報缺檔或缺少 manifest，資料覆蓋完整才可與論文比較。推論沿用官方程式的 greedy decoding、seed 42 與 256 個新 token 上限，影片沿用官方 wrapper 並設定 16 幀上限。這條流程重現 Table 3 的 detection accuracy 欄，Cover、CHAIR、Hal、F0.5 需另跑官方 artifact evaluator。

## 團隊評估約定

1. 固定資料 revision 與樣本清單。以來源媒體、真偽配對為最小切分單位，有身分資訊時將同一身分放同一側。依任務和真假比例做分層，樣本夠時也兼顧生成器。約 30% validation／70% test 可作起點，按實際組數和覆蓋調整。
2. RD 共用同一份 validation 清單、標籤、baseline 設定、官方評分方式及 baseline validation 分數。資料從官方來源取得。保留 test 的樣本與標籤只由評估者管理。資料路徑可能帶有 generator 或 Real_DATA 字樣，推論時只給媒體和問題內容。
3. RD 各交一個 Git commit、執行指令和鎖定的推論設定。每筆預測保留 sample ID 和文字回覆，真偽結論依官方格式採用 `Likely Authentic` 或 `Likely Manipulated`。若有模型訓練，另外準備 training split。
4. 評估者用同一份 test 各跑一次 baseline 與三個凍結版本。先約定以 Type-B accuracy 排名，格式無效或缺預測都算錯。核對預測 ID 是否與 test 清單一一對應，並報告各任務樣本數、真假分開的正確率及相對 baseline 的百分點差。報告中的最佳 RD 是本次保留 test 上分數最高的版本。

如果改動目標包含解釋品質，可在開發前一起約定 Cover、CHAIR、Hal、F0.5 的地位和固定 judge。論文全量 benchmark 的結果應與本組切分的分數分開呈現。

[論文 v3](https://arxiv.org/html/2512.10652v3) · [官方程式](https://github.com/j1anglin/TriDF) · [資料與授權](https://huggingface.co/datasets/j1anglin/TriDF)
