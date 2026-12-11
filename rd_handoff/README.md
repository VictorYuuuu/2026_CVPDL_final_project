# CVPDL Final · RD 交付資料

> 本分支保留既有實驗流程。這裡的 `rd_handoff/` JSONL 是早期影像切分。團隊比較請統一使用 `baseline-data-split` 分支的 `baseline_data/splits/v1/`。本分支的實驗入口目前使用 JSONL，尚未接上團隊 v1 的 CSV。

研究目標為 TriDF 影像 Type-B OEQ 真偽判斷。三位 RD 共用下列切分與評分規則。

| 檔案 | 樣本數 | 用途 |
|---|---:|---|
| `train.jsonl` | 1,476 | 訓練、微調 |
| `validation.jsonl` | 463 | 選 checkpoint、調整推論設定 |
| `run_baseline.py` | | 官方 Qwen3-VL-8B-Instruct baseline 的執行入口 |
| `score.py` | | 依樣本清單評估預測 |

保留 test 共 460 筆，由評估者在版本凍結後執行。切分依官方清單中的來源圖與真偽關係分組，也合併內容完全相同的檔案。缺少可靠的跨任務身分標註，因此不同影像中的同一身分仍可能跨集合。官方未隨附的 143 張真圖已排除。用於冒煙測試的樣本及同組樣本都在 validation。

## Train 與 validation 的資料分布

切分涵蓋五個影像任務，每個任務在 train 和 validation 都包含真圖及假圖。比較方法時，除了整體 accuracy，也請看各任務和真假各自的 accuracy，方便解讀分布不均的影響。

| 任務 | Train 真圖 | Train 假圖 | Validation 真圖 | Validation 假圖 |
|---|---:|---:|---:|---:|
| `img_editing` | 135 | 176 | 45 | 59 |
| `img_face_swapping` | 128 | 140 | 43 | 47 |
| `img_facial_attribute` | 111 | 204 | 37 | 53 |
| `img_generation` | 102 | 187 | 34 | 62 |
| `img_id_preserving_generation` | 122 | 171 | 41 | 42 |
| **合計** | **598** | **878** | **200** | **263** |

## 取得影像

請用各自的帳號申請 [TriDF 資料存取](https://huggingface.co/datasets/j1anglin/TriDF)。下載並依資料卡指示解開五個 `img_*` 壓縮檔。

每列含 `task`、`sample_id`、`relative_path` 和 `label`。路徑相對於解包後的 `1_DATA/`，例如 `1_DATA/img_editing/omnigen2/0028.png`。標籤為 `real` 或 `fake`。推論時只將影像內容及方法所需的提示交給模型，資料夾名和標籤可能透露答案。

## Baseline 與評分

在交付資料夾中取得官方程式。官方程式提供模型 wrapper、Type-B prompt、推論和答案解析。

```powershell
git clone https://github.com/j1anglin/TriDF.git TriDF
git -C TriDF checkout --detach f041a19c4b292f83233a72b48e3241b4867c7ad7
python -m pip install -r TriDF/requirements.txt
```

評估輸出採 JSONL，每行一筆。保留模型的原始回覆及官方結論格式。

```json
{"task":"img_editing","sample_id":"28","response":"Likely Manipulated"}
```

```powershell
python score.py validation.jsonl predictions.jsonl
```

評分採 Type-B accuracy。缺答或格式無效算錯，重複 ID 或清單之外的 ID 會報錯。腳本列出整體、各任務與各真假標籤的正確率。可搭配 `--official-output` 讀取官方 baseline 的模型輸出目錄，以相同清單評分。完整的官方 baseline 推論耗時較久，可由評估者用已有的逐筆預測重算。

## RD 最終交件

各交一個 Git commit、可重跑的指令、固定的 checkpoint 與推論設定、validation 分數及方法摘要。評估者會用同一份 test 評分 baseline 與三個 RD 版本。
