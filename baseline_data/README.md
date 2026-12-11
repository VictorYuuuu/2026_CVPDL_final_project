# Baseline／資料評估：TriDF 資料切分

負責人：吳柏毅

這個資料夾放 TriDF 資料集的**資料切分結果**和產生切分的腳本。所有 RD 請使用 `splits/v1/` 這份切分，baseline 和各 RD 的結果才能互相比較。

> 資料集本體（圖片、影片、音訊）**不放在 repo 裡**。TriDF 和 CelebAMask-HQ 的授權都禁止重新散布，請各自依下方步驟下載。

## 資料夾內容

```
baseline_data/
├── README.md
├── scripts/
│   ├── check_tridf.py      # 檢查資料集是否完整（缺檔、空檔、各任務數量）
│   └── make_splits.py      # 產生資料切分
└── splits/
    └── v1/                 # 目前使用的正式切分（seed=42），請勿修改
        ├── train.csv
        ├── val.csv
        ├── test_id.csv
        ├── test_ood.csv
        ├── samples.csv         # 全部樣本與其所屬 split
        ├── split_summary.csv   # 任務 × generator × split 數量表
        └── split_report.txt    # 切分摘要
```

## 切分結果（v1）

| split | 假樣本 | 評估用真實樣本 | 用途 |
|---|---:|---:|---|
| train | 2684 | 3099 | 訓練 |
| val | 364 | 433 | 調參數、挑 checkpoint |
| test_id | 1113 | 1157 | **主要比較**：baseline 與各 RD 在這裡比 |
| test_ood | 393 | 274 | **泛化測試**：全部是訓練時沒看過的商用模型 |

各任務、各 generator 的詳細數量見 `split_summary.csv`。

## 使用規則（重要）

1. **train、val 才能用來訓練和調整方法。** test_id、test_ood 在最後產出報告數字之前，不能拿來調任何東西（包括 prompt、門檻、挑模型）。
2. **不要修改 `splits/v1/`。** 如果需要不同的切分，用腳本產生 `v2`，並在群組說明。
3. 報告數字時請寫明用的是 `test_id` 還是 `test_ood`。

## CSV 欄位說明

| 欄位 | 說明 |
|---|---|
| `sample_path` | 樣本路徑，格式為 `任務/子資料夾/檔名`，和 `2_GT_Final/*.csv` 的 `sample_path` 相同，可直接對應標註 |
| `task` | 16 個任務之一，例如 `img_face_swapping` |
| `label` | `fake` 或 `real` |
| `generator` | 產生假樣本的模型；真實樣本為 `REAL` |
| `is_commercial` | 1 = 商用模型（ElevenLabs、Gemini、GPT-4o、Veo3、Kling、D-ID）產生的假樣本 |
| `eval_real` | 1 = 列在 `real_collect.csv`、評估時會當作真實樣本的檔案。**真實樣本請只取 `eval_real=1`**；0 是生成時用到的輸入檔，只是為了分組才列出 |
| `group_id` | 所屬組別（見下方切分方式） |
| `split` | `train`、`val`、`test_id`、`test_ood`，或 `test_id+test_ood`（同時屬於兩個測試集的真實樣本） |

讀取範例（Python）：

```python
import pandas as pd

train = pd.read_csv("baseline_data/splits/v1/train.csv")
train_fake = train[train.label == "fake"]
train_real = train[(train.label == "real") & (train.eval_real == 1)]
```

## 切分方式

TriDF 論文本身沒有切分，全部資料都拿來做 zero-shot 測試。我們要訓練模型，所以自己切出 train。原則如下：

1. **以「組」為單位切，避免資料洩漏。** 同一個真實檔案常被多個 generator 拿去產生假樣本（例如一張臉被 3 個 face swap 模型處理）。共用同一個真實檔案的所有樣本會被串成同一組，整組進同一個 split，不會出現「同一張臉一份在 train、一份在 test」的情況。
2. **商用模型全部留作 OOD 測試。** 資料集裡有 6 個商用模型（共 393 個假樣本）。只要一組裡含商用樣本，整組就**完全不進 train/val**：
   - 商用假樣本 → `test_ood`
   - 同組的開源假樣本 → `test_id`
   - 同組的真實樣本 → 同時屬於 `test_id` 和 `test_ood`
3. **其餘組依「任務 × generator」分層**，按 70／10／20 切成 train／val／test_id，固定 `seed=42`。

注意：有商用模型的 8 個任務，因為一部分樣本被移進純測試組，train 的比例會比其他任務低（約 55%，其他任務約 70%）。

## 如何重現

### 1. 下載資料集

```bash
pip install -U huggingface_hub
hf auth login
hf download j1anglin/TriDF --repo-type dataset --local-dir TriDF
cd TriDF
python tool/download_and_extract_media.py --manifest-file media_shards/media_shards.json --dataset-root .
```

需要先在 [Hugging Face 頁面](https://huggingface.co/datasets/j1anglin/TriDF) 同意 EULA。

### 2. 補回 CelebAMask-HQ 的 143 張照片

`img_face_swapping/Real_DATA/` 有 143 張照片因授權沒有附上。從 [CelebAMask-HQ 官方頁面](https://github.com/switchablenorms/CelebAMask-HQ) 下載 `CelebAMask-HQ.zip` 後：

```bash
python tool/fetch_celebamaskhq_real_data.py \
  --data-root /path/to/TriDF/1_DATA \
  --zip /path/to/CelebAMask-HQ.zip \
  --celebamaskhq-dir /path/to/CelebAMask-HQ
```

### 3. 檢查資料並產生切分

```bash
python baseline_data/scripts/check_tridf.py /path/to/TriDF > check_report.txt
python baseline_data/scripts/make_splits.py --tridf /path/to/TriDF --out my_splits
```

用相同的 seed 產生的結果會和 `splits/v1/` 完全一致，可以用來確認資料集版本相同。

腳本只用 Python 標準函式庫，不需要額外安裝套件。
