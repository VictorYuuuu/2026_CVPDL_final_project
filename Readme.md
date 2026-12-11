# RD 實驗結果 · TriDF 影像鑑識

在團隊 v1 validation 的四項共同影像任務上，RD 特徵融合答對 **124/148（83.78%）**，本機留存的 Qwen3-VL-8B-Instruct Type-B baseline 快取答對 **119/148（80.41%）**。整體多答對 5 張，提升 **3.38 個百分點**，差值由原始筆數計算。

## 與團隊 baseline 的對照

沿用吳柏毅在 `baseline-data-split` 的 v1 切分（commit `9b264a8`、seed 42）。選四個共同影像任務，並依團隊規則只納入 `eval_real=1` 的真圖。這四項對應 1,089 筆 train 和 148 筆 validation（66 真、82 假）。這份比較的 baseline 分數來自本機快取評分紀錄，團隊分支提供的是切分與檢查腳本。

| Validation 任務 | Qwen baseline | RD 融合 | 差值（百分點） |
|---|---:|---:|---:|
| `img_editing` | 23/31 | 24/31 | +3.23 |
| `img_facial_attribute` | 32/45 | 34/45 | +4.44 |
| `img_generation` | 34/38 | 35/38 | +2.63 |
| `img_id_preserving_generation` | 30/34 | 31/34 | +2.94 |
| **整體** | **119/148** | **124/148** | **+3.38** |

這次比較範圍為四項 validation。完整 v1 影像 validation 另有 53 張 `img_face_swapping`，這份結果也未涵蓋團隊的 `test_id` 或 `test_ood`。留存的 baseline 摘要只足以核對各任務筆數與正確數，無法在本機逐筆核對兩邊的樣本 ID 或做配對顯著性檢定。

## 我改了什麼

Qwen baseline 用 Type-B 提示產生真偽判斷。我的 RD 方法直接分析影像像素，將邊緣、週期性、色彩與 JPEG 區塊四組鑑識特徵接在一起，再用 train 上訓練的 logistic regression 預測真假。

| 特徵／參數 | 實驗設定 |
|---|---|
| 取樣 | 保留原始像素格點，取中心最多 512×512，RGB 縮放至 0–1 |
| 邊緣 | 水平、垂直平均梯度和第 95 百分位，強邊緣門檻 0.10 |
| 週期性 | 梯度剖面自相關，lag 為 2、3、4、6、8、16 |
| 色彩 | RGB 通道對的梯度方向相似度及絕對差 |
| JPEG | 8 像素區塊邊界的梯度比，以及 8 個相位的梯度差異 |
| 分類 | `StandardScaler` 只在 train 擬合，`LogisticRegression(max_iter=1000, random_state=42)`，`C=1.0`（預設），使用預設分類決策 |

單組特徵答對 93/148（邊緣）、95/148（週期性）、94/148（色彩）、112/148（JPEG）。融合比最佳單組 JPEG 多答對 12 張，增加 8.11 個百分點。融合的真圖正確率為 55/66，假圖為 69/82。輸出也會保留每張影像各特徵對假圖 logit 的貢獻，便於檢查模型判斷依據。

## 操作方式

從團隊 `baseline-data-split` 的 `9b264a8` 取得 `baseline_data/splits/v1`，並按團隊 README 準備 TriDF 媒體。下面以團隊切分目錄可從目前分支存取、媒體在 `TriDF/1_DATA` 為例。請使用新的輸出目錄。

```powershell
python -m pip install numpy pillow scikit-learn
python prepare_rd_images.py --split-dir baseline_data/splits/v1 --data-root TriDF/1_DATA --out runs/rd-v1-four-manifests --tasks img_editing img_facial_attribute img_generation img_id_preserving_generation
python run_rd_forensics.py --manifests runs/rd-v1-four-manifests --data-root TriDF/1_DATA --out runs/rd-v1-four
```

第一步只讀 v1 的 `train.csv`、`val.csv`，檢查媒體並產生 RD 所需的 JSONL。第二步會輸出各組特徵和融合的預測，以及 `metrics.json`。以上是依原始程式與團隊切分整理的重跑指令。留存的兩份摘要在 `rd_results/`。
