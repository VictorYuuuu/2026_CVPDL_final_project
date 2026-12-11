# TriDF 影像鑑識 · RD 實驗

本分支在 TriDF（CVPR 2026）的影像真假判斷任務上，測試以團隊 v1 訓練的分類器。Qwen3-VL-8B-Instruct 使用 TriDF 官方 Type-B 推論與評分，作為同批影像的 zero-shot 對照。

## 目前使用的方法

沿用柏毅的原始 `v1` 影像切分，使用 1,507 張 train 訓練，並用同一份 201 張 validation 比較版本。每張圖先以凍結的 CLIP ViT-B/32 和 DINOv2-Small 提取整圖特徵，再量測邊緣、梯度週期、RGB 通道一致性與 JPEG 區塊邊界。標準化參數只用 train 擬合，標準化後將像素特徵乘以 6，再與兩組整圖特徵合併。最後使用 RBF SVM（`C=3`、`gamma=scale`）輸出真假判斷。

這版在五任務 validation 答對 **180/201（89.55%）**。目前尚未用這版評估 `test_id` 或 `test_ood`。RD 自行實作的部分是像素特徵量測、特徵融合及分類流程，並沿用團隊切分、預訓練權重和 scikit-learn 的 SVM。

## 完整五任務 validation 結果

沿用吳柏毅的原始 v1 CSV。補齊 `img_face_swapping` 真圖後，使用 1,507 張 train 訓練，並在 201 張 validation 上評估。篩選依團隊的 `eval_real=1` 規則。原圖由公開 ZIP 副本擷取，該副本的大小及檔頭、檔尾抽樣與作者下載來源相符。透過 TriDF 補圖工具還原後，逐張核對了所有 143 張補圖的 SHA-256。

| 方法 | 整體 validation | Face swapping |
|---|---:|---:|
| Qwen3-VL-8B-Instruct | 152/201（75.62%） | 33/53 |
| CLIP | 152/201（75.62%） | 42/53 |
| 四組像素特徵 | 163/201（81.09%） | 49/53 |
| CLIP 與像素分類器等權集成 | 163/201（81.09%） | 44/53 |
| CLIP 與像素特徵合併後共同訓練 | **165/201（82.09%）** | 47/53 |

共同訓練版比 Qwen 多判對 13 張，提升 6.47 個百分點。Qwen 沿用 193 筆可逐圖核對的官方程式預測，另補跑 8 張真圖，最後用 TriDF 評分器重算。RD 和 Qwen 的逐圖預測均對上同一批 201 張，沒有重複或額外的樣本。其他 RD 的逐圖清單仍待核對。`test_id` 的 672 張及 `test_ood` 的 266 張都已通過檔案檢查，本表只比較 validation。分數與核對摘要在 [rd_results](rd_results/)。

## 我實作的部分

- **像素分類器**量測邊緣強度、梯度週期、RGB 通道一致性與 JPEG 8 像素區塊邊界。保留原始像素網格，取中央最多 512×512 像素。四組特徵和各自的對照均使用在 train 擬合的 StandardScaler 與 logistic regression。
- **CLIP 分類器**使用預訓練 CLIP ViT-B/32 的凍結影像特徵，在團隊 train 訓練 logistic regression。集成版將 CLIP 和像素分類器的真假 logit 等權平均，每張圖保留兩路分數。純像素版另輸出各項特徵的個別貢獻。
- **沿用的資源**包括吳柏毅提交的 v1 切分、TriDF 資料與官方 Type-B baseline、OpenAI 公開釋出的預訓練 CLIP，以及 scikit-learn 的分類器實作。

## 開發更新與固定版正式測試

使用相同 1,507 張 train 與 201 張 validation，加上凍結的 DINOv2-Small 特徵，並將 logistic regression 的 `C` 設為 0.1，validation 提升至 **171/201（85.07%）**。同樣特徵在 `C=1` 與 `C=10` 時分別答對 164 與 165 張。這批新版本只評估 validation。

後續在同一批 train 和 validation 比較十個設定。保持 `C=0.1`，將標準化後的像素特徵乘以 4 再和 CLIP、DINOv2 一起訓練，得到 **173/201（86.07%）**。比上一輪多答對 2 張，其中假圖正確數從 85 增至 89，真圖從 86 降至 84。可用上一節的集成指令加上 `--joint-only --dino-grid` 重現，最佳設定記為 `pixel_quadruple`。本輪只使用 train/validation，詳細結果見 `rd_results/rd-dino-grid-val-full.json`。

同一份資料上，固定上述特徵後比較不同分類器。RBF SVM（`C=3`、`gamma=scale`）得到 **178/201（88.56%）**，比 86.07% 版多答對 5 張。小型 MLP 為 175/201（87.06%），向量正規化的 logistic regression 為 174/201（86.57%），收縮 LDA 為 169/201（84.08%）。使用 `--joint-only --compare-classifiers` 重現。這些版本只評估 validation，詳細結果見 `rd_results/rd-classifiers-val-full.json`。

RBF SVM 的十個設定中，標準化像素特徵乘以 6、`C=3`、`gamma=scale` 得到 **180/201（89.55%）**。沿用像素權重 4 時，`C=10` 和影像向量正規化各為 179/201（89.05%）。使用 `--joint-only --svm-grid` 重現，最佳設定記為 `rbf_pixels_6`。本輪只評估 validation，見 `rd_results/rd-svm-grid-val-full.json`。

下表測試的是先前固定的 **82.09% 共同訓練版**。RD 與 Qwen 在每個 split 都逐筆符合原始 v1 的 `task` 和相對路徑。Qwen 在 ID 沿用 639 筆既有預測、補跑 33 筆，OOD 沿用 266 筆既有預測。既有預測的圖片 SHA-256 均與本次所用檔案一致。

| 正式影像切分 | 固定版 RD | Qwen baseline | RD − Qwen |
|---|---:|---:|---:|
| `test_id` | 520/672（77.38%） | 497/672（73.96%） | +3.42 個百分點 |
| `test_ood` | 164/266（61.65%） | 185/266（69.55%） | −7.89 個百分點 |

這兩份測試分開評分。其他 RD 的逐圖清單仍待核對。

## 四任務 validation 初步結果

先前伺服器缺少 face swapping 真圖，這輪比較取柏毅 v1 其餘四任務的 1,089 張 train 與 148 張 validation。以下 Qwen baseline 已在這 148 張影像重新推論。

| 方法 | 答對 | Accuracy |
|---|---:|---:|
| Qwen3-VL-8B-Instruct | 119/148 | 80.41% |
| CLIP | 120/148 | 81.08% |
| 四組像素特徵 | 124/148 | 83.78% |
| CLIP 與像素分類器等權集成 | 126/148 | 85.14% |

集成版在這批 validation 多判對 7 張，提升 4.73 個百分點。結果在 [rd_results](rd_results/)。團隊的完整五任務切分有 1,507 張 train 和 201 張 validation。正式 test_id 和 test_ood 的用途見 [切分說明](baseline_data/README.md)。

## 重跑完整五個影像任務

依團隊 [資料說明](baseline_data/README.md) 下載並解包 TriDF，使用官方補圖腳本還原 CelebAMask-HQ 真圖。下例假設資料在 `TriDF/1_DATA`，且目前的 Python 環境已能執行 PyTorch。程式需要 numpy、Pillow、scikit-learn 和 transformers。第一次執行集成版會取得公開 CLIP 權重。

```bash
python prepare_rd_images.py --split-dir baseline_data/splits/v1 --data-root TriDF/1_DATA --out runs/v1-full-manifests
python run_rd_forensics.py --manifests runs/v1-full-manifests --data-root TriDF/1_DATA --out runs/v1-full-pixels
python run_rd_ensemble.py --manifests runs/v1-full-manifests --data-root TriDF/1_DATA --out runs/v1-full-ensemble
```

資料檢查通過時會產出 1,507 筆 train 與 201 筆 validation。各 RD 輸出目錄內的 `metrics.json` 有整體、真假與各任務 accuracy。逐圖 JSONL 保留預測與分數貢獻。

要重跑 Qwen baseline，先按 [TriDF 官方程式](https://github.com/j1anglin/TriDF) 準備 benchmark、模型環境與本機 Qwen 權重。下例採 Linux shell，假設 benchmark 在 `TriDF/3_Benchmark`，模型權重在 `models/Qwen/Qwen3-VL-8B-Instruct`。

```bash
PYTHONPATH=TriDF/3_Benchmark python run_baseline_validation.py --manifest runs/v1-full-manifests/validation.jsonl --data-root TriDF/1_DATA --out runs/v1-full-baseline
```

Qwen 分數在 `accuracy.csv` 的 `__OVERALL__` 列。比較範圍是 Type-B detection accuracy。

`audit_v1_images.py` 可讀原始 split CSV，列出缺圖，並依 `task`、影像相對路徑比對多份逐圖預測。加入其他 RD 的 JSONL 時，每方各加一次 `--predictions 名稱 路徑`。比對測試集時用 `--compare-split test_id` 或 `--compare-split test_ood`。

## 引用

- [TriDF（CVPR 2026）](https://j1anglin.github.io/TriDF/)
- [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [CelebAMask-HQ 官方資料](https://github.com/switchablenorms/CelebAMask-HQ)
