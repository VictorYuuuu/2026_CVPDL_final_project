# TriDF 影像真偽偵測 · RD 方法

使用柏毅的原始 v1 影像切分，以 1,507 張 train 訓練，並在 201 張 validation 上比較方法。評估涵蓋五個影像任務。 [團隊資料切分](baseline_data/README.md)

1. 用凍結的 CLIP ViT-B/32 與 DINOv2-Small 提取整圖特徵。
2. 從原始像素網格量測邊緣、梯度週期、RGB 通道一致性與 JPEG 區塊邊界。
3. 只用 train 擬合標準化參數。將標準化後的像素特徵乘以 5，再與兩組整圖特徵合併，使用 RBF SVM（C = 6、gamma = scale）判斷真假。

**五任務 validation accuracy 為 90.05%（181/201）。** 以此設定固定模型後，依柏毅的原始 v1 清單分開評估兩個正式測試集。

| 測試集 | RD RBF SVM | Qwen3-VL-8B baseline | RD 提升 |
|---|---:|---:|---:|
| test_id | 84.08%（565/672） | 73.96%（497/672） | 10.12 個百分點 |
| test_ood | 77.07%（205/266） | 69.55%（185/266） | 7.52 個百分點 |

兩份測試均逐筆核對。RD 與 Qwen 的圖片路徑都等於 v1 清單，且既有 Qwen 預測的影像 SHA-256 和本次檔案一致。

自行實作的部分包括像素特徵量測、特徵融合及分類流程。使用團隊切分、公開的預訓練 CLIP 與 DINOv2 權重，以及 scikit-learn 的 SVM 實作。

## 固定版瑕疵解釋與正式測試

真假判斷沿用上述固定 RBF SVM。解釋部分按影像任務與瑕疵類別，用 v1 train 的正負瑕疵標籤訓練以像素特徵為輸入的 logistic regression（C=0.1）。判為假圖時，保留 Qwen 提到且逐類機率至少 0.25 的瑕疵，或補充機率至少 0.8 的類別。判為真圖時輸出空瑕疵清單。此方案在 validation 選定後，同一設定用於 ID 與 OOD。Qwen3-4B-Instruct-2507 用同一份 TriDF prompt 映射 Qwen 文字；兩方用 TriDF 的 Type-B 評分器。

| Split | 方法 | Accuracy ↑ | Cover ↑ | CHAIR ↓ | Hal ↓ | F₀.₅ ↑ | 未獲標註支持的瑕疵數／圖 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| test_id | RD | 84.08% | 71.05% | 23.74% | 45.13% | 74.50% | 0.50 |
| test_id | zero-shot Qwen | 73.96% | 18.81% | 76.68% | 98.33% | 21.33% | 1.80 |
| test_ood | RD | 77.07% | 49.23% | 57.72% | 94.30% | 42.30% | 2.11 |
| test_ood | zero-shot Qwen | 69.55% | 22.28% | 76.87% | 98.10% | 22.27% | 1.58 |

Accuracy 在 ID 672 張與 OOD 266 張上計算。解釋指標依官方評分器，只計入有正向瑕疵標註的圖，ID 359 張、OOD 158 張。OOD 共有 162 張有標註，其中 4 張無正向瑕疵。模型用任務標識選擇瑕疵分類器，瑕疵輸出為逐圖類別清單。validation 上只用 train 的任務瑕疵頻率作為解釋先驗時，F₀.₅ 為 82.78%，而影像分類器版為 82.85%，因此兩者差值不能單憑此 validation 結果視為明確的影像特徵收益。

## 重現

準備與資料切分說明相符的 TriDF 媒體和 2_GT_Final，安裝 PyTorch、numpy、Pillow、scikit-learn 和 transformers，並將官方 TriDF 的 3_Benchmark 加到 PYTHONPATH。以下為 Linux 範例。模型目錄須依本機配置調整。第一次執行 RD 偵測時需要公開 CLIP 和 DINOv2 權重。

~~~bash
export PYTHONPATH="$PWD/TriDF/3_Benchmark"
DATA=TriDF/1_DATA
GT=2_GT_Final
MAPPER=models/Qwen/Qwen3-4B-Instruct-2507
python evaluate_v1_tests.py --split-dir baseline_data/splits/v1 --data-root "$DATA" --manifests runs/v1-tests
python run_rd_ensemble.py --joint-only --frozen-rbf --manifests runs/v1-tests --data-root "$DATA" --out runs/rd-v1-tests
python evaluate_v1_tests.py --manifests runs/v1-tests --predictions runs/rd-v1-tests/rbf_pixels_5_c6.jsonl

for split in test_id test_ood; do
  if [ "$split" = test_id ]; then n=672; gt=359; pos=359
  else n=266; gt=162; pos=158
  fi
  python run_baseline_validation.py --manifest "runs/v1-tests/$split.jsonl" --data-root "$DATA" --out "runs/qwen-$split" || exit 1
  mapping="runs/map-$split"
  args=(--manifest "runs/v1-tests/$split.jsonl" --rd "runs/rd-v1-tests/$split.jsonl"
        --baseline "runs/qwen-$split/predictions" --mapper "$MAPPER" --gt "$GT"
        --expected-size "$n" --annotated-only)
  if ! python evaluate_rd_explanations.py "${args[@]}" --out "$mapping"; then
    python evaluate_rd_explanations.py "${args[@]}" --out "$mapping-retry" --reuse-mapping "$mapping/mapping.jsonl" || exit 1
    mapping="$mapping-retry"
  fi
  python compare_rd_artifact_filters.py --train runs/v1-tests/train.jsonl --previous "$mapping" --gt "$GT" --data-root "$DATA" --frozen --expected-annotations "$gt" --expected-positive-annotations "$pos" --out "runs/rd-explanation-$split" || exit 1
done
~~~

TFQ 和 MCQ 有獨立題庫與作答規格。兩種配對 AUROC 需另行定義配對並取得兩方的連續判假分數。目前的表格僅列已核對的偵測及解釋結果。

## RD：吳朋員 —— 多題讀出＋任務類別、可解釋性 Spec v1

- 凍結 Qwen3-VL-8B，讀取 1 個偵測題與 16 個偽影是非題的隱藏狀態，加上任務類別，用邏輯斯迴歸判真假。
- 影像 test_id Type-B 準確率 **0.899**（604／672）；同模型 zero-shot 讀出 0.744。
- 新增可解釋性評估 Spec v1：Hal 拆解、配對扎根 Cover、真圖幻覺率、GIP、判決與解釋的一致性。
- 原理、架構圖、完整結果與重現步驟見 [rd_pengyuan/README.md](rd_pengyuan/README.md)。
