# TriDF RD 評估規則 v1（凍結版）

- 凍結時間：2026-12-07（在任何 MLLM 的 test_id／test_ood 數字產生之前）
- 共同制定：本 session（baseline 與主方法）＋ NTU CVPDL session（資料、LoRA 對照）
- 規則：本檔凍結後不得修改。如需變更，只能在揭曉任何 test 數字之前加註日期的附錄並說明理由；揭曉之後的任何變動一律標成探索性分析。

## 1. 資料
- 切分：團隊切分 v1（柏毅 PR #1，`baseline_data/splits/v1/samples.csv`），只用影像 5 個任務；真實圖只取 `eval_real=1`；CelebAMask-HQ 143 張已補回，缺檔 0。
- A 路線：原圖（官方前處理）。
- B 路線：D2「對齊處理歷史」正規化副本（`~/tridf/TriDF_norm`，規則見 `normalize_images.py`；排除清單見 `manifest.csv` 的 excluded 欄）。
- 精度：全部 bf16（Qwen3-VL-8B-Instruct），與論文一致。

## 2. 比較對象（階梯與對照）
| 代號 | 內容 |
|---|---|
| R0 | 盲猜先驗：只用 train 估計 |
| R1 | zero-shot 文字回答：官方提示、貪婪解碼 |
| R2 | 模型輸出機率：是／否、Authentic／Manipulated 的 logprob；準確率的門檻用 train 決定 |
| R3 | 隱藏狀態讀出頭（主方法）：偵測讀「Likely」後的位置；偽影是讀問句最後一個 token、所有偽影共用一個頭 |
| R4 | LoRA：同模型、同提示、同標籤表；偵測結論只採 B 路線版本 |
| C1 | 中繼資料分類器 |
| C2 | 生成器先驗（只用在偽影） |
| C3 | 低階統計 LR（30 維）；特徵群組與 C 用 val 選，選法同第 3 節 |
| C4 | CLIP 讀出頭（若有執行） |

## 3. 選擇規則（所有需要學習的方法共用）
- 一律只用 train 擬合、用 val 選擇；test_id 和 test_ood 各只評估一次。
- 事先指定預設候選：
  - R3：第 24 層、C=0.1
  - R4：第 1 個 epoch
  - C3：全部特徵、C=1.0
- 其他候選要在 val 主標準上贏過預設候選超過 1 個群組自助法標準誤（以 group_id 重抽 200 次）才換。
- val 主標準：
  - 偽影：各偽影跨任務合併的同偽影 AUROC，只算正、負例各至少 10 個的偽影，並報告符合條件的偽影數
  - 偵測：val 混合 AUROC

## 4. 主要指標（只用這些下結論）
- **P1 偵測（泛化）**：test_ood 的同組配對 AUROC，A 與 B 路線都報。
- **P2 偵測（超出低階特徵）**：B 路線 test_id 上，LR(C3 的 30 維＋MLLM 分數) 對 LR(C3 的 30 維) 的配對 ΔAUROC。用同一組群組自助法（2000 次）算 95% 信賴區間，不含 0 才能宣稱「超出這組低階特徵」。
- **P3 偽影知覺**：每個任務內、同一偽影的 AUROC（正、負例各至少 10 個的格子）。test_id 上要贏過 C2 生成器先驗，test_ood 上要贏過 0.5。
- **P4 解釋**：Cover 和 CHAIR 分開報，看兩種情況：test_ood 上，以及排除 Blurriness、Unnatural Texture 這兩個偽影之後。

## 5. 判定規則
- 「A 贏 B」的定義：配對群組自助法的差值 95% 信賴區間不含 0。
- test_ood 的信賴區間如果太寬（寬度 > 0.20 AUROC，或同時包含正、負方向），結論寫「無法判定」，**不回頭用 test_id 找顯著**。
- 每個任務分開報告，並標明剩下的是哪一種差異：
  - face_swapping：壓縮歷史、視覺 token 數
  - editing：縮放倍率
  - generation：色彩與內容
- 原始準確率與官方指標（TFQ／MCQ／Cover／CHAIR／Hal／F0.5）照報，用來對照論文，但不作為宣稱改進的依據。
- 主要指標固定為 P1–P4，其餘一律標成探索性分析。
