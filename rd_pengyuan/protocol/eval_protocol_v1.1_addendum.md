# 評估規則 v1.1 附錄（凍結版）

- 凍結時間：2026-12-10，抽取 A 開跑之前。目前還沒有任何 MLLM 的 test 數字。
- 依據：v1（sha256 1bc6f5ea…2e47）加上 NTU CVPDL session 提出的 A1–A9，兩邊都已同意。
- 本附錄凍結後不再修改。之後若有變更，另立 v1.2 附錄，而且必須在算出任何 test 指標之前凍結。

## A1 正規化版本的採用門檻只看 val／交叉驗證
- 決定採用哪一版正規化副本時，只能看 val 和 train 內的群組 5 折交叉驗證（依 group_id 分折，seed 0），不看 test。
- 凍結前已經算過的 C3 test 數字（A 原圖、舊 B、消融）一律列為探索性。
- C3 在 D2b 上的 test 數字，在本附錄與 v1.2 凍結之後，用 `lowlevel_check.py --final` 只算一次。

## A2 P2 的第二層在 val 上擬合
- C3 與 MLLM 分數照舊只用 train 擬合。
- 第二層只在 val 上擬合 3 個參數（C3 分數、MLLM 分數、截距），在 test_id 上和 C3 單獨比較 ΔAUROC。
- 確認性的 MLLM 分數指定為 R3；R2、R4 列為探索性。

## A3 P1 的比較對象與彙總方式
- 確認性對比：B 路線（D2b）test_ood 配對 AUROC 的 R3−R2，以及 R3−C3。
- R3−R1（R1 是二元答案）與 A 路線的結果，都列為描述性。
- 配對 AUROC 用 `readout_ladder.paired_auc` 計算。主彙總是各任務等權平均，跨任務合併當輔助。
- val 上的偵測選擇標準，同樣改用配對 AUROC 的任務等權平均。
- 判讀表：

| R3−R2 | R3−C3 | 寫法 |
|---|---|---|
| 顯著 | 不顯著 | 增益可能來自低階線索 |
| 顯著 | 顯著 | 超出低階特徵 |

## A4 B 路線採用 D2b
- 做法：分位數尺寸對齊（只縮不放）→ 同一格點一次 JPEG（量化表依檔名雜湊，從兩類合併的池子抽）→ 共同流程（縮到邊長、中心裁切、JPEG q=90）。
- 門檻只有 face_swapping、generation 通過。C3 train-CV 的配對 AUROC：face_swapping 1.000→0.603，generation 0.984→0.776。
- editing、facial_attribute、id_preserving 沒有明顯下降，仍然採用。各任務的殘留類型：
  - editing：頻譜
  - facial_attribute：頻譜加格線
  - id_preserving：格線、色彩、頻譜
- generation 兩類在同一分位排除，共 23 張。
- 不再迭代，理由見 v1.1 討論。

## A5 P3 只用 A 路線
- 理由：D2b 會破壞 Blockiness、Noise、Banding 這類偽影。
- 確認性檢定用合格格子的等權平均，各一個檢定：test_id 對 C2 生成器先驗，test_ood 對 0.5。
- 逐格子的結果只做描述。

## A6 信賴區間寬度規則只用來擋「沒有差異」的說法
- CI 不含 0、但寬度大於 0.20 時，寫「顯著但不精確」。
- 寬度指的是檢定量本身（AUROC 或 ΔAUROC）的 CI。

## A7 自助法設定
- 選擇用：以 group_id 重抽 200 次，seed 0。
- 檢定用：重抽 2000 次，seed 0。

## A8 只用 PNG 原檔子集的敏感度分析（確認性結論的附帶條件）
- 範圍：editing、facial_attribute、id_preserving 三個任務，在兩類都是 PNG 原檔的配對子集（manifest 的 orig_format=PNG）上，把 P1、P2 再算一次，和全集合並列。
- 子集與全集合方向不同時，全集合的結論標為「可能來自壓縮歷史殘留」。
- A8b（更嚴格）：同一任務內，原生 8×8 區塊感高於 PNG 偽造圖第 99 百分位的 PNG 真實圖，視為 JPEG 轉存，從子集中排除。門檻只用偽造圖決定。

## A9 影像本身也凍結
- 影像目錄樹的雜湊：
  - `TriDF_norm/1_DATA`：d97f458bd4b7830cd17eb55104aee3f303a7f1246c8ef9babbe73d3042a89962
  - `TriDF/1_DATA/img_*`：d82521722564d1f4d2a5e4c8630d082542d638042de9be9cca5cdddb283ec643
- `~/tridf/TriDF_norm` 已設為唯讀（chmod -R a-w）。

## R4（LoRA）的計分與選擇
- epoch 選擇與全部 R4 指標，都由 `readout_ladder.py` 用 R2 式分數計算（npz 裡的 det_lp／art_lp）。
- `lora_control.py` 的 select 子命令不用於任何確認性或報告用的選擇。
- 選擇標準：
  - R4-A 用偽影標準，只用來下偽影結論
  - R4-D2b 用偵測的配對標準，只用來下偵測結論
  - 預設為 ep1，ep2 要在 val 上贏超過 1 個標準誤才換
- 評分範圍：ep1、ep2 只跑 val；選中的 epoch 跑 val、test_id、test_ood，不跑 train。rel 集合只比對 R4 目錄裡實際出現的切分。
- 準確率門檻：R2 用 train 決定，R4 用 val 決定（train 上的分數是樣本內）。

## 凍結物件的 sha256
| 物件 | sha256 |
|---|---|
| extract_hidden.py | 57f72fa3397cf37fa4fc61537c504fbbdb4f6853eb5d6b0b444690dc80153055 |
| lora_control.py | 5436d2ed5f51472c7030f0a1ce67762dce35991decbd07c66b5267bc5ed451cd |
| normalize_images.py（D2b） | 2f184458be2a5d4a48b552de9957a98fb336c9645662ed368b923a77fb6956a0 |
| lowlevel_check.py | 0264682e359d9267de05cec64cbc2bdee58e3189b76fbc36542fc9e2909c39e7 |
| TriDF_norm/manifest.csv | 41a181df7dfd99dcdd390f8a63ebad5a4f17e711115d38b77897855eb0d2c219 |
| run_bf16_stage.sh | 712d6d873f7d8d69c2e49c2aae4f3e301e7cc1fcfac357031525097f422f792c |
| tridf_vllm.py | 2a184d0ffd9e5155dcbdd6f9dc7cedf9d3cf5712d1e18b540337f32de3be0c00 |
| readout_ladder.py | 尚未定版。目前是 409e2d48…aa99，要再加入 R4 模式、A2 的第二層、A3 的配對選擇標準與按切分的 rel 比對。最終雜湊在 v1.2 記錄，必須早於任何 test 指標。 |
