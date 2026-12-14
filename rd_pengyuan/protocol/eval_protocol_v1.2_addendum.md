# 評估規則 v1.2 附錄（凍結版）

- **凍結時間**：2026-12-10，抽取 A 進行中。目前沒有任何 MLLM 的 test 數字，也還沒有任何讀出頭的 val 數字。
- **依據**：v1（sha256 1bc6f5ea…2e47）與 v1.1 附錄（sha256 474f90a8…dd3f）。
- **本附錄只做兩件事**：記錄 v1.1 留下的 readout_ladder.py 最終雜湊，以及把實作上的細節寫死。不改任何主要指標。

## 1. readout_ladder.py v1.2 的行為
- **預設模式只做選擇**：在 train 擬合，在 val 上選擇，只輸出 val 數字，完全不計算 test。
- **`--final` 模式**：在 test_id、test_ood 上評分，並跑 P1、P2、P3、A8、A8b。每個輸入組合只執行一次，輸出的 JSON 就是確認性紀錄。
- **選擇規則**（與 v1、v1.1 相同，這裡寫明參數）：

| 對象 | 預設候選 | 候選範圍 | val 標準 |
|---|---|---|---|
| R3 偵測 | 第 24 層、C=0.1 | 5 層 × C ∈ {0.01, 0.1, 1} | 配對 AUROC 的任務等權平均 |
| R3 偽影（A 路線） | 第 24 層、C=0.1 | 同上 | 跨任務合併的同偽影 AUROC（各 ≥10 正負例） |
| C3 | 全部特徵、C=1.0 | 特徵群組 {全部、頻譜、格線、清晰度、色彩} × C ∈ {0.01, 0.1, 1}，每個任務一個 LR | 配對 AUROC 的任務等權平均 |
| R4 | ep1 | ep1、ep2 | 偵測與偽影各用自己的標準 |

  其他候選要贏預設超過 1 個群組自助法標準誤才換（重抽 200 次，seed 0）。檢定一律用群組自助法重抽 2000 次，seed 0。

## 2. 描述性準確率的門檻
- R2 用 train 決定。
- R3、R4、C3 用 val 決定，因為這三者在 train 上都是樣本內分數。
  - v1.1 只寫了 R2 與 R4；R3、C3 在此補齊，理由相同。

## 3. P2 的第二層
- 模型：`LogisticRegression(C=1e6)`，特徵是 [C3 分數, R3 分數] 加截距，只在 val 上擬合。
- 統計量：test_id 上第二層減 C3 的「配對 AUROC 任務等權平均」，配對群組自助法。

## 4. A8b 的實作
- 原生 8×8 區塊感 = A 路線低階特徵 lowlevel_A.npz 第 16、17 欄（週期 8 的 x、y 邊界比）的平均。
- 門檻：每個任務取 train＋val 中 PNG 偽造圖的第 99 百分位。超過門檻的 PNG 真實圖，從 A8 子集中排除。

## 5. 判定文字
| 95% CI 的情況 | 寫法 |
|---|---|
| 不含 0，寬度 ≤ 0.20 | 顯著 |
| 不含 0，寬度 > 0.20 | 顯著但不精確 |
| 含 0，寬度 > 0.20 | 無法判定 |
| 含 0，寬度 ≤ 0.20 | 未偵測到差異 |

- P3 在 test_ood 上的虛無值是 0.5。

## 6. 凍結物件的 sha256（補充 v1.1）
| 物件 | sha256 |
|---|---|
| readout_ladder.py v1.2 | aaef92977088629eed6e194aba92dc5ab5dcfa4dab833a6ea45a74b0534f9211 |
| runs/features/lowlevel_A.npz | b850e2f603acada8d92bfbd74b8ea0990d1e301501f2df8e0241702a8bc61a23 |
| runs/features/lowlevel_B.npz | 93c65b2c7974133b97049b46716c70245c21d17e990271725ef5adf4f68c0599 |
| labels_artifact_test_idtest_oodtrainval.csv | 7d0004bd955a710d4a9dfcdb016b0e5a1e83d388ef5d1fb7d5b52f1aad06ca57 |
| labels_detection_test_idtest_oodtrainval.csv | adceea21a122fe34a2e6886c9a93c19c2ba504d29cb7754a833eb12645c161fc |
| splits/v1/samples.csv | 91fc6822091ef8c5c781799aa8dbe11948f04cfe132fa04860df221db1ddd24c |

## 7. 驗證
已用合成資料端對端測過，兩種模式都輸出了所有欄位：
- 預設模式：26 秒
- `--final`：約 9 分鐘
