# 2026 CVPDL Final Project · TriDF

## 報告主方法：吳朋員

- 凍結 Qwen3-VL-8B，讀取 1 個偵測題與 16 個偽影是非題的隱藏狀態，加上任務類別，用邏輯斯迴歸判真假。
- 影像 test_id Type-B 準確率 **0.899**（604／672）；同模型 zero-shot 讀出 0.744。
- 新增可解釋性評估 Spec v1：Hal 拆解、配對扎根 Cover、真圖幻覺率、GIP、判決與解釋的一致性。
- 原理、架構圖、完整結果與重現步驟見 [rd_pengyuan/README.md](rd_pengyuan/README.md)。

## 資料與基準

- [團隊 v1 資料切分](baseline_data/README.md)
- [Qwen3-VL-8B zero-shot 基準](baseline_data/baseline/README.md)

## 補充實驗

- [Steven 的 RD：RBF SVM 影像鑑識與瑕疵複核](RD_STEVEN.md)。含方法、測試結果與重現指令。
