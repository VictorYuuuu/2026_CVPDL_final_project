testing

## RD：吳朋員 —— 多題讀出＋任務類別、可解釋性 Spec v1

- 凍結 Qwen3-VL-8B，讀取 1 個偵測題與 16 個偽影是非題的隱藏狀態，加上任務類別，用邏輯斯迴歸判真假。
- 影像 test_id Type-B 準確率 **0.899**（604／672）；同模型 zero-shot 讀出 0.744。
- 影像 test_ood 0.692，和 zero-shot 相同；但真圖幻覺率 0.942 → 0.269（顯著）。
- 影片：test_id 0.939、test_ood 0.843；同模型 zero-shot 讀出 0.506、0.444，差距都顯著。論文表 3 的 Qwen3-VL-8B 是 0.433（全部樣本，只當參考）。
- 新增可解釋性評估 Spec v1：Hal 拆解、配對扎根 Cover、真圖幻覺率、GIP、判決與解釋的一致性。
- 原理、架構圖、完整結果與重現步驟見 [rd_pengyuan/README.md](rd_pengyuan/README.md)。
