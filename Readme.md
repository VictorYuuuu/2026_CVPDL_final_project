# TriDF 影像真偽偵測 · RD 方法

使用柏毅的原始 v1 影像切分，以 1,507 張 train 訓練，並在 201 張 validation 上比較方法。評估涵蓋五個影像任務。 [團隊資料切分](baseline_data/README.md)

1. 用凍結的 CLIP ViT-B/32 與 DINOv2-Small 提取整圖特徵。
2. 從原始像素網格量測邊緣、梯度週期、RGB 通道一致性與 JPEG 區塊邊界。
3. 只用 train 擬合標準化參數。將標準化後的像素特徵乘以 6，再與兩組整圖特徵合併，使用 RBF SVM（C = 3、gamma = scale）判斷真假。

**五任務 validation accuracy 為 89.55%（180/201）。** 這個版本尚未跑 test_id 或 test_ood。

自行實作的部分包括像素特徵量測、特徵融合及分類流程。使用團隊切分、公開的預訓練 CLIP 與 DINOv2 權重，以及 scikit-learn 的 SVM 實作。
