# 評估規則 v1.3b 附註（凍結版）：取消音訊、影片先對照論文、加上論文表 3 參考列

- **凍結時間**：2026-12-14 21:36:34 +0800。到此為止，影片沒有算過任何交叉驗證或 test 數字（特徵仍在抽取）；音訊沒有算過任何數字。
- **依據**：v1.3（sha256 2f020094…0cd3）§5、v1.3a（sha256 22ce86d3…1f3b）。本附註只改下面幾點，其餘規則不變。

## 1. 取消音訊（使用者 2026-12-14 決定）

- 理由：論文正文表 2、表 3 只有影像與影片。附錄表 7、8 的音訊模型是 Qwen2-Audio-7B、Qwen3-Omni-30B-A3B、SALMONN-7B、Phi-4、Audio-Flamingo-3、Gemini 2.5-Pro，沒有本計畫用的 Qwen2.5-Omni-7B，沒有同模型的論文數字可以對照。
- 音訊抽取在 2026-12-14 約 21:27 +0800（.112 時鐘 2026-12-15 05:29:47）以 SIGINT 停止。aud_voice_cloning 已抽完，aud_voice_conversion 未完成。已抽的部分不做任何評估，也不報任何數字。
- v1.3 §5 中音訊的條文（Qwen2.5-Omni-7B、候選層 14／19／23、比較對象）全部作廢。

## 2. 影片：先做基準檢查，再跑本方法

- **步驟 1（不碰 test）**：跑 `av_eval.py --modality video --mode cv`，取 train＋val（2,411 筆）上「同模型直接讀答案」（Qwen_R2）的結果：
  - 偵測：偵測題第一個 token 的 logp(Manipulated) − logp(Authentic) > 0 判偽造；
  - 偽影：每題 logp(yes) − logp(no) > 0 列入；
  - 指標：Type-B 準確率，以及論文指標 Cover、CHAIR、Hal、F0.5（官方 cal_score 規則：只算偽造樣本，空答 CHAIR 記 1）。
- **對照**：論文表 3 影片 Type-B 的 Qwen3-VL-8B-Instruct：準確率 0.4330、Cover 0.0308、CHAIR 0.9536、Hal 0.9995、F0.5 0.0515。論文是全部樣本、zero-shot、生成文字後由外部 LLM 對應偽影。
- **判定**：
  - 準確率差距 ≤ 0.10：視為我們的流程與論文一致，進行步驟 2。
  - 差距 > 0.10：停止，不跑 final；先檢查抽幀、解析度、靜態圖處理，並向使用者回報。
  - 論文指標只並列報告，不當停止條件（我們的偽影是逐題是非讀出，論文是生成文字後再對應，方式不同）。
- **步驟 2**：選層規則同 v1.3 §5（第 18／24／30 層；完整 train＋val 分組五折；多題讀出＋任務類別的準確率最高者，同分看配對 AUROC）。選層後另加日期附註（v1.3c），寫入選出的層與程式雜湊，才跑 final（test_id、test_ood 各評一次）。

## 3. 報告內容

- 影片與影像都同時報 test_id 與 test_ood；影片另列只看影片（v1.3a）。
- **主要比較**（有統計檢定）：本方法（偵測 MQT；偽影清單 MQT_ICB）對同模型直接讀答案（Qwen_R2）：差值＋分組 bootstrap 95% CI（1,000 次，seed 0），判定規則同 v1.3。
- **參考列**（樣本不同，不做檢定，只並列）：
  - 論文表 3 影片 Type-B（準確率／Cover／CHAIR／Hal／F0.5）：Qwen3-VL-8B 0.4330／0.0308／0.9536／0.9995／0.0515；Gemini 2.5-Pro 0.5984／0.1857／0.7536／0.9311／0.2133。
  - 論文表 3 影像 Type-B：Qwen3-VL-8B 0.6207／0.2557／0.8073／0.9993／0.2022；Gemini 2.5-Pro 0.7311／0.4208／0.5571／0.9332／0.4258。
  - 團隊 baseline（柏毅 PR #2，影片 test_id）Type-B 準確率 0.49。
- **全部樣本的同模型準確率**：用 cv 與 final 輸出的計數合併，得到 Qwen_R2 在 train＋val＋test_id＋test_ood 聯集（3,480 筆；test_ood 的真實樣本與 test_id 共用，不重複計）的準確率，和論文的全部樣本數字並列。不另外跑 test。
- 影像不重跑任何東西：test_id、test_ood 數字沿用 results/image_final.json（v1.3 final，2026-12-14 12:46:41 開始）。

## 4. 程式（不修改）

- av_eval.py bf93fab4…0a6a、image_eval.py cb9387dd…233d、spec_metrics.py 61789590…8753、extract_av.py 839b0013…dde7。
