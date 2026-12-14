# TriDF 可解釋性評估 Spec v1

負責人：吳朋員（2026-12-14 定稿）　實作：[`spec_metrics.py`](spec_metrics.py)

## 1. 為什麼要改論文的指標

論文用 Cover、CHAIR、Hal、F0.5 評估「模型說出的偽影」是否正確。用 train＋val 的影像（Qwen3-VL-8B）檢查，發現四個問題：

| 問題 | 證據（train＋val 開發資料） |
|---|---|
| **獎勵背答案** | 不看圖、每張都說「模糊、質感不自然」：Cover 0.43、CHAIR 0.0006、Hal 0.001，三項都比論文表 3 的 20 個模型好 |
| **Hal 已飽和** | Qwen 0.99；論文多數模型落在 0.93–1.00，分不出捏造的嚴重程度 |
| **混入偵測錯誤** | Type-B 把「偽造判成真」直接記為 Hal＝1；Qwen 的 Type-B Hal 0.998 中有 0.69 其實是漏判 |
| **真圖不計分** | 官方 `cal_score.py` 跳過真圖；Qwen 在 99.6% 的真圖上說有偽影，完全不受罰 |

## 2. 符號

- $R_i$：模型對第 $i$ 張圖說出的偽影集合；$Y_i$：偽造圖的標註偽影集合。
- $F$：偽造圖中 $|Y_i|>0$ 者（論文指標的分母）；$\mathcal{R}$：真圖。
- $g(i)$：組別。每張偽造圖和它的真圖來源同組；$R_{g(i)}^{\text{real}}=\bigcup_{r\in\mathcal{R},\,g(r)=g(i)} R_r$。
- $v_i$：Type-B 的判決（1＝偽造）。本 Spec 規定 Type-B 判成真時偽影清單為空。
- $s_{ik}$：第 $k$ 個偽影的連續分數（只有文字回答時取 $s_{ik}=\mathbb 1[k\in R_i]$）。

## 3. 指標

**S0 論文指標（照官方規則照報，作為對照）**
Cover $=\frac{|R_i\cap Y_i|}{|Y_i|}$、CHAIR $=1-\frac{|R_i\cap Y_i|}{|R_i|}$（$R_i=\varnothing$ 或 Type-B 判成真時記 1）、Hal $=\mathbb 1[\text{CHAIR}>0]$、F0.5；皆在 $F$ 上平均。

**S1 Hal 拆解**（逐張互斥，恆等式成立，不需新標註）

| 子指標 | 定義（在 $F$ 上平均） |
|---|---|
| 捏造率 | $\mathbb 1[\,R_i\setminus Y_i\neq\varnothing\,]$ |
| 空答率 | $\mathbb 1[\,R_i=\varnothing\,]$ |
| 每張捏造數 | $|R_i\setminus Y_i|$（Hal 飽和時仍能分出嚴重程度） |
| 漏判率（Type-B） | $\mathbb 1[v_i=0]$ |
| 判偽空答率、判偽捏造率（Type-B） | $\mathbb 1[v_i=1,R_i=\varnothing]$、$\mathbb 1[v_i=1,R_i\setminus Y_i\neq\varnothing]$ |

恆等式：Type-A 的 Hal ＝ 捏造率 ＋ 空答率；Type-B 的 Hal ＝ 漏判率 ＋ 判偽空答率 ＋ 判偽捏造率。只有「捏造率」才是真正的幻覺。

**S2 配對扎根 Cover**：偽造圖說了、同組真圖都沒說、而且標註確實有的偽影比例。
$$\text{GCover}=\frac{1}{|F_p|}\sum_{i\in F_p}\frac{|(R_i\setminus R_{g(i)}^{\text{real}})\cap Y_i|}{|Y_i|}$$
$F_p$：$F$ 中有配對真圖者。同一模型對兩張圖各答一次即可計算，不需 LLM 評審。

**S3 真圖幻覺率**：$\frac{1}{|\mathcal R|}\sum_{r\in\mathcal R}\mathbb 1[R_r\neq\varnothing]$；另報每張真圖宣稱數 $\frac{1}{|\mathcal R|}\sum|R_r|$。

**S4 GIP（同生成器感知）**：只在「同任務、同生成器、同一偽影」的偽造圖之間，用 $s_{ik}$ 比較有／無該偽影的 AUROC，再對各格平均；格內有、無各至少 5 張才計。題目、任務、生成器的先驗全部抵銷。

**S5 一致性**
- 判決–解釋矛盾率：$\mathbb 1[(v_i=0\wedge R_i\neq\varnothing)\vee(v_i=1\wedge R_i=\varnothing)]$，在全部影像上平均。
- 背答案比例：說中的偽影裡，同組真圖也說了的比例 $\frac{\sum_{i\in F_p}|R_i\cap Y_i\cap R_{g(i)}^{\text{real}}|}{\sum_{i\in F_p}|R_i\cap Y_i|}$。

## 4. 保證的性質

若回答和影像無關（清單只由任務決定，例如永遠說最常見的偽影）：同組真圖說法相同，所以 GCover＝0、背答案比例＝1；只要清單不空，真圖幻覺率＝1；分數在格內為常數，所以 GIP＝0.5。**背答案在 S2–S5 上拿不到分數**，而在論文指標上可以拿到最佳分數。

## 5. 判讀規則

- 主要結論看 S1–S5，論文指標並列對照。
- 差異一律附分組 bootstrap（以組為單位重抽 1,000 次，seed 0）的 95% 信賴區間。區間不含 0 且寬度 ≤ 0.20 寫「顯著」；含 0 寫「差異未達顯著（95% CI …）」，不寫「相同」。
- 數字先用全精度相減，再四捨五入一次。

## 6. 實作與驗證

- `spec_metrics.py`：`spec_items()` 逐張計算、`aggregate()` 取（加權）平均、`gip_cells()`／`gip()` 計算 GIP。論文指標和官方 `cal_score.py` 規則逐條對過。
- 驗證：在 train＋val 上重現開發階段的全部數字（Qwen、R3、ICB 三種回答者，S1、S2、S3、S4、S5 共 17 項，差異 0）。
