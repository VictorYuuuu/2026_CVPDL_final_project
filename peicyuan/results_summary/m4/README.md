# M4：跨模型查證（train，gate 未通過）

| 檔案 | 內容 |
|---|---|
| `train_report.json` | `m4_agree train` 的完整彙總報告：AUROC（group bootstrap 2,000 次）、策略格點、q_orig 對照、隨機刪除對照、置換檢定、外部模型描述統計、揭露事項 |
| `train_X1_official_scores.csv`／`train_X2_official_scores.csv` | 外部模型單獨作答，用官方 `cal_score` 計分（Type-B OEQ，train 影像 103 個假樣本） |
| `train_X1_official_accuracy.txt`／`train_X2_official_accuracy.txt` | 官方 `eval_accuracy --strict`（train 影像 200 張） |

- X1：`OpenGVLab/InternVL3_5-8B`，revision `9bb6a56a…`
- X2：`XiaomiMiMo/MiMo-VL-7B-SFT`，revision `83c70f8a…`
- 兩個模型都用 greedy、256 tokens、seed 42，mapper 跟主實驗相同（Qwen3-8B）。
- 凍結規格：[`../../rd_hallucination/STEP1_M4_RUNBOOK.md`](../../rd_hallucination/STEP1_M4_RUNBOOK.md)。
- gate 沒過，依規格**不在 val 上評估**。
