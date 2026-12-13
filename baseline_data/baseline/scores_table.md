# Baseline 分數（Qwen3-VL-8B-Instruct，zero-shot）

## TF（準確率）

| subset | modality | Semantic | Quality | Location | Avg | n |
|---|---|---|---|---|---|---|
| full | image | 55.88% | 59.24% | 63.88% | 59.67% | 7467 |
| full | video | 48.41% | 59.10% | 57.51% | 55.01% | 12891 |
| test_id | image | 53.43% | 60.55% | 67.28% | 60.42% | 1951 |
| test_id | video | 44.20% | 59.38% | 55.09% | 52.89% | 2968 |
| test_ood | image | 72.43% | 65.61% | 69.43% | 69.16% | 967 |
| test_ood | video | 74.43% | 64.30% | 65.26% | 68.00% | 1903 |

## MC（論文計分：選對 +1/K、選錯 −1/(M−K)）

| subset | modality | Semantic | Quality | Location | Avg | n |
|---|---|---|---|---|---|---|
| full | image | 0.04 | -0.15 | 0.22 | 0.04 | 8995 |
| full | video | 0.09 | -0.18 | 0.13 | 0.01 | 13813 |
| test_id | image | 0.02 | -0.20 | 0.16 | -0.00 | 2389 |
| test_id | video | 0.04 | -0.23 | 0.09 | -0.03 | 3392 |
| test_ood | image | 0.17 | 0.03 | 0.57 | 0.26 | 972 |
| test_ood | video | 0.20 | 0.09 | 0.49 | 0.26 | 1062 |

## Type-B 偵測準確率

| subset | modality | Acc（全部） | 假樣本 | 真實樣本 | n |
|---|---|---|---|---|---|
| full | image | 0.69 | 0.49 | 0.94 | 2542 |
| full | video | 0.49 | 0.19 | 0.93 | 3480 |
| test_id | image | 0.75 | 0.58 | 0.93 | 672 |
| test_id | video | 0.49 | 0.17 | 0.92 | 892 |
| test_ood | image | 0.70 | 0.57 | 0.90 | 266 |
| test_ood | video | 0.47 | 0.19 | 0.93 | 286 |

## 備註
- TF：切分檔中找不到的樣本 0 題；由題目檔讀取 location 標記
- MC：切分檔中找不到的樣本 0 題；由題目檔讀取 location 標記
- TypeB：切分檔中找不到的樣本 0 筆（只計入 full）
