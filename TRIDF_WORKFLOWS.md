# TriDF baseline

`run_baseline.py` 重現 TriDF Table 3 的 Qwen3-VL-8B-Instruct Type-B 真偽判斷 accuracy。需要可執行模型的 PyTorch 與 GPU 環境。

```powershell
git clone https://github.com/j1anglin/TriDF.git TriDF
git -C TriDF checkout --detach f041a19c4b292f83233a72b48e3241b4867c7ad7
python -m pip install -r TriDF/requirements.txt
```

依 [TriDF 資料集說明](https://huggingface.co/datasets/j1anglin/TriDF) 申請存取並解包資料到 `TriDF/1_DATA`。完整影像比較還需依資料卡補齊 CelebAMask-HQ 的 143 張真圖。

```powershell
python run_baseline.py --tasks img_editing --max-samples 10 --output runs/smoke
python run_baseline.py --paper image --output runs/paper-image
python run_baseline.py --paper video --output runs/paper-video
```

每次使用新的輸出目錄。`accuracy.csv` 列出各任務和整體 accuracy。團隊比較使用 [團隊 v1 切分](https://github.com/VictorYuuuu/2026_CVPDL_final_project/tree/baseline-data-split/baseline_data)，此入口目前用於官方 Table 3 重現，尚未接上團隊 CSV。
