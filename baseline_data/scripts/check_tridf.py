"""TriDF \u8cc7\u6599\u6aa2\u67e5\u8173\u672c
\u7528\u6cd5\uff1apython check_tridf.py /path/to/TriDF > check_report.txt
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

MEDIA_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp",
             ".mp4", ".avi", ".mov", ".mkv", ".webm",
             ".wav", ".mp3", ".flac", ".m4a"}

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
data_dir = root / "1_DATA"
gt_dir = root / "2_GT_Final"


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def show_csv(path, n=3):
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
    except Exception as e:
        print(f"  [\u8b80\u53d6\u5931\u6557] {path}: {e}")
        return None
    rel = path.relative_to(root)
    print(f"\n--- {rel}  ({max(len(rows) - 1, 0)} \u5217)")
    if rows:
        print("  \u6b04\u4f4d:", rows[0])
        for r in rows[1:1 + n]:
            print("  ", r)
    return rows


section("1. 1_DATA \u5a92\u9ad4\u6a94\u6578\u91cf\uff08\u4efb\u52d9 / \u5b50\u8cc7\u6599\u593e\uff09")
if not data_dir.is_dir():
    sys.exit(f"\u627e\u4e0d\u5230 {data_dir}\uff0c\u8acb\u78ba\u8a8d\u8def\u5f91")
total = 0
for task in sorted(p for p in data_dir.iterdir() if p.is_dir()):
    print(f"\n[{task.name}]")
    for sub in sorted(p for p in task.iterdir() if p.is_dir()):
        files = [f for f in sub.rglob("*") if f.suffix.lower() in MEDIA_EXT]
        exts = Counter(f.suffix.lower() for f in files)
        empty = sum(1 for f in files if f.stat().st_size == 0)
        total += len(files)
        flag = f"  !! {empty} \u500b\u7a7a\u6a94" if empty else ""
        print(f"  {sub.name:<40} {len(files):>6}  {dict(exts)}{flag}")
print(f"\n\u5a92\u9ad4\u6a94\u7e3d\u6578\uff1a{total}")

section("2. 1_DATA \u5167\u7684 CSV\uff08\u6b04\u4f4d\u3001\u524d 3 \u5217\u3001\u7f3a\u6a94\u6aa2\u67e5\uff09")
for path in sorted(data_dir.rglob("*.csv")):
    rows = show_csv(path)
    if not rows or len(rows) < 2:
        continue
    header = rows[0]
    for ci, name in enumerate(header):
        vals = [r[ci] for r in rows[1:] if ci < len(r) and r[ci]]
        if not vals or not any(Path(v).suffix.lower() in MEDIA_EXT for v in vals[:20]):
            continue
        missing = 0
        for v in vals:
            p = Path(v)
            cands = [p, path.parent / p, root / p, data_dir / p]
            if not any(c.exists() for c in cands):
                missing += 1
        print(f"  \u6b04\u4f4d '{name}'\uff1a{len(vals)} \u500b\u8def\u5f91\uff0c\u627e\u4e0d\u5230 {missing} \u500b")

section("3. 2_GT_Final \u7d50\u69cb")
if gt_dir.is_dir():
    for path in sorted(gt_dir.rglob("*.csv")):
        show_csv(path, n=2)
    for sub in sorted(p for p in gt_dir.rglob("*") if p.is_dir()):
        jsons = sorted(sub.glob("*.json"))
        if not jsons:
            continue
        print(f"\n--- {sub.relative_to(root)}  ({len(jsons)} \u500b JSON)")
        try:
            obj = json.loads(jsons[0].read_text(encoding="utf-8"))
            sample = obj[:1] if isinstance(obj, list) else obj
            text = json.dumps(sample, ensure_ascii=False, indent=1)
            print(f"  \u7bc4\u4f8b {jsons[0].name}\uff08\u622a\u524d 1500 \u5b57\uff09\uff1a\n{text[:1500]}")
        except Exception as e:
            print(f"  [\u8b80\u53d6\u5931\u6557] {jsons[0].name}: {e}")
else:
    print(f"\u627e\u4e0d\u5230 {gt_dir}")

section("4. img_face_swapping/Real_DATA \u6578\u91cf")
real = data_dir / "img_face_swapping" / "Real_DATA"
if real.is_dir():
    n = sum(1 for f in real.rglob("*") if f.suffix.lower() in MEDIA_EXT)
    print(f"Real_DATA \u5a92\u9ad4\u6a94\uff1a{n}")
else:
    print("\u627e\u4e0d\u5230 img_face_swapping/Real_DATA")
