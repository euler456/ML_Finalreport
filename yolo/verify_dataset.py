from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Users\euler456\Desktop\screw_yolo\dataset\mvtec_yolo")
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

total_images = 0
total_boxes = 0
errors = []

for split in SPLITS:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        errors.append(f"[{split}] 缺少 images 或 labels 資料夾")
        continue

    images = [p for p in image_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    split_boxes = 0

    for img_path in images:
        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            errors.append(f"[{split}] 缺少標註檔: {label_path.name}")
            continue

        # 驗證圖片是否可正常開啟
        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception as e:
            errors.append(f"[{split}] 圖片損毀 {img_path.name}: {e}")

        # 驗證標註格式 (class_id x_center y_center width height)
        lines = label_path.read_text(encoding="utf-8").strip().splitlines()
        for idx, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"[{split}] {label_path.name} 第 {idx} 行格式錯誤: {line}")
                continue
            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if not all(0.0 <= c <= 1.0 for c in coords):
                    errors.append(f"[{split}] {label_path.name} 第 {idx} 行座標超出: {line}")
                split_boxes += 1
            except ValueError:
                errors.append(f"[{split}] {label_path.name} 第 {idx} 行數值無法解析: {line}")

    total_images += len(images)
    total_boxes += split_boxes
    print(f"[{split}] 圖片數: {len(images)} | 標註框數: {split_boxes}")

print("-" * 40)
print(f"總計圖片數: {total_images} | 總計標註框數: {total_boxes}")

if errors:
    print(f"\n發現 {len(errors)} 個問題（顯示前 10 筆）：")
    for err in errors[:10]:
        print(" -", err)
else:
    print("\n✅ 驗證通過！所有圖片與標註格式皆正確無誤。")