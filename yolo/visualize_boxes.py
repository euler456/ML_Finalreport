import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\euler456\Desktop\screw_yolo\dataset\mvtec_yolo")
OUT_DIR = Path(r"C:\Users\euler456\Desktop\screw_yolo\visual_check")
OUT_DIR.mkdir(exist_ok=True)

# 隨機從 train 抽樣 10 張圖片
image_dir = ROOT / "train" / "images"
label_dir = ROOT / "train" / "labels"
images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
samples = random.sample(images, min(10, len(images)))

# 給不同類別一點顏色區分
COLORS = ["#FF3B30", "#34C759", "#007AFF", "#FF9500", "#AF52DE", "#5AC8FA", "#FF2D55", "#FFCC00"]

for img_path in samples:
    label_path = label_dir / f"{img_path.stem}.txt"
    im = Image.open(img_path).convert("RGB")
    w_img, h_img = im.size
    draw = ImageDraw.Draw(im)

    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").strip().splitlines():
            parts = line.split()
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])

            # 正規化座標轉回像素座標 (x1, y1, x2, y2)
            x1 = (xc - bw / 2) * w_img
            y1 = (yc - bh / 2) * h_img
            x2 = (xc + bw / 2) * w_img
            y2 = (yc + bh / 2) * h_img

            color = COLORS[cls_id % len(COLORS)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 4, max(0, y1 - 14)), f"cls:{cls_id}", fill=color)

    im.save(OUT_DIR / f"vis_{img_path.name}")

print(f"✅ 已輸出 {len(samples)} 張檢查圖至: {OUT_DIR}")