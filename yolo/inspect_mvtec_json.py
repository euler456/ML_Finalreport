
import json
import os
from PIL import Image

# 你的 MVTec 資料集位置
BASE = r"C:\Users\euler456\Desktop\screw_yolo\dataset\mvtec_screws_v1.1\v1.1"

splits = ["train", "val", "test"]

for split in splits:
    json_path = os.path.join(
        BASE, f"mvtec_screws_{split}.json"
    )

    print("\n" + "=" * 60)
    print(f"SPLIT: {split}")
    print("=" * 60)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. JSON 有哪些主要欄位？
    print("\n[1] JSON keys:")
    print(data.keys())

    # 2. 類別資訊
    print("\n[2] Categories:")
    for category in data["categories"]:
        print(category)

    # 3. 圖片資訊
    print("\n[3] First image:")
    print(data["images"][0])

    # 4. 標註資訊
    print("\n[4] First annotation:")
    print(data["annotations"][0])

    # 5. 標註數量
    print("\n[5] Number of images:",
          len(data["images"]))
    print("[5] Number of annotations:",
          len(data["annotations"]))

# 6. 確認實際 PNG 圖片尺寸
image_path = os.path.join(BASE, "images", "screws_001.png")

img = Image.open(image_path)

print("\n" + "=" * 60)
print("IMAGE INFORMATION")
print("=" * 60)
print("Image format:", img.format)
print("Image size:", img.size)
print("Image mode:", img.mode)
