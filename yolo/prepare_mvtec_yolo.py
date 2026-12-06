import json
import math
import shutil
from pathlib import Path
from PIL import Image

# === 1. 路徑設定（對齊你的 dataset/v1.1 與 train / valid / test） ===
SRC_ROOT = Path(r"C:\Users\euler456\Desktop\screw_yolo\dataset\mvtec_screws_v1.1\v1.1")
DST_ROOT = Path(r"C:\Users\euler456\Desktop\screw_yolo\dataset\mvtec_yolo")

# 切分對應：(資料夾名稱, json 檔名)
SPLITS = {
    "train": ("train", SRC_ROOT / "mvtec_screws_train.json"),
    "valid": ("valid", SRC_ROOT / "mvtec_screws_val.json"),
    "test": ("test", SRC_ROOT / "mvtec_screws_test.json"),
}

# === 2. 四類名稱與映射表 ===
# 0: wood_screw, 1: machine_screw, 2: bolt, 3: nut
# 先跑一次腳本看印出的 categories，再把各類別名稱對應到 0..3（不想保留的填 None）

CLASS_NAMES = [
    "wood_screw",
    "machine_screw",
    "bolt",
    "nut"
]

TYPE_TO_CLASS_ID = {
    "type_001": 0,
    "type_002": 0,
    "type_003": 0,
    "type_004": 0,

    "type_005": 1,
    "type_006": 1,
    "type_012": 1,
    "type_013": 1,

    "type_008": 2,

    "type_007": 3,
    "type_009": 3,
    "type_010": 3,
    "type_011": 3,
}

expected_types = {
    f"type_{i:03d}" for i in range(1, 14)
}

assert set(TYPE_TO_CLASS_ID) == expected_types, \
    "Mapping 不完整，請檢查 13 個原始類別"

assert set(TYPE_TO_CLASS_ID.values()) == {0, 1, 2, 3}, \
    "四個 YOLO Class ID 不完整"

def parse_mvtec_bbox_to_yolo(bbox, img_w, img_h):
    """
    MVTec Screws bbox 格式為 [row, col, width, height, phi]（phi 為弧度 radian）。
    計算旋轉矩形四個角點後取外接水平框，再轉成 YOLO 歸一化 (xc, yc, w, h) in [0, 1]。
    """
    row, col, w, h, phi = bbox[:5]

    corners = []
    for u in (-w / 2.0, w / 2.0):
        for v in (-h / 2.0, h / 2.0):
            x = col + u * math.cos(phi) - v * math.sin(phi)
            y = row - u * math.sin(phi) - v * math.cos(phi)
            corners.append((x, y))

    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]

    x1 = max(0.0, min(min(xs), float(img_w)))
    y1 = max(0.0, min(min(ys), float(img_h)))
    x2 = max(0.0, min(max(xs), float(img_w)))
    y2 = max(0.0, min(max(ys), float(img_h)))

    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)

    xc = (x1 + box_w / 2.0) / img_w
    yc = (y1 + box_h / 2.0) / img_h
    nw = box_w / img_w
    nh = box_h / img_h
    return xc, yc, nw, nh


def resolve_image_path(split_folder: str, file_name: str) -> Path:
    p = Path(file_name)
    candidates = [
        SRC_ROOT / split_folder / "images" / p,
        SRC_ROOT / split_folder / "images" / p.name,
        SRC_ROOT / split_folder / p,
        SRC_ROOT / "images" / p.name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"找不到圖片: {file_name}（已檢查 {split_folder} 相關路徑）")


def inspect_categories():
    for split_key, (_, jpath) in SPLITS.items():
        if jpath.exists():
            with open(jpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            cats = data.get("categories", [])
            print(f"[{split_key}] categories:", [(c.get("id"), c.get("name")) for c in cats])
            return
    print("找不到任何 JSON 檔，請檢查 SRC_ROOT 路徑。")


def convert_split(split_key: str, split_folder: str, json_path: Path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out_img_dir = DST_ROOT / split_folder / "images"
    out_lbl_dir = DST_ROOT / split_folder / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    cat_id_to_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    images_by_id = {img["id"]: img for img in data.get("images", [])}

    anns_by_img_id = {}
    for ann in data.get("annotations", []):
        anns_by_img_id.setdefault(ann.get("image_id"), []).append(ann)

    converted_imgs = 0
    total_boxes = 0
    unmapped_cats = set()

    for img_id, img_info in images_by_id.items():
        file_name = img_info.get("file_name") or img_info.get("path")
        src_img = resolve_image_path(split_folder, file_name)

        with Image.open(src_img) as im:
            img_w = img_info.get("width") or im.width
            img_h = img_info.get("height") or im.height

        dst_img = out_img_dir / src_img.name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        label_lines = []
        for ann in anns_by_img_id.get(img_id, []):
            cat_id = ann.get("category_id")
            cat_name = cat_id_to_name.get(cat_id, str(cat_id))

            if cat_name not in TYPE_TO_CLASS_ID:
                unmapped_cats.add(cat_name)
                continue

            cls_id = TYPE_TO_CLASS_ID[cat_name]
            if cls_id is None:
                continue

            bbox = ann.get("bbox")
            if not bbox or len(bbox) < 5:
                continue

            xc, yc, nw, nh = parse_mvtec_bbox_to_yolo(bbox, img_w, img_h)
            if nw > 0 and nh > 0:
                label_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                total_boxes += 1

        dst_lbl = out_lbl_dir / f"{src_img.stem}.txt"
        with open(dst_lbl, "w", encoding="utf-8") as lf:
            lf.write("\n".join(label_lines) + ("\n" if label_lines else ""))

        converted_imgs += 1

    print(
        f"[{split_key}] 完成：{converted_imgs} 張圖、{total_boxes} 個框 | "
        f"未映射類別：{sorted(unmapped_cats)}"
    )


def write_data_yaml():
    yaml_path = Path(r"C:\Users\euler456\Desktop\screw_yolo\data.yaml")
    content = (
        f"path: {DST_ROOT.as_posix()}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n\n"
        f"names:\n"
    )
    for idx, name in enumerate(CLASS_NAMES):
        content += f"  {idx}: {name}\n"

    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"已產生 {yaml_path}")


if __name__ == "__main__":
    inspect_categories()
    if not TYPE_TO_CLASS_ID:
        print("提醒：TYPE_TO_CLASS_ID 還是空的，填好類別映射後再執行轉檔。")
    else:
        for split_key, (split_folder, jpath) in SPLITS.items():
            if jpath.exists():
                convert_split(split_key, split_folder, jpath)
            else:
                print(f"找不到 JSON：{jpath}")
        write_data_yaml()