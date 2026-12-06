from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,          # 4GB VRAM 很安全，若不爆可試著改 8
    device=0,
    workers=0,        # Windows 維持 0 最穩
    seed=42,
    project="runs/detect",
    name="yolo11n_mvtec"
)