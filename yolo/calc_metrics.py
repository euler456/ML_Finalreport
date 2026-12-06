import numpy as np
from ultralytics import YOLO

def main():
    model = YOLO(r"runs\detect\runs\formal\yolo11n_mvtec\weights\best.pt")
    # 必須設為 plots=True 才會真正寫入 confusion_matrix.matrix
    metrics = model.val(data="data.yaml", split="test", conf=0.25, workers=0, plots=True, verbose=False)

    cm = metrics.confusion_matrix.matrix[:4, :4]
    accuracy = np.trace(cm) / np.sum(cm)

    p = metrics.box.p
    r = metrics.box.r
    f1_per_class = 2 * (p * r) / (p + r + 1e-16)
    macro_f1 = np.mean(f1_per_class)

    print("-" * 35)
    print(f"Confusion Matrix (4x4):\n{cm.astype(int)}")
    print("-" * 35)
    print(f"Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Macro-F1 : {macro_f1:.4f} ({macro_f1*100:.2f}%)")
    print(f"Precision: {metrics.box.mp:.4f} ({metrics.box.mp*100:.2f}%)")
    print(f"Recall   : {metrics.box.mr:.4f} ({metrics.box.mr*100:.2f}%)")
    print(f"mAP@50   : {metrics.box.map50:.4f} ({metrics.box.map50*100:.2f}%)")
    print(f"mAP@50-95: {metrics.box.map:.4f} ({metrics.box.map*100:.2f}%)")
    print("-" * 35)

if __name__ == "__main__":
    main()
