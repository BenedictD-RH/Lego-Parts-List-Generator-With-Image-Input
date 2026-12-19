import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--model", default="yolo11s-seg.pt", help="pretrained start: yolo11s-seg.pt (default) | yolo11n-seg.pt (fastest) | yolo11m-seg.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=800, help="generate the dataset at the same --size")
    ap.add_argument("--batch", type=int, default=8, help="lower it (4) if you run out of GPU memory; -1 = auto")
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu for CPU (very slow)")
    ap.add_argument("--workers", type=int, default=None, help="dataloader workers (default: 0 on Windows, 4 elsewhere)")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="lego_seg")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    workers = a.workers if a.workers is not None else (0 if sys.platform.startswith("win") else 4)
    model = YOLO(a.model)
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=workers,
        project=a.project, name=a.name, patience=a.patience, resume=a.resume, exist_ok=True,
        # augmentation: shape matters for part classes, colour should not -> strong hue jitter,
        # no vertical flip of the whole scene, moderate rotation/scale
        hsv_h=0.1, hsv_s=0.5, hsv_v=0.35, fliplr=0.5, flipud=0.0, degrees=10, scale=0.4,
        mosaic=1.0, close_mosaic=10,
    )
    metrics = model.val()
    print("mask mAP50-95:", getattr(metrics.seg, "map", None), " mask mAP50:", getattr(metrics.seg, "map50", None))
    print("best weights:", f"{a.project}/{a.name}/weights/best.pt")


if __name__ == "__main__":
    main()