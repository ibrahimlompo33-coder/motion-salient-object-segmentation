"""Fine-tune YOLOv8n-seg on the DAVIS vehicle dataset prepared by
scripts/prepare_davis_vehicles.py (single class: vehicle).

Defaults are sized for a CPU-only laptop (imgsz 320, batch 8, workers 0);
raise imgsz/batch on a GPU and pass --device 0.
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--data", default=str(root / "data/davis_vehicles_yolo/dataset.yaml"))
    ap.add_argument("--model", default="yolov8n-seg.pt", help="pretrained weights to fine-tune")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="davis-vehicles-seg")
    args = ap.parse_args()

    print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    print(f"fine-tuning {args.model} on {args.data} "
          f"(epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, device={args.device})")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,            # Windows-safe
        project=str(root / "runs" / "segment"),
        name=args.name,
        seed=0,
        patience=10,
        save_period=1,
    )
    print(results)


if __name__ == "__main__":
    main()
