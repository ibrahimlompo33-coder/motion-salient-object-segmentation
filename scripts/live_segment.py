"""Live vehicle segmentation overlay.

Opens a webcam (default) or a video file, runs YOLO-seg frame by frame and
draws the instance masks in a window. Press q / Esc to quit.

  python scripts/live_segment.py                 # webcam, best available weights
  python scripts/live_segment.py --source data/traffic.mp4
  python scripts/live_segment.py --vehicles-only # COCO vehicle classes only

Weights: uses runs/segment/davis-vehicles-seg/weights/best.pt when it exists
(the DAVIS fine-tune), otherwise yolov8n-seg.pt.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# COCO ids (pretrained yolov8n-seg): bicycle, car, motorcycle, bus, train, truck
COCO_VEHICLE_IDS = [1, 2, 3, 5, 6, 7]

FR_LABELS = {
    "person": "piéton", "bicycle": "vélo", "car": "voiture",
    "motorcycle": "moto", "bus": "bus", "train": "train",
    "truck": "camion", "boat": "bateau", "airplane": "avion",
    "traffic light": "feu tricolore", "bird": "oiseau",
    "cat": "chat", "dog": "chien", "horse": "cheval",
    "backpack": "sac à dos", "umbrella": "parapluie",
    "cell phone": "téléphone", "chair": "chaise",
}
_PALETTE = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
            (255, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255),
            (255, 128, 0), (0, 255, 128), (128, 255, 0), (255, 0, 128)]


def draw_overlay_fr(frame, res, names, track_ids=None):
    """Masks + boxes + French type labels (e.g. voiture, moto, piéton).

    track_ids (optional): per-detection tracking ids appended to labels,
    e.g. 'voiture #42 0.87'."""
    
    out = frame.copy()
    h = frame.shape[0]
    scale = max(0.45, min(1.4, h / 900.0))
    thick = max(1, int(round(scale * 2)))
    classes, confs, boxes = [], [], []
    if res.boxes is not None and len(res.boxes):
        classes = res.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = res.boxes.conf.cpu().numpy().tolist()
        boxes = res.boxes.xyxy.cpu().numpy().tolist()
    polys = []
    if res.masks is not None and res.masks.xy is not None:
        polys = [p for p in res.masks.xy]
    # translucent mask fills first, then outlines and labels on top
    blend = out.copy()
    for i, poly in enumerate(polys):
        if len(poly) < 3:
            continue
        colour = _PALETTE[(classes[i] if i < len(classes) else i) % len(_PALETTE)]
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(blend, [pts], colour)
    out = cv2.addWeighted(blend, 0.35, out, 0.65, 0)
    for i, poly in enumerate(polys):
        if len(poly) < 3:
            continue
        colour = _PALETTE[(classes[i] if i < len(classes) else i) % len(_PALETTE)]
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, colour, thick)
    for i, ((x1, y1, x2, y2), cls, conf) in enumerate(zip(boxes, classes, confs)):
        colour = _PALETTE[cls % len(_PALETTE)]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        en = names.get(cls, str(cls)) if isinstance(names, dict) else str(cls)
        tid = f" #{int(track_ids[i])}" if track_ids is not None and i < len(track_ids) else ""
        label = f"{FR_LABELS.get(en, en)}{tid} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(th + 6, y1)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), colour, -1)
        cv2.putText(out, label, (x1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), thick, cv2.LINE_AA)
    return out


def pick_model(explicit, root):
    if explicit:
        return explicit
    best = root / "runs/segment/davis-vehicles-seg/weights/best.pt"
    return str(best) if best.exists() else "yolov8n-seg.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--source", default="0", help="webcam index (0) or video path")
    ap.add_argument("--model", default=None)
    ap.add_argument("--imgsz", type=int, default=320, help="inference size (CPU-friendly)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--vehicles-only", action="store_true", help="COCO vehicle classes only")
    ap.add_argument("--labels-fr", action="store_true", help="draw masks with French type labels")
    ap.add_argument("--loop", action="store_true", help="loop video files")
    ap.add_argument("--snapshot", default=None, help="save the first annotated frame to this path")
    ap.add_argument("--save", default=None, help="also write an annotated mp4 to this path")
    args = ap.parse_args()

    weights = pick_model(args.model, root)
    model = YOLO(weights)
    classes = COCO_VEHICLE_IDS if (args.vehicles_only and len(model.names) > 1) else None
    print(f"weights: {weights} | source: {args.source} | imgsz: {args.imgsz} | classes: {classes or 'all'}")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open source: {args.source} (no webcam?)")

    win = "Live segmentation - press q to quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    writer = None
    fps_ema = 0.0
    saved_snapshot = False
    while True:
        ok, frame = cap.read()
        if not ok:
            if args.loop and isinstance(src, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        t0 = time.time()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                            classes=classes, verbose=False)[0]
        annotated = draw_overlay_fr(frame, res, model.names) if args.labels_fr else res.plot(line_width=1)
        fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(time.time() - t0, 1e-6)) if fps_ema else 1.0 / max(time.time() - t0, 1e-6)
        cv2.putText(annotated, f"{fps_ema:.1f} FPS  q=quit", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if args.snapshot and not saved_snapshot:
            Path(args.snapshot).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.snapshot, annotated)
            saved_snapshot = True
            print(f"snapshot: {args.snapshot}")
        if args.save:
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(annotated)
        cv2.imshow(win, annotated)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("done")


if __name__ == "__main__":
    main()
