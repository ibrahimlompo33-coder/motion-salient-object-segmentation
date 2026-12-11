"""Benchmark YOLO-seg candidates on real traffic frames (same conditions).

Extracts 12 frames from the traffic clips used for the LinkedIn demo,
resizes them to 1280px wide (as in the recording pipeline), then for each
model measures warm inference latency (imgsz 640, conf 0.30) and the
per-class detection counts. Writes outputs/benchmark_segmentation.json.
"""
import argparse
import collections
import json
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

SAMPLES = [
    ("data/traffic_hanoi.mp4", [0, 2, 4, 6, 8]),
    ("data/pexels_33383212.mp4", [0, 5, 10, 15]),
    ("data/cuttack_traffic.webm", [30, 60, 105]),
]
WIDTH = 1280


def load_frames():
    frames = []
    for path, secs in SAMPLES:
        cap = cv2.VideoCapture(path)
        for s in secs:
            cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                nh = max(2, round(WIDTH * h / w / 2) * 2)
                frames.append(cv2.resize(frame, (WIDTH, nh), interpolation=cv2.INTER_AREA))
        cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+",
                    default=["yolov8n-seg.pt", "yolov8s-seg.pt", "yolo11n-seg.pt", "yolo11s-seg.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--out", default="outputs/benchmark_segmentation.json")
    args = ap.parse_args()

    frames = load_frames()
    print(f"{len(frames)} sample frames | torch {torch.__version__} threads={torch.get_num_threads()}")
    results = []
    for name in args.models:
        try:
            model = YOLO(name)
        except Exception as e:
            print(f"{name}: LOAD FAILED {e}")
            continue
        model.predict(frames[0], imgsz=args.imgsz, conf=args.conf, verbose=False)  # warmup
        counts = collections.Counter()
        t0 = time.time()
        for f in frames:
            res = model.predict(f, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                for c in res.boxes.cls.cpu().numpy().astype(int):
                    counts[model.names.get(int(c), str(c))] += 1
        dt = (time.time() - t0) / len(frames)
        total_dets = sum(counts.values())
        print(f"{name}: {dt*1000:.0f} ms/frame ({1/dt:.1f} fps) | "
              f"{total_dets/len(frames):.1f} dets/frame | {dict(counts.most_common(8))}")
        results.append({
            "model": name,
            "ms_per_frame": round(dt * 1000, 1),
            "fps": round(1 / dt, 2),
            "dets_per_frame": round(total_dets / len(frames), 2),
            "counts": dict(counts.most_common()),
        })
        del model
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"imgsz": args.imgsz, "conf": args.conf, "n_frames": len(frames),
                                "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
