"""Traffic detection + ByteTrack tracking + directional counting (YOLO11-seg).

Same genre as modern traffic-data-collection systems: every road user
(person, bicycle, car, motorcycle, bus, train, truck) is segmented, given a
persistent ByteTrack id, classified in French, and counted once per direction
when its centroid crosses a horizontal counting line. Live dashboard overlay
shows per-class totals (towards camera / away).

  python scripts/traffic_counting.py --source data/traffic_hanoi_720p.mp4 --show

Output: H.264 MP4 + JSON stats + a snapshot frame. q quits the live window.
"""
import argparse
import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_segment import FR_LABELS, draw_overlay_fr  # noqa: E402
from ultralytics import YOLO                          # noqa: E402

TRAFFIC_IDS = [0, 1, 2, 3, 5, 6, 7]  # person, bicycle, car, motorcycle, bus, train, truck


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--source", default=str(root / "data/traffic_hanoi_720p.mp4"))
    ap.add_argument("--out", default=str(root / "outputs/traffic_counting.mp4"))
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--stride", type=int, default=2, help="process every Nth source frame")
    ap.add_argument("--line-y-frac", type=float, default=0.60)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--snapshot", default=str(root / "outputs/traffic_counting_snapshot.jpg"))
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = max(1.0, src_fps / args.stride)

    counts_down = collections.Counter()
    counts_up = collections.Counter()
    tracks = {}          # tid -> {"cls": int, "y": float, "down": bool, "up": bool}
    ff = None
    processed = 0
    t0 = time.time()
    stopped = False

    while not stopped:
        ok, frame = cap.read()
        if not ok:
            break
        # read/skip to stride (cheap frame dropping)
        for _ in range(args.stride - 1):
            if not cap.read()[0]:
                break
        h, w = frame.shape[:2]
        line_y = int(args.line_y_frac * h)
        res = model.track(frame, imgsz=args.imgsz, conf=args.conf, classes=TRAFFIC_IDS,
                          tracker=args.tracker, persist=True, verbose=False)[0]

        track_ids, classes = [], []
        if res.boxes is not None and len(res.boxes) and res.boxes.id is not None:
            track_ids = res.boxes.id.cpu().numpy().astype(int).tolist()
            classes = res.boxes.cls.cpu().numpy().astype(int).tolist()
            boxes = res.boxes.xyxy.cpu().numpy()
            for tid, cls, (x1, y1, x2, y2) in zip(track_ids, classes, boxes):
                cy = (y1 + y2) / 2.0
                st = tracks.setdefault(tid, {"cls": cls, "y": cy, "down": False, "up": False})
                st["cls"] = cls
                if st["y"] < line_y <= cy and not st["down"]:
                    counts_down[cls] += 1
                    st["down"] = True
                elif st["y"] > line_y >= cy and not st["up"]:
                    counts_up[cls] += 1
                    st["up"] = True
                st["y"] = cy

        annotated = draw_overlay_fr(frame, res, model.names,
                                    track_ids=track_ids if track_ids else None)
        # counting line
        cv2.line(annotated, (0, line_y), (w, line_y), (0, 255, 255), 3)
        cv2.putText(annotated, "COMPTAGE", (w - 170, line_y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)
        # dashboard
        rows = []
        for cls in sorted(set(counts_down) | set(counts_up),
                          key=lambda c: -(counts_down[c] + counts_up[c]))[:7]:
            en = model.names.get(int(cls), str(cls))
            fr = FR_LABELS.get(en, en)
            rows.append(f"{fr}: {counts_down[cls]+counts_up[cls]}  (v-ici {counts_down[cls]} / v-la {counts_up[cls]})")
        box_h = 34 + 24 * max(1, len(rows))
        cv2.rectangle(annotated, (0, 0), (430, box_h), (0, 0, 0), -1)
        cv2.putText(annotated, f"COMPTAGE TRAFIC ({len(track_ids)} objets suivis)", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        for i, row in enumerate(rows):
            cv2.putText(annotated, row, (10, 52 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2, cv2.LINE_AA)

        if ff is None:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            ff = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", str(out_fps), "-i", "-", "-an",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ff.stdin.write(annotated.tobytes())
        processed += 1
        if processed == 30 and args.snapshot:
            cv2.imwrite(args.snapshot, annotated)
            print(f"snapshot: {args.snapshot}")
        if processed % 25 == 0:
            print(f"frame {processed} elapsed {time.time()-t0:.0f}s "
                  f"down={dict(counts_down)} up={dict(counts_up)}")
        if args.show:
            cv2.imshow("Traffic counting YOLO11+ByteTrack - q to quit", annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                stopped = True

    cap.release()
    if args.show:
        cv2.destroyAllWindows()
    if ff is not None:
        ff.stdin.close()
        ff.wait(timeout=300)

    def fr_counts(counter):
        return {FR_LABELS.get(model.names.get(int(k), str(k)), model.names.get(int(k), str(k))): int(v)
                for k, v in counter.items()}

    stats = {
        "source": args.source, "model": args.model, "tracker": args.tracker,
        "frames_processed": processed,
        "counted_towards_camera": fr_counts(counts_down),
        "counted_away": fr_counts(counts_up),
        "counted_total": fr_counts(counts_down + counts_up),
        "unique_tracks_seen": len(tracks),
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_path = Path(args.out).with_suffix(".json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
