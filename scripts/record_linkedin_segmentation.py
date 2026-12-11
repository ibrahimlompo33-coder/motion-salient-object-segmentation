"""Record a LinkedIn-ready segmented traffic video (>= 60 s) in one pass.

Processes one or more source clips, segments every processed frame with
YOLO-seg (French type labels via live_segment.draw_overlay_fr), shows the
result live in a window (--show, q to stop) and encodes H.264/yuv420p/faststart
MP4 (1280px wide) suitable for LinkedIn upload via imageio-ffmpeg.

Inference runs at --process-fps (default 12 unique fps); each annotated frame
is repeated to --out-fps (24) in the output so duration is preserved.
Optionally lowers the priority of a running train_yolo_seg.py during the
recording and restores it afterwards (--pause-training, default on).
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
from live_segment import draw_overlay_fr  # noqa: E402
from ultralytics import YOLO            # noqa: E402


def pause_training(pause=True):
    targets = []
    if not pause:
        return targets
    try:
        import psutil
    except ImportError:
        return targets
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info.get("name", "").lower().startswith("python") and \
                    any("train_yolo_seg" in c for c in (p.info.get("cmdline") or [])):
                p.nice(psutil.IDLE_PRIORITY_CLASS)
                targets.append(p)
                print(f"training pid {p.pid} -> IDLE priority")
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass
    return targets


def restore_training(targets):
    import psutil
    for p in targets:
        try:
            p.nice(psutil.NORMAL_PRIORITY_CLASS)
            print(f"training pid {p.pid} -> NORMAL priority restored")
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--source", nargs="+", required=True)
    ap.add_argument("--out", default=str(root / "outputs/linkedin_traffic_segmented.mp4"))
    ap.add_argument("--duration", type=float, default=75.0, help="seconds of source to process (total)")
    ap.add_argument("--process-fps", type=float, default=12.0)
    ap.add_argument("--out-fps", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--show", action="store_true", help="live window (q to stop)")
    ap.add_argument("--snapshot", default=str(root / "outputs/linkedin_snapshot.jpg"))
    ap.add_argument("--no-pause-training", action="store_true")
    args = ap.parse_args()

    repeat = max(1, round(args.out_fps / args.process_fps))
    targets = pause_training(pause=not args.no_pause_training)
    ff = None
    counts = collections.Counter()
    processed = out_frames = 0
    t_start = time.time()
    stopped = False
    try:
        model = YOLO(args.model)
        for src_path in args.source:
            if stopped or processed >= args.duration * args.process_fps:
                break
            cap = cv2.VideoCapture(src_path)
            if not cap.isOpened():
                print(f"skip, cannot open: {src_path}")
                continue
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, round(src_fps / args.process_fps))
            idx = 0
            print(f"source {src_path} @ {src_fps:.1f} fps step={step}")
            while not stopped:
                ok, frame = cap.read()
                if not ok:
                    break
                src_time = idx / src_fps
                idx += 1
                if idx % step != 1:
                    continue
                # global duration budget across clips
                if processed / args.process_fps >= args.duration:
                    stopped = True
                    break
                h0, w0 = frame.shape[:2]
                nh = max(2, round(args.width * h0 / w0 / 2) * 2)
                frame = cv2.resize(frame, (args.width, nh), interpolation=cv2.INTER_AREA)
                res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
                if res.boxes is not None and len(res.boxes):
                    for c in res.boxes.cls.cpu().numpy().astype(int):
                        counts[model.names.get(int(c), str(c))] += 1
                annotated = draw_overlay_fr(frame, res, model.names)
                cv2.rectangle(annotated, (0, 0), (760, 34), (0, 0, 0), -1)
                cv2.putText(annotated, "SEGMENTATION TRAFIC - voiture/moto/pieton/bus/camion",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
                if ff is None:
                    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                    out = Path(args.out)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    ff = subprocess.Popen(
                        [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                         "-s", f"{args.width}x{nh}", "-r", str(args.out_fps), "-i", "-",
                         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    print(f"encoding -> {out} ({args.width}x{nh} @ {args.out_fps}fps)")
                raw = annotated.tobytes()
                for _ in range(repeat):
                    ff.stdin.write(raw)
                    out_frames += 1
                processed += 1
                if processed == 1 and args.snapshot:
                    cv2.imwrite(args.snapshot, annotated)
                    print(f"snapshot: {args.snapshot}")
                if processed % 25 == 0:
                    el = time.time() - t_start
                    eta = el / processed * (args.duration * args.process_fps - processed)
                    print(f"processed {processed} frames ({processed/args.process_fps:.1f}s of video) "
                          f"elapsed {el:.0f}s eta {eta:.0f}s counts={dict(counts.most_common(6))}")
                if args.show:
                    cv2.imshow("Live traffic segmentation - q to quit", annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        stopped = True
            cap.release()
    finally:
        if ff is not None:
            try:
                ff.stdin.close()
                ff.wait(timeout=300)
            except Exception as e:
                print("ffmpeg finalize error:", e)
                ff.kill()
        if args.show:
            cv2.destroyAllWindows()
        restore_training(targets)

    stats = {
        "sources": args.source,
        "output": args.out,
        "frames_processed": processed,
        "output_frames": out_frames,
        "output_duration_s": round(out_frames / args.out_fps, 2),
        "counts_sampled_frames": dict(counts.most_common()),
        "elapsed_s": round(time.time() - t_start, 1),
    }
    stats_path = Path(args.out).with_suffix(".json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
