"""Turn a source video into a folder of numbered JPEG frames.

SAM2's video predictor reads a directory of frames named 0.jpg, 1.jpg, ...,
so this step both resamples the video to a fixed frame rate and downscales it.
"""
import shutil
import cv2
from . import config as cfg


def extract_frames(video_path, frame_dir=cfg.FRAME_DIR,
                   scale=cfg.SCALE_FACTOR, target_fps=cfg.TARGET_FPS):
    """Resample `video_path` to `target_fps`, downscale by `scale`, and write
    the frames as 0.jpg, 1.jpg, ... into `frame_dir`. Returns the frame count.
    """
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    step = max(src_fps / target_fps, 1.0)     # keep roughly every `step`-th frame

    read_idx = 0.0
    next_keep = 0
    saved = 0
    grabbed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if grabbed >= next_keep:
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(frame_dir / f"{saved}.jpg"), frame)
            saved += 1
            read_idx += step
            next_keep = int(round(read_idx))
        grabbed += 1
    cap.release()
    return saved


def frame_files(frame_dir=cfg.FRAME_DIR):
    """Sorted list of frame paths in numeric order."""
    files = [p for p in frame_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")]
    files.sort(key=lambda p: int(p.stem))
    return files
