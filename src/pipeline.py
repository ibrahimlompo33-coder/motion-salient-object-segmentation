"""End-to-end runner: video -> frames -> prompts -> SAM2 masks -> output video.

Run as a module from the project root:

    python -m src.pipeline --video data/basketball.mp4

The detection/fusion stage always runs (it is cheap). SAM2 runs only if its
checkpoint is present, so the pipeline is still useful on a machine without the
weights: it will produce the motion-salient prompts and a preview of them.
"""
import argparse
import json
import cv2

from . import config as cfg
from .frames import extract_frames, frame_files
from .detect import Detector
from .motion import MotionMasker
from .fuse import build_prompts
from . import render


def run(video_path, segment=True):
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n = extract_frames(video_path)
    print(f"[frames]  extracted {n} frames -> {cfg.FRAME_DIR}")
    paths = frame_files()

    detector = Detector()
    masker = MotionMasker()
    prompts = build_prompts(detector, masker, cv2.imread, paths)
    (cfg.OUTPUT_DIR / "prompts.json").write_text(json.dumps(prompts, indent=2))
    print(f"[fuse]    {len(prompts)} prompt frames -> outputs/prompts.json")

    # save a quick preview of the stable boxes on their prompt frames
    preview = cfg.OUTPUT_DIR / "prompt_previews"
    preview.mkdir(exist_ok=True)
    for idx, boxes in prompts.items():
        frame = cv2.imread(str(paths[idx]))
        cv2.imwrite(str(preview / f"{idx}.jpg"), render.draw_boxes(frame, boxes))

    if segment and cfg.SAM2_CHECKPOINT.exists():
        from .segment import VideoSegmenter
        segmenter = VideoSegmenter()
        segments = segmenter.segment(cfg.FRAME_DIR, prompts)
        out = render.write_video(paths, segments, cfg.OUTPUT_DIR / "segmented.mp4")
        print(f"[sam2]    wrote {out}")
    else:
        print("[sam2]    checkpoint not found, skipping segmentation "
              "(run download_sam2.sh to enable)")


def main():
    ap = argparse.ArgumentParser(description="Motion-salient video segmentation")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--no-segment", action="store_true",
                    help="stop after producing prompts (skip SAM2)")
    args = ap.parse_args()
    run(args.video, segment=not args.no_segment)


if __name__ == "__main__":
    main()
