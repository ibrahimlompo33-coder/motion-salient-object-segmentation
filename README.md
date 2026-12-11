# Motion-Salient Object Segmentation in Videos

An end-to-end pipeline that finds the *moving* objects in a video and produces a
per-frame segmentation mask for each of them. Detection and motion cues decide
*what* to segment; a pretrained video segmentation model does the pixel-level
work with no training of its own.

![Segmented moving player propagated across frames](outputs/demo.gif)

The mask above comes from a single auto-generated box prompt on the moving
player and is propagated forward by SAM2. The near-static player is correctly
left unsegmented.

## Idea

A plain object detector fires on everything it recognises, moving or not. The
goal here is only the objects that are actually moving (players on a court, not
the hoop or the walls). The pipeline gets there in four steps:

1. **Detect** every object per frame with YOLOv8.
2. **Motion gate** each detection against a MOG2 background-subtraction mask, so
   only boxes that overlap real motion survive.
3. **Temporal consistency**: link surviving boxes across frames and keep a box
   only after the same object has persisted for a few frames. This removes the
   single-frame detector flickers that would otherwise become false prompts.
4. **Segment** with SAM2: each stable box becomes a prompt, and SAM2 propagates
   the resulting mask forward through the clip.

The pipeline is scene agnostic: point it at any video (a basketball court, a
street with moving vehicles, ...) and the same stages segment the moving
objects in that scene.

## Layout

```
src/
  config.py     all tunables (thresholds, paths, frame rate)
  frames.py     video  -> numbered JPEG frames (resampled + downscaled)
  detect.py     YOLOv8 wrapper -> plain Detection records
  motion.py     MOG2 foreground mask + per-box motion fraction
  fuse.py       motion gate + temporal tracker -> stable box prompts
  segment.py    SAM2 video predictor wrapper (box prompt -> propagated masks)
  render.py     mask/box overlays and mp4 writing
  pipeline.py   end-to-end runner
outputs/        prompts.json, prompt previews, segmented.mp4
report/         project report
```

## Requirements

- Python 3.9+
- OpenCV (`opencv-python`), PyTorch, `ultralytics` (YOLOv8), NumPy, Pillow
- SAM2 from source (see `download_sam2.sh`)
- A GPU is recommended for the SAM2 stage; the detection + motion + prompts
  stages run on CPU.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash download_sam2.sh
```

## Run

```bash
# stages that need no heavy weights: detection + motion + temporal prompts
python -m src.pipeline --video data/basketball.mp4 --no-segment

# full pipeline including SAM2 (downloads the checkpoint first)
python -m src.pipeline --video data/basketball.mp4
```

`--no-segment` stops after writing `outputs/prompts.json` and a preview of the
stable boxes on each prompt frame, which is handy on a machine without a GPU.
The full run additionally writes `outputs/segmented.mp4`.

## Data

Put your input video (mp4) in `data/`. Frames are extracted automatically
(resampled to 30 fps, downscaled by a factor of 0.3) into `data/frames`.
`data/` is gitignored: only your video should be added manually if needed.

## Fine-tuning

The SAM2 stage in this pipeline is **zero-shot**: the boxes produced by the
fusion stage are the only supervision, so the SAM2 weights stay frozen.

To fine-tune a vehicle segmenter on real video data, this repo includes a
ready-to-run path based on **DAVIS 2017** (real annotated videos, CC BY-NC):
`scripts/prepare_davis_vehicles.py` builds a YOLO-seg dataset of road
vehicles (316 train / 163 val frames after stride-3 sampling) and
`scripts/train_yolo_seg.py` fine-tunes `yolov8n-seg.pt` on it. See
[TRAINING.md](TRAINING.md) for download links, commands and limitations.

For your own footage you can also use the upstream training interfaces:
[SAM2 training](https://github.com/facebookresearch/sam2) or
[YOLOv8-seg](https://github.com/ultralytics/segment) with your own
images/videos + polygon masks.

## Performance presets (measured on this CPU laptop)

Benchmarked with `scripts/benchmark_segmentation.py` on 12 real traffic
frames (imgsz 640, conf 0.30, training running in parallel):

| Config | Latency | Dets/frame |
| --- | --- | --- |
| yolov8n-seg @640 (fast) | 337 ms | 9.1 |
| **yolo11s-seg @640 (high accuracy)** | **684 ms** | **10.9** |
| yolov8s-seg @640 (max recall) | 1335 ms | 12.2 |
| yolov8n-seg @416 (real-time-ish) | 178 ms | 6.2 |

ONNX (1057 ms) and OpenVINO (1799 ms) exports of yolo11s-seg measured
*slower* than PyTorch on this machine, so the PyTorch weights are the
recommended high-performance configuration:

```bash
# high accuracy (traffic types: car/motorcycle/bus/truck/person/bicycle)
python scripts/live_segment.py --source data/traffic.mp4 --loop --labels-fr \
  --model yolo11s-seg.pt --imgsz 640 --conf 0.30
# fast mode
python scripts/live_segment.py --source data/traffic.mp4 --loop --labels-fr \
  --model yolov8n-seg.pt --imgsz 416 --conf 0.30
```

## LinkedIn demo recording

`scripts/record_linkedin_segmentation.py` segments heavy-traffic clips
(Pexels, free license — busy Hanoi streets with cars, motorcycles, buses,
trucks and pedestrians) while showing them live, and encodes a
LinkedIn-ready MP4 (H.264, yuv420p, faststart, 1280px, >= 60 s):

```bash
python scripts/record_linkedin_segmentation.py --show --duration 75 \
  --source data/traffic_hanoi.mp4 data/pexels_*.mp4
# -> outputs/linkedin_traffic_segmented.mp4 (+ linkedin_traffic_segmented.json stats)
```

## Notes

- The demo clip is the public basketball video used for quick tests; any mp4
  works via `--video`.
- Everything is deterministic given the same input and thresholds in
  `config.py`.
- License: MIT (see [LICENSE](LICENSE)).
