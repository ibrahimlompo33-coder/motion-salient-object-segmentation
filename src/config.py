"""Central configuration for the motion-salient segmentation pipeline.

Keeping every tunable in one place makes the runs reproducible and the report
tables easy to regenerate.
"""
from pathlib import Path

# ---- paths ----
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FRAME_DIR = DATA / "frames"          # extracted JPEG frames, numbered 0.jpg, 1.jpg ...
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = ROOT / "checkpoints"

# ---- frame extraction ----
SCALE_FACTOR = 0.3                   # downscale to keep SAM2 memory in check
TARGET_FPS = 30                      # resample the source video to this rate

# ---- YOLOv8 detection ----
YOLO_WEIGHTS = "yolov8n.pt"          # nano model is enough for the demo video
CONF_THRESHOLD = 0.5                 # drop low-confidence detections

# ---- MOG2 background subtraction ----
MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 100
MOG2_DETECT_SHADOWS = True
MOTION_FILL = 0.15                   # min fraction of a box that must be moving

# ---- temporal consistency ----
PERSIST_FRAMES = 3                   # a track must survive this many frames
TRACK_IOU = 0.3                      # IoU to link a box to a track across frames

# ---- SAM2 ----
SAM2_CHECKPOINT = CHECKPOINT_DIR / "sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SEGMENT_LENGTH = 30                  # frames to propagate a prompt forward
