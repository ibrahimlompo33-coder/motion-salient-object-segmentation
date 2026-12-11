"""Fuse detections with motion, then enforce temporal consistency.

Two filters run in sequence:

1. Motion gate: a YOLO box is kept only if a large enough fraction of it overlaps
   the MOG2 foreground mask, so parked cars and seated people are ignored while
   the moving players are kept.

2. Temporal consistency: a moving box is promoted to a SAM2 prompt only after the
   same object (linked frame to frame by IoU and class) has survived a few
   consecutive frames. A single-frame YOLO flicker never becomes a prompt, which
   is what removes most false positives.
"""
from . import config as cfg
from .motion import box_motion_fraction


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def moving_detections(detections, motion_mask, fill=cfg.MOTION_FILL):
    """Keep only detections whose box is sufficiently covered by motion."""
    return [d for d in detections
            if box_motion_fraction(motion_mask, d.box) >= fill]


class TemporalTracker:
    """Links moving boxes across frames and reports the ones that have been
    stable for at least `persist` frames. Deliberately tiny: greedy IoU matching
    is plenty for short clips and keeps the logic auditable."""

    def __init__(self, persist=cfg.PERSIST_FRAMES, link_iou=cfg.TRACK_IOU):
        self.persist = persist
        self.link_iou = link_iou
        self._tracks = []     # each: dict(box, cls, age, last_frame)
        self._next_id = 0

    def update(self, detections, frame_idx):
        """Advance the tracker by one frame and return the boxes of tracks that
        are currently stable (age >= persist)."""
        used = set()
        for tr in self._tracks:
            best, best_iou = None, self.link_iou
            for i, d in enumerate(detections):
                if i in used or d.cls != tr["cls"]:
                    continue
                score = iou(tr["box"], d.box)
                if score >= best_iou:
                    best, best_iou = i, score
            if best is not None:
                d = detections[best]
                used.add(best)
                tr.update(box=d.box, age=tr["age"] + 1, last_frame=frame_idx)

        for i, d in enumerate(detections):
            if i not in used:
                self._tracks.append(dict(id=self._next_id, box=d.box, cls=d.cls,
                                         age=1, last_frame=frame_idx))
                self._next_id += 1

        # drop tracks that were not seen this frame
        self._tracks = [t for t in self._tracks if t["last_frame"] == frame_idx]

        return [t["box"] for t in self._tracks if t["age"] >= self.persist]


def build_prompts(detector, masker, frame_reader, frame_paths):
    """Run the full detect-then-fuse-then-track pass over every frame.

    Returns a dict {frame_idx: [box, ...]} of stable, motion-salient boxes that
    are later handed to SAM2 as segmentation prompts.
    """
    tracker = TemporalTracker()
    prompts = {}
    for idx, path in enumerate(frame_paths):
        frame = frame_reader(path)
        mask = masker.apply(frame)
        dets = detector.detect(frame)
        moving = moving_detections(dets, mask)
        stable = tracker.update(moving, idx)
        if stable:
            prompts[idx] = [list(map(float, b)) for b in stable]
    return prompts
