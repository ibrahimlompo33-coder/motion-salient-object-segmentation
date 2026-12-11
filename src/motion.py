"""Motion cues from MOG2 background subtraction.

A YOLO detector fires on every object it recognises, moving or not. To keep only
the *moving* objects we compare each detection against a per-frame foreground
mask produced by an adaptive Gaussian-mixture background model (MOG2).
"""
import cv2
import numpy as np
from . import config as cfg


class MotionMasker:
    """Wraps cv2's MOG2 subtractor and exposes a clean binary foreground mask."""

    def __init__(self, history=cfg.MOG2_HISTORY, var_threshold=cfg.MOG2_VAR_THRESHOLD,
                 detect_shadows=cfg.MOG2_DETECT_SHADOWS):
        self.sub = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def apply(self, frame):
        """Return a uint8 {0,255} foreground mask for `frame`. Shadow pixels
        (value 127 from MOG2) are dropped, then the mask is opened to remove
        speckle noise."""
        raw = self.sub.apply(frame)
        fg = np.where(raw >= 255, 255, 0).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel)
        return fg


def box_motion_fraction(mask, box):
    """Fraction of the pixels inside `box` (x1, y1, x2, y2) that are foreground."""
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1)); y1 = max(0, int(y1))
    x2 = min(w, int(x2)); y2 = min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = mask[y1:y2, x1:x2]
    return float((region > 0).mean())
