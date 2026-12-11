"""Overlay masks / boxes on frames and write an output video.

Kept separate from the model code so the visualisation style can change without
touching the pipeline.
"""
import cv2
import numpy as np

# a small fixed palette so the same object keeps the same colour across frames
_PALETTE = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
            (255, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255)]


def _colour(i):
    return _PALETTE[i % len(_PALETTE)]


def draw_boxes(frame, boxes, colour=(0, 0, 255), thickness=2):
    out = frame.copy()
    for b in boxes:
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)
    return out


def overlay_mask(frame, mask, colour, alpha=0.5):
    """Blend a single boolean mask onto `frame` in `colour`."""
    out = frame.copy()
    m = mask.astype(bool)
    if m.shape[:2] != frame.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    tint = np.zeros_like(frame)
    tint[:] = colour
    out[m] = cv2.addWeighted(frame, 1 - alpha, tint, alpha, 0)[m]
    return out


def overlay_frame_masks(frame, obj_masks):
    """Overlay every {obj_id: mask} on the frame with a stable colour per id."""
    out = frame.copy()
    for oid, mask in obj_masks.items():
        out = overlay_mask(out, mask, _colour(int(oid)))
    return out


def write_video(frame_paths, segments, out_path, fps=30):
    """Write an mp4 where each frame carries its overlaid masks (if any)."""
    first = cv2.imread(str(frame_paths[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    for idx, path in enumerate(frame_paths):
        frame = cv2.imread(str(path))
        if idx in segments:
            frame = overlay_frame_masks(frame, segments[idx])
        writer.write(frame)
    writer.release()
    return out_path
