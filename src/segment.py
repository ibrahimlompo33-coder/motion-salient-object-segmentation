"""SAM2 video segmentation from box prompts.

Given the stable boxes from the fusion stage, SAM2 turns each box into a mask on
its prompt frame and then propagates that mask forward through the clip. No SAM2
weights are trained here: the boxes are the only supervision, so this is a
zero-shot use of the pretrained video predictor.
"""
import numpy as np
import torch
from . import config as cfg


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VideoSegmenter:
    def __init__(self, checkpoint=cfg.SAM2_CHECKPOINT, model_cfg=cfg.SAM2_CONFIG,
                 device=None):
        from sam2.build_sam import build_sam2_video_predictor
        self.device = device or pick_device()
        self.predictor = build_sam2_video_predictor(
            model_cfg, str(checkpoint), device=self.device)

    def segment(self, frame_dir, prompts, horizon=cfg.SEGMENT_LENGTH):
        """Run SAM2 for every prompt frame and propagate `horizon` frames ahead.

        Returns {frame_idx: {obj_id: bool_mask}} covering all segmented frames.
        """
        state = self.predictor.init_state(video_path=str(frame_dir))
        results = {}
        for start, boxes in prompts.items():
            self.predictor.reset_state(state)
            for obj_id, box in enumerate(boxes, start=1):
                self.predictor.add_new_points_or_box(
                    inference_state=state, frame_idx=start,
                    obj_id=obj_id, box=np.array(box, dtype=np.float32))

            for f_idx, obj_ids, logits in self.predictor.propagate_in_video(
                    state, start_frame_idx=start, max_frame_num_to_track=horizon):
                masks = results.setdefault(f_idx, {})
                for j, oid in enumerate(obj_ids):
                    masks[oid] = (logits[j] > 0.0).cpu().numpy().squeeze()
        return results
