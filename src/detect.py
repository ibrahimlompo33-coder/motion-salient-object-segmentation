"""YOLOv8 object detection wrapper.

Thin layer over Ultralytics YOLO that returns detections in a plain, framework
free form (a list of Detection namedtuples) so the rest of the pipeline never
has to know about the YOLO result object.
"""
from collections import namedtuple
from ultralytics import YOLO
from . import config as cfg

Detection = namedtuple("Detection", ["box", "conf", "cls", "name"])


class Detector:
    def __init__(self, weights=cfg.YOLO_WEIGHTS, conf=cfg.CONF_THRESHOLD):
        self.model = YOLO(weights)
        self.conf = conf
        self.names = self.model.names

    def detect(self, frame):
        """Run YOLOv8 on a single BGR frame and return a list of Detection."""
        res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cls = int(b.cls[0])
            out.append(Detection(
                box=(x1, y1, x2, y2),
                conf=float(b.conf[0]),
                cls=cls,
                name=self.names.get(cls, str(cls)),
            ))
        return out
