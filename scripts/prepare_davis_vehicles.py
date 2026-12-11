"""Prepare a YOLO-seg vehicle dataset from DAVIS 2017 (480p).

Reads the official DAVIS train/val zip and the semantics zip directly (no
full extraction), keeps only road motor-vehicle instances (categories whose
super-category is "vehicle", minus airplane/bicycle/boat/helicopter/stroller/
wheelchair), samples every --stride-th frame, converts each instance mask to
a normalized YOLO polygon label (single class: vehicle), and writes a
Ultralytics dataset.yaml.

Dataset: DAVIS 2017, CC BY-NC 4.0 (non-commercial) - download it from
https://davischallenge.org/davis2017/code.html ; the data itself is never
committed to this repository (data/ is gitignored).
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

EXCLUDED_CATEGORIES = {"airplane", "bicycle", "boat", "helicopter", "stroller", "wheelchair"}
MIN_AREA_PX = 200          # drop tiny/occluded slivers at 480p
APPROX_EPSILON = 2.0       # approxPolyDP epsilon (pixels, 480p)


def load_vehicle_ids(sem_zip_path):
    """seq -> set of instance ids (ints) whose category is a road vehicle."""
    with zipfile.ZipFile(sem_zip_path) as z:
        cats = json.loads(z.read("DAVIS/categories.json"))
        sem = json.loads(z.read("DAVIS/davis_semantics.json"))
    vehicle_cats = {name for name, info in cats.items()
                    if info["super_category"] == "vehicle"
                    and name not in EXCLUDED_CATEGORIES}
    out = {}
    for seq, objs in sem.items():
        ids = {int(i) for i, c in objs.items() if c in vehicle_cats}
        if ids:
            out[seq] = ids
    return out


def mask_to_polygon(mask, width, height):
    """Largest external contour of a boolean mask -> normalized YOLO polygon."""
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    m = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_AREA_PX or len(contour) < 3:
        return None
    approx = cv2.approxPolyDP(contour, APPROX_EPSILON, True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    pts = []
    for x, y in approx:
        pts.append(f"{min(max(x / width, 0.0), 1.0):.5f} {min(max(y / height, 0.0), 1.0):.5f}")
    return " ".join(pts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--main-zip", default=str(root / "data/raw/DAVIS-2017-trainval-480p.zip"))
    ap.add_argument("--sem-zip", default=str(root / "data/raw/DAVIS-2017_semantics-480p.zip"))
    ap.add_argument("--out", default=str(root / "data/davis_vehicles_yolo"))
    ap.add_argument("--stride", type=int, default=3, help="keep every Nth frame (default 3)")
    args = ap.parse_args()

    vehicle_ids = load_vehicle_ids(args.sem_zip)
    out = Path(args.out)
    stats = {}

    with zipfile.ZipFile(args.main_zip) as z:
        names = set(z.namelist())
        for split in ("train", "val"):
            seqs = [l.strip() for l in
                    z.read(f"DAVIS/ImageSets/2017/{split}.txt").decode().splitlines() if l.strip()]
            seqs = [s for s in seqs if s in vehicle_ids]
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            n_frames = n_instances = 0
            for seq in seqs:
                prefix = f"DAVIS/JPEGImages/480p/{seq}/"
                frames = sorted(n for n in names if n.startswith(prefix) and n.endswith(".jpg"))
                kept = frames[:: args.stride]
                for img_name in kept:
                    stem = f"{seq}_{Path(img_name).stem}"
                    (out / "images" / split / f"{stem}.jpg").write_bytes(z.read(img_name))
                    ann_name = img_name.replace("JPEGImages", "Annotations").replace(".jpg", ".png")
                    # DAVIS masks are palette PNGs: PIL (mode P) yields raw instance ids,
                    # whereas OpenCV would decode palette colours instead of indices.
                    ann = np.array(Image.open(io.BytesIO(z.read(ann_name))))
                    h, w = ann.shape[:2]
                    lines = []
                    for oid in sorted(vehicle_ids[seq]):
                        poly = mask_to_polygon(ann == oid, w, h)
                        if poly:
                            lines.append(f"0 {poly}")
                    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    n_frames += 1
                    n_instances += len(lines)
                stats[f"{split}/{seq}"] = (len(kept),)
                print(f"[{split}] {seq}: {len(kept)} frames, vehicle ids {sorted(vehicle_ids[seq])}")
            stats[split] = (n_frames, n_instances)
            print(f"[{split}] TOTAL: {n_frames} frames, {n_instances} instances")

    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: vehicle\n"
    )
    (out / "dataset.yaml").write_text(yaml_text)
    print(f"dataset.yaml written to {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
