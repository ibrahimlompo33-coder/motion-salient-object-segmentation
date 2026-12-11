# Training a vehicle segmenter on real video data (DAVIS 2017)

This project ships with a ready-to-run fine-tuning path for **rolling
vehicles in video**, built on real annotated data — not synthetic samples.

## Data: DAVIS 2017 (480p), CC BY-NC 4.0

- Video object segmentation benchmark: https://davischallenge.org/davis2017/code.html
- Train/val archive: `DAVIS-2017-trainval-480p.zip` (794 MB, direct download)
- Semantics archive: `DAVIS-2017_semantics-480p.zip` (22 MB) — gives the
  category of every annotated instance (`davis_semantics.json` +
  `categories.json`), which is how vehicle instances are selected reliably
  instead of guessing from sequence names.
- License: **CC BY-NC 4.0** (non-commercial). The data is downloaded locally
  into `data/` (gitignored) and is **never redistributed** in this repo.

Vehicle selection: categories whose super-category is `vehicle`, minus
airplane / bicycle / boat / helicopter / stroller / wheelchair. That yields
22 sequences using the official DAVIS split (**train**: bus, car-turn,
classic-car, crossing, drift-turn, motocross-bumps, motorbike, night-race,
rallye, scooter-board, scooter-gray, stunt, tractor-sand, train —
**val**: car-roundabout, car-shadow, drift-chicane, drift-straight,
mbike-trick, motocross-jump, scooter-black, soapbox).

## Prepare the dataset (YOLO-seg, single class `vehicle`)

```bash
mkdir -p data/raw
curl -L -o data/raw/DAVIS-2017-trainval-480p.zip \
  https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
curl -L -o data/raw/DAVIS-2017_semantics-480p.zip \
  https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017_semantics-480p.zip

python scripts/prepare_davis_vehicles.py --stride 3
```

The script samples every 3rd frame (24 fps -> 8 fps), converts each vehicle
instance mask to a normalized polygon (largest external contour), and writes
`data/davis_vehicles_yolo/dataset.yaml`. Result of the reference run:
**316 train frames / 421 vehicle instances, 163 val frames / 163 instances**
(official sequence split, so no frame leakage between train and val).

## Fine-tune YOLOv8n-seg

```bash
pip install -r requirements-training.txt

# CPU laptop defaults (what was used to start the first run):
python scripts/train_yolo_seg.py --epochs 30 --imgsz 320 --batch 8 --device cpu

# On a GPU, go bigger:
python scripts/train_yolo_seg.py --epochs 50 --imgsz 640 --batch 16 --device 0
```

Weights and curves land in `runs/segment/davis-vehicles-seg/weights/`
(`best.pt` / `last.pt`, gitignored — publish them as a release asset).

## Known limitations

- Motorcycle/scooter masks exclude the rider (separate DAVIS instances), so
  those polygons are the largest contour only.
- DAVIS vehicles are mostly large and centred; for traffic-camera footage,
  add a traffic-specific source next (e.g. BDD100K / Cityscapes / COCO
  vehicle instances) and re-run the same two scripts.
