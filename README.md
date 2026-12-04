# Aerial vehicle detection — test task

A 459,766-parameter vehicle detector for drone video. Labels come from two pretrained models, checked by hand;
the detector is trained from scratch and evaluated per range band on two held-out clips.

**Submission contents:**
- Code: `scripts/0_…` to `9_…` (pipeline, run in order) and `src/` (shared modules)
- Weights: `weights/best.pt` (459,766 parameters, 1.4 MB)
- Eval frames with predictions vs ground truth: `docs/eval_frames/`
- Video of the detector on both eval clips: `docs/eval_detections.mp4`
  (green = hit, red = false alarm, yellow = missed vehicle, gray = ignored, beyond 400 m)
- Eval metrics: `docs/eval_metrics.json`; train-label review report: `docs/train_calibration_report.json`
- Eval ground-truth review decisions: `review/eval_tracks/`

| | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate | 0.51 | 0.04 |
| Precision | 0.41 | 0.09 |
| False alarms / min | 1954 | 306 |
| Time to first detection, median | 0.0 s | 1.9 s |

mAP@0.5: **0.29**. Near vehicles are found as soon as they appear, with many false alarms; far vehicles are
mostly missed. See [Results](#results).

## Data

| Role | Clip | Scene | Resolution | Sampled | Frames |
|---|---|---|---|---|---|
| train | 8968356 | highway interchange | 1920×1080 | 3 fps | 58 |
| train | 5382494 | rural highway | 3840×2160 | 3 fps | 94 |
| train | 8457857 | highway | 3840×2160 | 3 fps | 51 |
| train | 3405804 | urban intersection | 3840×2160 | 3 fps | 74 |
| eval | 32179597 | city highway | 2160×3840 | 10 fps | 306 |
| eval (added) | [11573674](https://www.pexels.com/video/drone-footage-of-vehicles-on-road-11573674/) | long road | 1080×1920 | 10 fps | 229 |

- 8457857: frames 360–400 dropped, the camera tilts up to the horizon.
- Eval is sampled at 10 fps so time to first detection is measured to 0.1 s.
- **Rule 4:** 32179597 is shot low (median vehicle range 31 m) and has no vehicles at 200–400 m, so I added
  11573674, which looks down a long road and supplies the far band.

**Range from box size:** `range = f · L / box length`, with `f = (W/2) / tan(HFOV/2)`.

| Assumption | Value | Why / effect |
|---|---|---|
| Horizontal FOV | 82° along the long image side | typical DJI camera; the clips have no metadata |
| Vehicle length L | 4.5 m | average car; trucks read too close |
| Box length | longest box side, px | oblique views read too far |
| Resulting scale (4K) | 200 m ≈ 50 px, 400 m ≈ 25 px | expected error ±20–30% |

## Labels

No box was drawn from scratch: labels come from two pretrained models, then a person checks them.

**Vehicle** = car, van, truck or bus, moving or parked. A towed trailer is part of its vehicle.
Not vehicles: motorcycles, bicycles, roadwork equipment.

### 1. Auto-labeling
- **Models:** Grounding DINO (main) + YOLO11x COCO (second opinion). On 20 train frames YOLO missed most
  small vehicles, so DINO leads.
- **Tiles:** both run on 1024 px tiles at full resolution, so 20 px vehicles stay visible.
- **Merge and filter:** boxes from both models are merged; filters drop buildings, boxes around groups of
  cars, and boxes on parts of one vehicle.

### 2. Train labels: checked on a sample
I reviewed 8 random train frames (2 per clip) fully in CVAT and compared them with the auto-labels.

| Auto boxes | Unchanged | Fixed | Removed | Added | Vehicles after review |
|---|---|---|---|---|---|
| 335 | 197 | 24 | 114 | 15 | 236 |

Auto-labels found 94% of vehicles, but only 66% of their boxes were right, and that depended on the score:

| Boxes | Correct |
|---|---|
| both models agree, score ≥ 0.5 | 93% |
| DINO only, score < 0.3 | 23% |

**Decision:** the train set uses the 8 reviewed frames plus auto-labels with score ≥ 0.3
(estimated 77% correct, 88% of vehicles found).

### 3. Eval labels: checked per vehicle
Eval labels have to be right, but checking ~3,000 boxes frame by frame was too slow, so I checked vehicles:
1. **Track:** link the eval auto-labels into one track per vehicle across frames. This also gives each vehicle
   an identity, which time to first detection needs.
2. **Review:** check each of ~80 tracks on one image strip. An AI assistant made a first pass; I checked and
   corrected it.
3. **Save:** decisions live in `review/eval_tracks/`, so the ground truth rebuilds from the repo.

| Review change | Count |
|---|---|
| Non-vehicle tracks dropped (benches, signs, an AC unit) | 6 |
| Missed far vehicles added | 10 |
| Split tracks of one vehicle joined | 9 |
| First-appearance frames set by hand | 4 |

| Eval ground truth | Vehicles |
|---|---|
| first seen at 0–200 m | 68 |
| first seen at 200–400 m | 8 |
| beyond 400 m (ignored in scoring) | 4 |

## Training

- **Split:** 204 train / 55 val frames; val = last 20% of each train clip in time. Eval clips are never used.
- **Tiles:** frames cut into 640 px tiles at full resolution, the same as at inference (~3,000 train tiles).
- **Model** (`configs/yolo11-p2-tiny.yaml`), modified YOLO11: removed the largest-object stage (P5), added a
  small-object head (P2), narrowed to width 0.15625 → **459,766 parameters**.
- **Training:** from scratch (no pretrained weights fit this architecture), 1 h on an L4, 113 epochs;
  checkpoint with the best val score. Val mAP@0.5 0.79, computed on auto-labels, so it only ranks checkpoints.

## Eval setup

- Inference on 640 px tiles plus one full-frame pass; score threshold 0.25 (default, not tuned on eval).
- Matching rule, fixed before seeing any eval result:
  - mAP@0.5: standard, IoU ≥ 0.5
  - detection rate and precision: IoU ≥ 0.3, or for small boxes (under 32×32 px) the detection center inside
    half the box diagonal. Far boxes are 10–20 px, where a 2 px offset already breaks IoU.
  - vehicles beyond 400 m are ignored: detecting them is neither a hit nor a false alarm
- False alarms / min = false positives per minute of video. The task's FP × 60 / N_frames assumes
  1 frame per second; at our 10 fps it gives 195 and 31.
- Time to first detection = first detected frame − first frame the vehicle is visible.

## Results

| | 0–200 m | 200–400 m |
|---|---|---|
| Detection rate (GT boxes hit) | 0.51 (1196 / 2359) | 0.04 (21 / 489) |
| Precision | 0.41 (1191 / 2933) | 0.09 (26 / 299) |
| False alarms / min | 1954 | 306 |
| Vehicles detected at all | 67 / 68 | 5 / 8 |
| Time to first detection, median (mean) | 0.0 s (0.3 s) | 1.9 s (3.6 s) |
| Detected within 1 s | 61 / 68 | 2 / 8 |

Another 1346 detections are so small that they would be beyond 400 m; none matches a vehicle (tiny false
alarms and pieces of vehicles cut at tile borders).

**Video and frames:** `docs/eval_detections.mp4` (both eval clips, 10 fps) and sample frames in
`docs/eval_frames/`, made by `scripts/9_render_video.py` with the same matching and threshold as the metrics
(`docs/eval_metrics.json`). Green = detection that hit a vehicle, red = false alarm, yellow = vehicle missed
in that frame (its ground-truth box, not a detection), gray = ignored vehicle beyond 400 m.

**What the numbers say:**
- **Near:** almost every vehicle is noticed within a second, but it is lost in about half of the frames, and
  59% of detections are false.
- **Far:** most far eval vehicles are missed: 3 of 8 are never found. With 8 vehicles these numbers are
  rough.
- **Val was misleading:** mAP 0.79 on val vs 0.29 on eval. Val frames come from the same four scenes as train
  and have the same label errors, so val showed how well the model fits those scenes, not new ones.

**Causes** (checked on frames):
1. **Far misses come from the view, not the distance.** On val the same model finds 79% of 200–400 m
   vehicles (94% on the 1080p clip 8968356). In 11573674 every 200–400 m vehicle sits in a hazy strip at the
   top of the frame where the camera looks toward the horizon, the kind of view dropped from train
   (8457857, frames 360–400). The model scores them low. Some interpolated eval boxes in that strip are also
   off the vehicle.
2. **32179597 is shot much lower than any train clip:** 95% of its eval boxes are longer than 200 px, vs 7% of
   train boxes.
3. **Half-car boxes:** the train labels still contain pieces of vehicles cut at tile borders (the cleanup was
   added after training), and the detector repeats them, which costs precision.

## What next

- Use a whole held-out clip as val, so problems show up before eval.
- Relabel train with the tile-border cleanup and review far vehicles, then retrain.
- Reduce tiny false alarms (hard negatives or a minimum box size), chosen on val.
- More far-range and low-altitude footage.
- On-board cost: ~33 tiles per 4K frame; tile only the far part of the frame on a small board.

**Not done on purpose:** labeling from scratch by hand; aerial datasets (rule 3); tuning anything on eval.

**AI use:** Claude helped write code and review tools and made the first pass of the eval track review;
labeling decisions and the final review are mine.

## How to run

```bash
pip install -r requirements.txt
bash scripts/0_download_videos.sh
python scripts/1_extract_frames.py --pattern "train_*.mp4" --fps 3 --out data/train/frames
python scripts/1_extract_frames.py --pattern "eval_*.mp4" --fps 10 --out data/eval/frames
python scripts/2_autolabel.py --split data/train      # GPU
python scripts/2_autolabel.py --split data/eval
python scripts/5_build_dataset.py
python scripts/6_train.py                             # GPU, 1 h
python scripts/7_build_tracks.py --split data/eval    # applies review/eval_tracks/
python scripts/8_evaluate.py --weights runs/p2tiny_tiles640/weights/best.pt
python scripts/9_render_video.py --weights runs/p2tiny_tiles640/weights/best.pt
```

Steps 3–4 build the CVAT review package and count corrections. Side experiments: `experiments/`.
