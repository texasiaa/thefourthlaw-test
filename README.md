# Aerial vehicle detection — test task

## Data
- 4 train clips (A–D), 1 eval clip (32179597, portrait 2160x3840, 30 s, 30 fps)
- Frames: train at 3 fps, eval at 10 fps (finer timing for time-to-first-detection)
- Full resolution kept at extraction; downscaling happens only at training time


- 204 train / 55 val frames, 5155 / 1636 boxes; val = last 20% of each clip in time, 1 s gap dropped
- Range bands (train): 0-200 m 2790, 200-400 m 1821, >400 m 544 boxes
- Labels: 8 reviewed calibration frames + auto-labels with score >= 0.3 elsewhere
- Excluded: clip C frames 360-400 (camera pitched up to the horizon)

### Eval range coverage (rule 4)
Auto-labels per eval clip (before review):
- 32179597: 1071 boxes at 0-200 m, 8 at 200-400 m (low altitude, median range 31 m)
- 11573674 (added, https://www.pexels.com/video/drone-footage-of-vehicles-on-road-11573674/,
  1080x1920, 23 s): 1552 at 0-200 m, 307 at 200-400 m
Both clips are evaluated together; the 200-400 m band comes almost entirely from 11573674.

## How to run
pip install -r requirements.txt
bash scripts/0_download_videos.sh
python scripts/1_extract_frames.py --pattern "train_*.mp4" --fps 3 --out data/train/frames
python scripts/1_extract_frames.py --pattern "eval_*.mp4" --fps 10 --out data/eval/frames
python scripts/2_autolabel.py --split data/eval
python scripts/7_build_tracks.py --split data/eval

## Labels

### Auto-labeling summary
Grounding DINO + YOLO11x, tiled, fused (`scripts/2_autolabel.py`). Boxes before the score >= 0.3 cut;
"removed" = dropped by the contained / group-box filter (no boxes hit the too-large filter at `max_box_frac` 0.35).
Labeling speed on GPU: 2.5-5.6 s/frame.

| clip | frames | boxes | both / gdino only / yolo only | removed |
|---|---|---|---|---|
| train_A_8968356 | 58 | 2294 | 712 / 1582 / 0 | 73 |
| train_B_5382494 | 94 | 1642 | 867 / 756 / 19 | 130 |
| train_C_8457857 | 51 | 1546 | 1317 / 220 / 9 | 542 |
| train_D_3405804 | 74 | 3774 | 1787 / 1948 / 39 | 535 |
| eval_32179597 | 306 | 1218 | 311 / 907 / 0 | 524 |
| eval_11573674 | 229 | 2138 | 1767 / 367 / 4 | 375 |

Reproduce from the cached predictions (no GPU): `python scripts/2_autolabel.py --split data/train --fuse-only`
(likewise for `data/eval`).

### Tile-seam cleanup (added after the train labels were built)
Tiled inference (1024 px tiles, 20% overlap) leaves pieces of vehicles cut by tile borders: half-cars,
vertical slivers along tile columns, wheel strips under semis. A strip inside a semi's box also made the
containment filter drop the semi as a "group box". Fix in `src/fusion.py`, run per labeler before fusion:
- a box counts as cut only when an edge lies on a tile border on the side the tile could not see
- a cut box with a full box for the same vehicle (covers >= 70% of it, crosses the seam) is dropped
- two halves cut on the facing borders of neighbouring tiles and aligned along the seam are merged
- anything else is kept, so no vehicle loses its only box; no aspect-ratio filter (trucks are 3-4:1)
- group box = contains 2+ *separate* boxes; overlapping parts of one vehicle no longer count

Effect on eval (score >= 0.3): 32179597 1079 -> 933 boxes, 11573674 1885 -> 1851; every old box still has
a counterpart except a strip under a van and an 18 px sliver at the image edge. The "lane markings" suspected
at first were all seam slivers.

**Train labels were built before this step** (old fusion). Rebuild them with
`python scripts/2_autolabel.py --split data/train --fuse-only` + `scripts/5_build_dataset.py` before retraining;
`docs/train_calibration_report.json` was also computed with the old fusion.

### Eval vehicle tracks (ground truth)
`scripts/7_build_tracks.py` links the eval auto-labels (score >= 0.3) into one track per vehicle, the
ground truth for time-to-first-detection: Hungarian on IoU of a constant-velocity prediction, center-distance
fallback for small fast boxes, camera-motion compensation (ORB + affine), 0.5 s gaps bridged and interpolated,
tracks under 5 hits and tracks nested inside another track dropped. A shape-change gate on matches was tried
and removed: it split vehicles entering at the image edge and lost their first sighting.

Human review, `review/eval_tracks/<clip>.json` (tracked in git, so the GT is reproducible from the repo;
decisions reference tracks by an anchor box because track ids change on rebuild):
- drop non-vehicles: 32179597 2 benches, 3 roadside signs, an AC unit on a stand
- add far vehicles the labelers scored under 0.3 (11573674, 10 confirmed, recovered by a second tracking pass)
- merge: a towed trailer is part of the towing vehicle (one box around both); fragments of one vehicle
  (occluded by a truck, briefly out of frame, split by the low-score pass) are joined, each with its evidence
- first-visible frame = the first frame where any part of the vehicle is visible (if it is unclear whether it
  is a vehicle, the next frame where it clearly is). Tracks starting mid-image are followed back by template
  matching (match >= 0.8, box >= 10 px); where that fails a human picks the frame (`start_at`, boxes
  extrapolated back along the track's motion, or placed by hand every 0.5 s and interpolated when the vehicle
  turns, as for one truck on 11573674)
- range of a box cut by the image border (entering / leaving) = range of the nearest whole box of the same
  track; without this, slivers at the edge read as far vehicles (3 near cars were in 200-400 m, one far car
  was beyond 400 m)
- class decisions: motorcycles are not vehicles; vehicles first seen beyond 400 m are in the GT, marked ignore

Box sources in the track files: `det` (auto-label), `interp` (gap), `back` (template matching), `manual`.

| clip | tracks | first seen 0-200 m | 200-400 m | > 400 m (ignore) |
|---|---|---|---|---|
| 32179597 | 12 | 12 | 0 | 0 |
| 11573674 | 68 | 56 | 8 | 4 |

The auto-labels are reliable for near vehicles and weak for far ones: on 11573674 most far vehicles were picked
up late or missed and needed review. Far-band numbers rest on the review more than on the labelers.

## Training

## Eval setup

### Matching rule (fixed before any eval result, rule 1)
- **mAP@0.5**: standard, a detection matches a GT box at IoU >= 0.5.
- **Detection rate and precision per range band**: a detection matches a GT box if IoU >= 0.3, or, for small
  GT boxes, if its center lies within half the GT box diagonal of the GT center. Small = COCO small object,
  area < 32^2 px in full-resolution frame pixels (Lin et al., *Microsoft COCO: Common Objects in Context*, 2014). Reason: most far GT boxes
  are 10-20 px, where a 2-3 px offset already drops IoU under 0.5.
- One-to-one matching per frame, detections in descending score order (greedy, as in COCO).
- **Ignore** tracks (first seen beyond 400 m): a detection matching one is neither a hit nor a false positive,
  and the track is not counted as missed.
- The range band of a GT box is its own range at that frame; time-to-first-detection uses the band at the
  track's first-visible frame.

## Results

## What next
