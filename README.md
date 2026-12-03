# Aerial vehicle detection — test task

## Data
- 4 train clips (A–D), 1 eval clip (32179597, portrait 2160x3840, 30 s, 30 fps)
- Frames: train at 3 fps, eval at 10 fps (finer timing for time-to-first-detection)
- Full resolution kept at extraction; downscaling happens only at training time

- 204 train / 55 val frames, 5155 / 1636 boxes; val = last 20% of each clip in time, 1 s gap dropped
- Range bands (train): 0-200 m 2790, 200-400 m 1821, >400 m 544 boxes
- Labels: 8 reviewed calibration frames + auto-labels with score >= 0.3 elsewhere
- Excluded: clip C frames 360-400 (camera pitched up to the horizon)

## How to run
pip install -r requirements.txt
bash scripts/0_download_videos.sh
python scripts/1_extract_frames.py --pattern "train_*.mp4" --fps 3 --out data/train/frames
python scripts/1_extract_frames.py --pattern "eval_*.mp4" --fps 10 --out data/eval/frames

## Labels

## Training

## Eval setup

## Results

## What next
