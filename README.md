# Aerial vehicle detection — test task

## Data
- 4 train clips (A–D), 1 eval clip (32179597, portrait 2160x3840, 30 s, 30 fps)
- Frames: train at 3 fps, eval at 10 fps (finer timing for time-to-first-detection)
- Full resolution kept at extraction; downscaling happens only at training time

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
