#!/usr/bin/env bash
# Download source clips from Pexels into data/raw
set -euo pipefail

OUT=data/raw
mkdir -p "$OUT"

declare -A CLIPS=(
  [train_A_8968356]="https://videos.pexels.com/video-files/8968356/8968356-hd_1920_1080_30fps.mp4"
  [train_B_5382494]="https://videos.pexels.com/video-files/5382494/5382494-uhd_3840_2160_24fps.mp4"
  [train_C_8457857]="https://videos.pexels.com/video-files/8457857/8457857-uhd_3840_2160_24fps.mp4"
  [train_D_3405804]="https://videos.pexels.com/video-files/3405804/3405804-uhd_3840_2160_30fps.mp4"
  [eval_32179597]="https://videos.pexels.com/video-files/32179597/13722965_2160_3840_30fps.mp4"
  [eval_11573674]="https://videos.pexels.com/video-files/11573674/11573674-hd_1080_1920_60fps.mp4"
)

for name in "${!CLIPS[@]}"; do
  f="$OUT/$name.mp4"
  if [ -s "$f" ]; then
    echo "skip $name (already exists)"
    continue
  fi
  wget -q --show-progress -U "Mozilla/5.0" -O "$f" "${CLIPS[$name]}"
done
