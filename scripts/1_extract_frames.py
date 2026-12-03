"""Extract frames from videos at a fixed sampling rate and save per-clip metadata.

Usage:
    python scripts/1_extract_frames.py --pattern "train_*.mp4" --fps 3 --out data/train/frames
    python scripts/1_extract_frames.py --pattern "eval_*.mp4" --fps 10 --out data/eval/frames

Output: <out>/<clip>/<clip>_<frame_idx>.jpg + <out>/<clip>/meta.json
"""

import argparse
import json
from pathlib import Path

import cv2


# pip install opencv-python-headless
# python scripts/1_extract_frames.py --pattern "train_*.mp4" --fps 3 --out data/train/frames
# python scripts/1_extract_frames.py --pattern "eval_*.mp4" --fps 10 --out data/eval/frames


def extract(video_path: Path, out_dir: Path, target_fps: float) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / target_fps))

    clip_dir = out_dir / video_path.stem
    clip_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    idx = 0
    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            name = f"{video_path.stem}_{idx:06d}.jpg"
            cv2.imwrite(str(clip_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append({"file": name, "frame_idx": idx, "time_s": round(idx / src_fps, 3)})
        idx += 1
    cap.release()

    meta = {
        "clip": video_path.stem,
        "width": width,
        "height": height,
        "src_fps": src_fps,
        "n_src_frames": idx,
        "duration_s": round(idx / src_fps, 2),
        "sample_step": step,
        "effective_fps": round(src_fps / step, 3),
        "n_saved": len(frames),
        "frames": frames,
    }
    (clip_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/frames"))
    parser.add_argument("--fps", type=float, default=3.0, help="target sampling rate")
    parser.add_argument("--pattern", default="train_*.mp4")
    args = parser.parse_args()

    videos = sorted(args.src.glob(args.pattern))
    if not videos:
        raise SystemExit(f"No videos matching {args.pattern} in {args.src}")

    for v in videos:
        m = extract(v, args.out, args.fps)
        print(f"{m['clip']}: {m['width']}x{m['height']} @ {m['src_fps']:.2f} fps, "
              f"{m['duration_s']} s -> {m['n_saved']} frames (every {m['sample_step']})")


if __name__ == "__main__":
    main()
