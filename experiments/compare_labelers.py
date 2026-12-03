"""Side experiment: compare candidate auto-labelers on a small sample of TRAIN frames.
Eval frames are never used here (rule 1).

Usage:
    python experiments/compare_labelers.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detectors import GroundingDinoDetector, YoloDetector  # noqa: E402
from src.tiling import tiled_predict  # noqa: E402


def sample_frames(frames_root, per_clip):
    out = []
    for clip_dir in sorted(p for p in frames_root.iterdir() if p.is_dir()):
        files = sorted(clip_dir.glob("*.jpg"))
        idx = np.linspace(0, len(files) - 1, per_clip).round().astype(int)
        out += [files[i] for i in idx]
    return out


def count_matches(a, b, iou_thr=0.5):
    """Greedy one-to-one matching by IoU; returns number of matched pairs."""
    if len(a) == 0 or len(b) == 0:
        return 0
    iou = box_iou(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    matched = 0
    while iou.size and iou.max() >= iou_thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        matched += 1
        iou[i, :] = -1
        iou[:, j] = -1
    return matched


def draw(img, boxes, color):
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, default=Path("data/train/frames"))
    p.add_argument("--out", type=Path, default=Path("data/experiments/labeler_comparison"))
    p.add_argument("--per-clip", type=int, default=5)
    p.add_argument("--tile", type=int, default=1024)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    detectors = {"yolo": YoloDetector(), "gdino": GroundingDinoDetector()}
    rows = []
    for f in sample_frames(args.frames, args.per_clip):
        img = cv2.imread(str(f))
        preds = {name: tiled_predict(img, det, tile=args.tile) for name, det in detectors.items()}
        by, bg = preds["yolo"][0], preds["gdino"][0]
        both = count_matches(by, bg)

        vis = img.copy()
        draw(vis, by, (0, 255, 0))   # green = YOLO
        draw(vis, bg, (0, 0, 255))   # red = Grounding DINO
        cv2.imwrite(str(args.out / f.name), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

        row = {"frame": f.name, "yolo": len(by), "gdino": len(bg), "both": both,
               "only_yolo": len(by) - both, "only_gdino": len(bg) - both}
        rows.append(row)
        print(row)

    totals = {k: sum(r[k] for r in rows) for k in ["yolo", "gdino", "both", "only_yolo", "only_gdino"]}
    print("TOTAL", totals)
    (args.out / "summary.json").write_text(json.dumps({"frames": rows, "totals": totals}, indent=2))


if __name__ == "__main__":
    main()
