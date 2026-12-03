"""Side experiment: draw what the fusion filters keep and remove, from cached predictions (no GPU).
green = kept, blue = removed as too large, orange = removed as contained / group box.

Usage:
    python experiments/inspect_filters.py --split data/train --clip train_C_8457857 --n 4
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion import FuseConfig, fuse, size_mask  # noqa: E402


def arr(pred):
    return np.array(pred["boxes"], np.float32).reshape(-1, 4), np.array(pred["scores"], np.float32)


def draw(img, boxes, color, t=3):
    for x1, y1, x2, y2 in np.asarray(boxes).astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, default=Path("data/train"))
    p.add_argument("--clip", required=True)
    p.add_argument("--n", type=int, default=4)
    args = p.parse_args()

    cfg = FuseConfig()
    no_contain = replace(cfg, contain_thr=1.01)  # disables the containment step
    cache = json.loads((args.split / "predictions" / f"{args.clip}.json").read_text())
    names = sorted(cache["frames"])
    out = Path("data/experiments/inspect_filters")
    out.mkdir(parents=True, exist_ok=True)

    for name in [names[i] for i in np.linspace(0, len(names) - 1, args.n).round().astype(int)]:
        e = cache["frames"][name]
        gd, yo = arr(e["gdino"]), arr(e["yolo"])
        long_side = max(e["shape"])
        too_large = np.concatenate([gd[0][~size_mask(gd[0], long_side, cfg.max_box_frac)],
                                    yo[0][~size_mask(yo[0], long_side, cfg.max_box_frac)]])
        pre, _, _, _ = fuse(gd, yo, e["shape"], no_contain)
        kept, _, _, _ = fuse(gd, yo, e["shape"], cfg)
        kept_set = {tuple(b) for b in kept.round(1)}
        contained = [b for b in pre.round(1) if tuple(b) not in kept_set]

        img = cv2.imread(str(args.split / "frames" / args.clip / name))
        draw(img, kept, (0, 255, 0))
        draw(img, too_large, (255, 0, 0), 5)
        draw(img, contained, (0, 165, 255), 5)
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{name}: kept {len(kept)}, too_large {len(too_large)}, contained/group {len(contained)}")


if __name__ == "__main__":
    main()
