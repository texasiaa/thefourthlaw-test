"""Train the tiny P2 detector on full-resolution tiles.

Step 1 (cached): cut every frame of data/dataset into overlapping tiles at native resolution, the same grid
as tiled inference (src/tiling.make_tiles), so small distant vehicles keep their pixel size.
  - a box cut by a tile border is kept (clipped) if >= --min-visible of its area is inside the tile
  - train: only --empty-frac of the tiles without boxes are kept (sky / fields dominate otherwise)
  - val: all tiles are kept, so val sees the same tiles as tiled inference
Step 2: train from scratch (custom architecture, no pretrained weights) with Ultralytics.

Usage:
    python scripts/6_train.py --time 0 --epochs 1 --fraction 0.02 --device cpu --name smoke  # CPU smoke test
    python scripts/6_train.py                    # full run, GPU: 1 h budget, stop after 40 epochs w/o improvement
    python scripts/6_train.py --rebuild-tiles                                         # after 5_build_dataset
"""
import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tiling import make_tiles  # noqa: E402
from src.utils import clip_boxes  # noqa: E402


def read_labels(path, w, h):
    """YOLO label file -> xyxy boxes in pixels."""
    rows = np.loadtxt(path, ndmin=2, dtype=np.float32) if path.stat().st_size else np.zeros((0, 5), np.float32)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def boxes_in_tile(boxes, x0, y0, tile, min_visible):
    """Boxes shifted into tile coords; boxes mostly outside the tile are dropped, the rest clipped."""
    local = boxes - np.array([x0, y0, x0, y0], np.float32)
    area = (local[:, 2] - local[:, 0]) * (local[:, 3] - local[:, 1])
    clipped = local.clip(0, tile)
    vis = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1]) / np.maximum(area, 1e-6)
    return clip_boxes(clipped[vis >= min_visible], tile, tile)


def build_tiles(src, out, tile, overlap, min_visible, empty_frac, seed):
    rng = random.Random(seed)
    if out.exists():
        shutil.rmtree(out)
    stats = {}
    for split in ["train", "val"]:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        c = Counter()
        for img_path in sorted((src / "images" / split).glob("*.jpg")):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            boxes = read_labels(src / "labels" / split / f"{img_path.stem}.txt", w, h)
            for x0, y0 in make_tiles(h, w, tile, overlap):
                tb = boxes_in_tile(boxes, x0, y0, tile, min_visible)
                if len(tb) == 0 and split == "train" and rng.random() >= empty_frac:
                    c["empty_dropped"] += 1
                    continue
                name = f"{img_path.stem}_x{x0}_y{y0}"
                cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img[y0:y0 + tile, x0:x0 + tile],
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                lines = [f"0 {(x1 + x2) / 2 / tile:.6f} {(y1 + y2) / 2 / tile:.6f} "
                         f"{(x2 - x1) / tile:.6f} {(y2 - y1) / tile:.6f}" for x1, y1, x2, y2 in tb]
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                c["tiles"] += 1
                c["empty_tiles"] += len(tb) == 0
                c["boxes"] += len(tb)
            c["frames"] += 1
        stats[split] = dict(c)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    stats["params"] = {"tile": tile, "overlap": overlap, "min_visible": min_visible,
                       "empty_frac": empty_frac, "seed": seed}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("data/dataset"))
    p.add_argument("--tiles", type=Path, default=Path("data/dataset_tiles"))
    p.add_argument("--rebuild-tiles", action="store_true")
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--min-visible", type=float, default=0.5)
    p.add_argument("--empty-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="configs/yolo11-p2-tiny.yaml")
    p.add_argument("--epochs", type=int, default=300, help="ignored when --time > 0")
    p.add_argument("--time", type=float, default=1.0,
                   help="training budget in hours; Ultralytics fits the epoch count and LR schedule to it (0 = off)")
    p.add_argument("--patience", type=int, default=40, help="stop after this many epochs without val improvement")
    p.add_argument("--batch", type=int, default=64,
                   help="= Ultralytics nominal batch (nbs 64): one optimizer step per batch, no grad accumulation")
    p.add_argument("--cache", default="disk", choices=["disk", "ram", "none"],
                   help="disk: decoded tiles saved as .npy (~1.2 MB each), skips JPEG decoding every epoch")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fraction", type=float, default=1.0, help="share of train tiles, for smoke tests")
    p.add_argument("--scale", type=float, default=0.25,
                   help="random zoom +-scale; Ultralytics default 0.5 would shrink 10 px vehicles to 5 px")
    p.add_argument("--device", default=None)
    p.add_argument("--name", default="p2tiny_tiles640")
    args = p.parse_args()

    if args.rebuild_tiles or not (args.tiles / "data.yaml").exists():
        stats = build_tiles(args.src, args.tiles, args.tile, args.overlap, args.min_visible,
                            args.empty_frac, args.seed)
        print(json.dumps(stats, indent=2))

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=str(args.tiles / "data.yaml"), imgsz=args.tile, epochs=args.epochs, time=args.time or None,
                patience=args.patience, batch=args.batch, workers=args.workers, fraction=args.fraction,
                cache=False if args.cache == "none" else args.cache, scale=args.scale, device=args.device,
                pretrained=False, seed=args.seed, project=str(ROOT / "runs"), name=args.name, exist_ok=True)


if __name__ == "__main__":
    main()
