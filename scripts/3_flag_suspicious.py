"""Build CVAT review packages from auto-labels.

Mode 'calibration': a random sample of frames per clip with ALL auto boxes, for full manual review.
Comparing the reviewed sample with the auto-labels measures precision per box group (source x score),
how often the filters removed real vehicles, and how many vehicles both labelers missed.

Labels in the package:
  vehicle       fused auto-label boxes
  maybe_missed  low-confidence YOLO boxes not in the auto-labels: candidates for missed vehicles
  filtered      boxes removed by the filters (too large, contained / group): restore if a real vehicle

Output (<split>/review/<mode>/):
  images/                  upload these when creating the CVAT task
  annotations_yolo11.zip   CVAT: Actions -> Upload annotations -> format "YOLO 1.1"
  sample.json              list of sampled frames

Usage:
    python scripts/3_flag_suspicious.py --split data/train --mode calibration --per-clip 2
"""
import argparse
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion import FuseConfig, filtered_out, size_mask  # noqa: E402

LABELS = ["vehicle", "maybe_missed", "filtered"]


def arr(pred):
    return np.array(pred["boxes"], np.float32).reshape(-1, 4), np.array(pred["scores"], np.float32)


def yolo_line(cls, box, w, h):
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, x1), min(float(w), x2)
    y1, y2 = max(0.0, y1), min(float(h), y2)
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def maybe_missed(entry, cfg):
    """Low-confidence YOLO boxes that did not make it into the fused labels."""
    yb, ys = arr(entry["yolo"])
    fb = np.array(entry["fused"]["boxes"], np.float32).reshape(-1, 4)
    yb = yb[size_mask(yb, max(entry["shape"]), cfg.max_box_frac) & (ys < cfg.yolo_only_conf)]
    if len(yb) == 0 or len(fb) == 0:
        return yb
    iou = box_iou(torch.from_numpy(yb), torch.from_numpy(fb)).numpy()
    return yb[iou.max(axis=1) < cfg.match_iou]


def write_cvat_yolo_zip(path, labels_by_image):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("obj.names", "\n".join(LABELS) + "\n")
        z.writestr("obj.data", f"classes = {len(LABELS)}\ntrain = data/train.txt\n"
                               "names = data/obj.names\nbackup = backup/\n")
        z.writestr("train.txt", "".join(f"data/obj_train_data/{n}\n" for n in sorted(labels_by_image)))
        for name, lines in labels_by_image.items():
            z.writestr(f"obj_train_data/{Path(name).stem}.txt", "\n".join(lines) + ("\n" if lines else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--mode", choices=["calibration"], default="calibration")
    p.add_argument("--per-clip", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = FuseConfig()
    rng = random.Random(args.seed)
    out = args.split / "review" / args.mode
    img_out = out / "images"
    if out.exists():
        shutil.rmtree(out)
    img_out.mkdir(parents=True)

    labels_by_image, counts = {}, {name: 0 for name in LABELS}
    for cache_path in sorted((args.split / "predictions").glob("*.json")):
        clip = cache_path.stem
        cache = json.loads(cache_path.read_text())
        names = sorted(cache["frames"])
        for name in sorted(rng.sample(names, min(args.per_clip, len(names)))):
            e = cache["frames"][name]
            h, w = e["shape"]
            groups = {
                "vehicle": np.array(e["fused"]["boxes"], np.float32).reshape(-1, 4),
                "maybe_missed": maybe_missed(e, cfg),
                "filtered": filtered_out(arr(e["gdino"]), arr(e["yolo"]), e["shape"], cfg),
            }
            lines = []
            for cls, label in enumerate(LABELS):
                lines += [yolo_line(cls, b, w, h) for b in groups[label]]
                counts[label] += len(groups[label])
            labels_by_image[name] = lines
            shutil.copy(args.split / "frames" / clip / name, img_out / name)

    write_cvat_yolo_zip(out / "annotations_yolo11.zip", labels_by_image)
    (out / "sample.json").write_text(json.dumps(sorted(labels_by_image), indent=2))
    print(f"{len(labels_by_image)} frames, {counts} -> {out}")


if __name__ == "__main__":
    main()
