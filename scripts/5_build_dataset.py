"""Build the YOLO training set from auto-labels plus the reviewed calibration frames.

Labels per train frame:
  - reviewed in calibration -> the reviewed boxes
  - otherwise -> fused auto-labels with score >= 0.3 (threshold chosen on the calibration sample)
Excluded: clip C from frame 360 on (camera pitched up to the horizon, out of operating envelope).
Val split: last 20% of each clip in time, with a 1 s gap before it so near-identical neighbouring
frames don't leak across the boundary. Eval clips are never read here (rule 1).

Usage:
    python scripts/5_build_dataset.py
"""
import argparse
import importlib.util
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distance import band_of, box_range_m  # noqa: E402
from src.fusion import FuseConfig, fuse  # noqa: E402
from src.utils import clip_boxes, pred_arrays  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


autolabel = load_script("2_autolabel.py")
corrections = load_script("4_count_corrections.py")

EXCLUDE_FROM = {"train_C_8457857": 360}  # first excluded frame index per clip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, default=Path("data/train"))
    p.add_argument("--out", type=Path, default=Path("data/dataset"))
    p.add_argument("--min-score", type=float, default=0.3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--gap-s", type=float, default=1.0)
    p.add_argument("--reviewed", type=Path, default=Path("data/train/review/calibration/reviewed_yolo11.zip"))
    args = p.parse_args()

    cfg = FuseConfig()
    reviewed = corrections.read_cvat_yolo_zip(args.reviewed) if args.reviewed.exists() else {}
    if args.out.exists():
        shutil.rmtree(args.out)
    for s in ["train", "val"]:
        (args.out / "images" / s).mkdir(parents=True)
        (args.out / "labels" / s).mkdir(parents=True)

    frames_n, boxes_n, bands, per_clip = Counter(), Counter(), defaultdict(Counter), {}
    n_reviewed = n_excluded = n_gap = 0
    for cache_path in sorted((args.split / "predictions").glob("*.json")):
        clip = cache_path.stem
        cache = json.loads(cache_path.read_text())
        meta = json.loads((args.split / "frames" / clip / "meta.json").read_text())
        frames = [f for f in meta["frames"] if f["frame_idx"] < EXCLUDE_FROM.get(clip, 10**9)]
        n_excluded += len(meta["frames"]) - len(frames)
        t0, t1 = frames[0]["time_s"], frames[-1]["time_s"]
        val_start = t0 + (1 - args.val_frac) * (t1 - t0)
        clip_count = Counter()

        for fr in frames:
            if fr["time_s"] >= val_start:
                split = "val"
            elif fr["time_s"] >= val_start - args.gap_s:
                n_gap += 1
                continue
            else:
                split = "train"
            e = cache["frames"][fr["file"]]
            h, w = e["shape"]
            stem = Path(fr["file"]).stem
            if stem in reviewed:
                rows = [r for r in reviewed[stem] if r[0] == "vehicle"]
                lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for _, cx, cy, bw, bh in rows]
                boxes = np.array([corrections.to_xyxy(cx, cy, bw, bh, w, h) for _, cx, cy, bw, bh in rows],
                                 np.float32).reshape(-1, 4)
                n_reviewed += 1
            else:
                boxes, scores, _, _ = fuse(pred_arrays(e["gdino"]), pred_arrays(e["yolo"]), e["shape"], cfg)
                # clip here so range bands count exactly the boxes written to the label file
                boxes = clip_boxes(boxes[scores >= args.min_score], w, h)
                lines = autolabel.to_yolo_lines(boxes, w, h)

            (args.out / "images" / split / fr["file"]).symlink_to((args.split / "frames" / clip / fr["file"]).resolve())
            (args.out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            frames_n[split] += 1
            boxes_n[split] += len(lines)
            clip_count[split] += 1
            bands[split].update(band_of(r) for r in box_range_m(boxes, w, h))
        per_clip[clip] = dict(clip_count)

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n")
    stats = {"frames": dict(frames_n), "boxes": dict(boxes_n), "bands": {k: dict(v) for k, v in bands.items()},
             "per_clip": per_clip, "reviewed_frames_used": n_reviewed, "excluded_frames": n_excluded,
             "gap_frames_dropped": n_gap, "min_score": args.min_score}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
