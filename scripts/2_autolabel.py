"""Auto-label frames: Grounding DINO (primary) + YOLO11x (second opinion), tiled, then fused and filtered.

Per clip it writes:
  <split>/predictions/<clip>.json      raw predictions of both models + fused result (cache; input for flags)
  <split>/labels_auto/<clip>/*.txt   fused labels, YOLO format, class 0 = vehicle (kept untouched by review)

Usage:
    python scripts/2_autolabel.py --split data/train --max-frames 3   # smoke test
    python scripts/2_autolabel.py --split data/train
    python scripts/2_autolabel.py --split data/eval
    python scripts/2_autolabel.py --split data/train --fuse-only      # re-fuse from cache, no GPU
"""
import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion import FuseConfig, fuse  # noqa: E402
from src.tiling import tiled_predict  # noqa: E402


def to_yolo_lines(boxes, w, h):
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    return lines


def as_arrays(pred):
    return np.array(pred["boxes"], np.float32).reshape(-1, 4), np.array(pred["scores"], np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True, help="data/train or data/eval")
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--fuse-only", action="store_true", help="reuse cached predictions, no GPU")
    p.add_argument("--max-frames", type=int, default=None, help="per clip, for smoke tests")
    args = p.parse_args()

    cfg = FuseConfig()
    frames_root = args.split / "frames"
    cache_dir = args.split / "predictions"
    labels_root = args.split / "labels_auto"
    cache_dir.mkdir(parents=True, exist_ok=True)

    detectors = None
    if not args.fuse_only:
        from src.detectors import GroundingDinoDetector, YoloDetector
        detectors = {"gdino": GroundingDinoDetector(), "yolo": YoloDetector()}

    for clip_dir in sorted(p for p in frames_root.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text())
        frames = meta["frames"][: args.max_frames]
        cache_path = cache_dir / f"{clip_dir.name}.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {"frames": {}}
        out_dir = labels_root / clip_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        src_count, stat_count, t0 = Counter(), Counter(), time.time()
        for k, fr in enumerate(frames, 1):
            name = fr["file"]
            entry = cache["frames"].get(name)
            if entry is None:
                if detectors is None:
                    raise SystemExit(f"No cached predictions for {name}; run without --fuse-only")
                img = cv2.imread(str(clip_dir / name))
                entry = {"shape": list(img.shape[:2])}
                for model_name, det in detectors.items():
                    b, s = tiled_predict(img, det, tile=args.tile)
                    entry[model_name] = {"boxes": b.round(1).tolist(), "scores": s.round(4).tolist()}
                cache["frames"][name] = entry

            h, w = entry["shape"]
            boxes, scores, sources, stats = fuse(as_arrays(entry["gdino"]), as_arrays(entry["yolo"]), (h, w), cfg)
            entry["fused"] = {"boxes": boxes.round(1).tolist(), "scores": scores.round(4).tolist(),
                              "sources": sources, "stats": stats}
            lines = to_yolo_lines(boxes, w, h)
            (out_dir / name.replace(".jpg", ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            src_count.update(sources)
            stat_count.update(stats)

            if k % 20 == 0:
                cache_path.write_text(json.dumps(cache))
                print(f"  {clip_dir.name}: {k}/{len(frames)} frames, {(time.time() - t0) / k:.1f} s/frame", flush=True)

        cache["fuse_config"] = asdict(cfg)
        cache_path.write_text(json.dumps(cache))
        print(f"{clip_dir.name}: {len(frames)} frames, {sum(src_count.values())} boxes "
              f"{dict(src_count)}, filtered {dict(stat_count)}", flush=True)


if __name__ == "__main__":
    main()
