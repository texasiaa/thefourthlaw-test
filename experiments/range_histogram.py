"""Side experiment: how many auto-labeled vehicles fall into each range band, per clip (rule 4 check).

Usage:
    python experiments/range_histogram.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distance import band_of, box_range_m  # noqa: E402
from src.fusion import FuseConfig, fuse  # noqa: E402


def arr(pred):
    return np.array(pred["boxes"], np.float32).reshape(-1, 4), np.array(pred["scores"], np.float32)


for split in ["data/train", "data/eval"]:
    for cache_path in sorted(Path(split, "predictions").glob("*.json")):
        cache = json.loads(cache_path.read_text())
        bands, ranges = Counter(), []
        for e in cache["frames"].values():
            boxes, scores, _, _ = fuse(arr(e["gdino"]), arr(e["yolo"]), e["shape"], FuseConfig())
            boxes = boxes[scores >= 0.3]
            h, w = e["shape"]
            r = box_range_m(boxes, w, h)
            ranges += r.tolist()
            bands.update(band_of(x) for x in r)
        q = np.percentile(ranges, [10, 50, 90]).round() if ranges else []
        print(f"{cache_path.stem:18s} {dict(sorted(bands.items()))}  range p10/p50/p90 = {list(q)} m")
