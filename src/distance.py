"""Range estimate from box size: pinhole camera with an assumed FOV and a reference vehicle length.

Assumptions (no EXIF in Pexels clips):
  - horizontal FOV 82 deg along the sensor's long side (typical DJI wide camera);
    portrait clips are rotated, so the FOV still refers to the long image side
  - vehicle length 4.5 m (average car); trucks and car+trailer come out too close
  - vehicle length in px = longest box side; foreshortening on oblique views makes ranges too far
"""
import math

import numpy as np

HFOV_DEG = 82.0
VEHICLE_LEN_M = 4.5
BANDS = [(0, 200), (200, 400)]


def focal_px(img_w, img_h, hfov_deg=HFOV_DEG):
    return (max(img_w, img_h) / 2) / math.tan(math.radians(hfov_deg) / 2)


def box_range_m(boxes, img_w, img_h, hfov_deg=HFOV_DEG, length_m=VEHICLE_LEN_M):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    length_px = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return focal_px(img_w, img_h, hfov_deg) * length_m / np.maximum(length_px, 1.0)


def band_of(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return f">{BANDS[-1][1]}"
