"""Merge two labelers' boxes and remove typical auto-label artefacts."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torchvision.ops import box_iou


@dataclass
class FuseConfig:
    max_box_frac: float = 0.35    # longest box side vs longest image side; larger = building / group box
    match_iou: float = 0.3        # lenient on purpose: small boxes lose IoU fast on a few pixels of offset
    yolo_only_conf: float = 0.5   # YOLO-only boxes are kept only when confident
    contain_thr: float = 0.8      # fraction of a box lying inside another one


def box_ios(a, b):
    """ios[i, j] = area(a_i ∩ b_j) / area(b_j): fraction of b_j that lies inside a_i."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_b[None, :], 1e-6)


def size_mask(boxes, long_side, max_frac):
    longest = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    return longest <= max_frac * long_side


def containment_mask(boxes, thr):
    """Drop group boxes (containing 2+ boxes) and boxes lying inside another box (vehicle parts, duplicates)."""
    n = len(boxes)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep
    ios = box_ios(boxes, boxes)
    np.fill_diagonal(ios, 0)
    inside = ios >= thr                 # inside[i, j]: box j lies inside box i
    keep &= inside.sum(axis=1) < 2      # group boxes
    for i in range(n):
        if keep[i]:
            keep[inside[i] & keep] = False
    return keep


def fuse(gd, yo, img_shape, cfg=FuseConfig()):
    """gd, yo: (boxes Nx4, scores N). Grounding DINO is primary, YOLO adds confident boxes DINO missed.
    Returns boxes, scores, sources ('both' | 'gdino' | 'yolo'), stats."""
    long_side = max(img_shape[:2])
    (gb, gs), (yb, ys) = gd, yo
    gm, ym = size_mask(gb, long_side, cfg.max_box_frac), size_mask(yb, long_side, cfg.max_box_frac)
    stats = {"too_large": int((~gm).sum() + (~ym).sum())}
    gb, gs, yb, ys = gb[gm], gs[gm], yb[ym], ys[ym]

    sources = ["gdino"] * len(gb)
    scores = gs.copy()
    matched_y = np.zeros(len(yb), dtype=bool)
    if len(gb) and len(yb):
        iou = box_iou(torch.from_numpy(gb), torch.from_numpy(yb)).numpy()
        while iou.max() >= cfg.match_iou:
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            sources[i] = "both"
            scores[i] = max(scores[i], ys[j])
            matched_y[j] = True
            iou[i, :] = -1
            iou[:, j] = -1

    extra = (~matched_y) & (ys >= cfg.yolo_only_conf)
    stats["yolo_only_low_conf"] = int(((~matched_y) & (ys < cfg.yolo_only_conf)).sum())
    boxes = np.concatenate([gb, yb[extra]]).reshape(-1, 4)
    scores = np.concatenate([scores, ys[extra]])
    sources += ["yolo"] * int(extra.sum())

    cm = containment_mask(boxes, cfg.contain_thr)
    stats["contained_or_group"] = int((~cm).sum())
    return boxes[cm], scores[cm], [s for s, k in zip(sources, cm) if k], stats


def filtered_out(gd, yo, img_shape, cfg=FuseConfig()):
    """Boxes removed by the filters (too large, contained / group), to show them to the reviewer."""
    long_side = max(img_shape[:2])
    too_large = [b[~size_mask(b, long_side, cfg.max_box_frac)] for b, _ in (gd, yo)]
    pre, _, _, _ = fuse(gd, yo, img_shape, replace(cfg, contain_thr=1.01))  # containment disabled
    kept, _, _, _ = fuse(gd, yo, img_shape, cfg)
    kept_set = {tuple(b) for b in kept.round(1)}
    contained = np.array([b for b in pre.round(1) if tuple(b) not in kept_set], np.float32).reshape(-1, 4)
    return np.concatenate(too_large + [contained])
