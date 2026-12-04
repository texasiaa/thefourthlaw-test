"""Merge two labelers' boxes and remove typical auto-label artefacts."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torchvision.ops import box_iou

from src.tiling import make_tiles


@dataclass
class FuseConfig:
    max_box_frac: float = 0.35    # longest box side vs longest image side; larger = building / group box
    match_iou: float = 0.3        # lenient on purpose: small boxes lose IoU fast on a few pixels of offset
    yolo_only_conf: float = 0.5   # YOLO-only boxes are kept only when confident
    contain_thr: float = 0.8      # fraction of a box lying inside another one
    seam_cleanup: bool = True     # fix boxes cut by tile borders (train labels were built without it)
    seam_tile: int = 1024         # tiling used at labeling time (src.tiling.tiled_predict defaults)
    seam_overlap: float = 0.2
    seam_tol: float = 3.0         # px: a box edge this close to a tile border counts as cut
    seam_cover: float = 0.7       # a cut box this much inside a box that crosses the seam is a duplicate part
    seam_align: float = 0.5       # 1-D overlap along the seam needed to merge two halves


def tile_borders(h, w, tile, overlap):
    """Interior tile borders: {'top','bottom'} y values and {'left','right'} x values.
    A box whose top edge sits on a 'top' border may continue above it (that tile saw nothing there), etc."""
    tiles = make_tiles(h, w, tile, overlap)
    return {"top": {y for _, y in tiles} - {0}, "bottom": {y + tile for _, y in tiles} - {h},
            "left": {x for x, _ in tiles} - {0}, "right": {x + tile for x, _ in tiles} - {w}}


def seam_cleanup(boxes, scores, img_shape, cfg):
    """Fix boxes of one labeler that were cut by tile borders (tiled inference + NMS keeps a vehicle's halves).
    A box is cut on a side when that edge lies on a tile border of the matching kind. Then:
      - another box covers >= seam_cover of it and extends past the seam -> the full box exists, drop the cut one
      - a box on the other side is cut on the facing border of the neighbouring tile and lines up along
        the seam (1-D overlap >= seam_align) -> two halves of one vehicle, merge into their union
      - otherwise keep it (could be the only box of a real vehicle)
    Returns boxes, scores, {"seam_dropped", "seam_merged", "seam_kept"}."""
    h, w = img_shape[:2]
    stats = {"seam_dropped": 0, "seam_merged": 0, "seam_kept": 0}
    if len(boxes) == 0:
        return boxes, scores, stats
    borders = tile_borders(h, w, cfg.seam_tile, cfg.seam_overlap)
    tol = cfg.seam_tol
    # side -> (coordinate index, border kind, direction the hidden part lies in)
    sides = {"top": (1, "top", -1), "bottom": (3, "bottom", 1), "left": (0, "left", -1), "right": (2, "right", 1)}

    def cuts(b):
        return {s: v for s, (k, kind, _) in sides.items() for v in borders[kind] if abs(b[k] - v) <= tol}

    cut = [cuts(b) for b in boxes]
    keep = np.ones(len(boxes), bool)
    ios = box_ios(boxes, boxes)  # ios[i, j]: fraction of j inside i
    np.fill_diagonal(ios, 0)

    # 1. a box that crosses the seam already covers the cut one
    for j, c in enumerate(cut):
        for side, v in c.items():
            k, _, d = sides[side]
            crosses = boxes[:, k] * d > v * d + tol  # extends past the seam on the hidden side
            if np.any((ios[:, j] >= cfg.seam_cover) & crosses & keep):
                keep[j] = False
                stats["seam_dropped"] += 1
                break

    # 2. merge halves: j cut at a tile's top border v, i cut at the bottom border of the tile above it
    #    (v + tile * overlap region), same for left/right
    out_b, out_s = [], []
    merged = np.zeros(len(boxes), bool)
    for side_a, side_b, k_lo, k_hi in [("top", "bottom", 0, 2), ("left", "right", 1, 3)]:
        for j in np.where(keep & ~merged)[0]:
            if side_a not in cut[j] or merged[j]:
                continue
            v = cut[j][side_a]
            best, best_ov = None, cfg.seam_align
            for i in np.where(keep & ~merged)[0]:
                if i == j or side_b not in cut[i] or not (v < cut[i][side_b] <= v + cfg.seam_tile):
                    continue
                inter = min(boxes[i, k_hi], boxes[j, k_hi]) - max(boxes[i, k_lo], boxes[j, k_lo])
                union = max(boxes[i, k_hi], boxes[j, k_hi]) - min(boxes[i, k_lo], boxes[j, k_lo])
                ov = inter / max(union, 1e-6)
                if ov >= best_ov:
                    best, best_ov = i, ov
            if best is not None:
                merged[[j, best]] = True
                out_b.append(np.concatenate([np.minimum(boxes[j, :2], boxes[best, :2]),
                                             np.maximum(boxes[j, 2:], boxes[best, 2:])]))
                out_s.append(max(scores[j], scores[best]))
                stats["seam_merged"] += 1

    rest = keep & ~merged
    stats["seam_kept"] = sum(1 for j in np.where(rest)[0] if cut[j])
    boxes = np.concatenate([boxes[rest], np.array(out_b, np.float32).reshape(-1, 4)]).astype(np.float32)
    scores = np.concatenate([scores[rest], np.array(out_s, np.float32)]).astype(np.float32)
    return boxes, scores, stats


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
    """Drop group boxes (containing 2+ separate boxes) and boxes lying inside another box (vehicle parts, duplicates)."""
    n = len(boxes)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep
    ios = box_ios(boxes, boxes)
    np.fill_diagonal(ios, 0)
    inside = ios >= thr                 # inside[i, j]: box j lies inside box i
    # group box: holds 2+ boxes that are separate from each other (two vehicles); overlapping parts of one
    # vehicle (cab + cab front inside a semi) don't count
    nested = np.maximum(ios, ios.T) >= 0.5
    for i in np.where(inside.sum(axis=1) >= 2)[0]:
        inner = np.where(inside[i])[0]
        if (~nested[np.ix_(inner, inner)] & ~np.eye(len(inner), dtype=bool)).any():
            keep[i] = False
    for i in range(n):
        if keep[i]:
            keep[inside[i] & keep] = False
    return keep


def fuse(gd, yo, img_shape, cfg=FuseConfig()):
    """gd, yo: (boxes Nx4, scores N). Grounding DINO is primary, YOLO adds confident boxes DINO missed.
    Returns boxes, scores, sources ('both' | 'gdino' | 'yolo'), stats."""
    long_side = max(img_shape[:2])
    (gb, gs), (yb, ys) = gd, yo
    stats = {}
    if cfg.seam_cleanup:  # before containment: a seam strip inside a full box makes it look like a group box
        gb, gs, st_g = seam_cleanup(gb, gs, img_shape, cfg)
        yb, ys, st_y = seam_cleanup(yb, ys, img_shape, cfg)
        stats.update({k: st_g[k] + st_y[k] for k in st_g})
    gm, ym = size_mask(gb, long_side, cfg.max_box_frac), size_mask(yb, long_side, cfg.max_box_frac)
    stats["too_large"] = int((~gm).sum() + (~ym).sum())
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
