"""Link eval auto-labels into vehicle tracks (ground-truth identities for time-to-first-detection).

Input: fused auto-labels from <split>/predictions/<clip>.json, score >= 0.3 (same cut as train labels).
Output: <split>/tracks/<clip>.json
  {"clip", "fps", "config", "tracks": [{"id", "first_time_s", "last_time_s", "first_range_m", "first_band",
    "min_range_m", "n_hits", "n_back", "ignore", "ignore_reason", "review",
    "boxes": [{"file", "time_s", "box": xyxy, "score", "range_m", "src": "det" | "back" | "manual" | "interp"}]}]}
range_m comes from box size (src.distance); a box cut by the image border takes the range of the nearest box
of the same track that lies fully inside the image.

Steps per clip:
  1. track the fused boxes over the score cut (tracker below); gaps are filled by linear interpolation
  2. review (review/eval_tracks/<clip>.json, decisions by a human): vehicles confirmed in review that only
     have boxes under the cut are recovered by a second tracking pass on those boxes; merges; drops
  3. backward extension: the auto-labels pick small far vehicles up late, so every track whose first box is
     mid-image (not at the border, not at frame 0) is followed back by template matching (src "back")
  4. first-visible frames picked by a human (review "start_at") override 3: boxes before the first track box
     are extrapolated back along the track's motion and clipped to the image (src "manual")
  5. tracks first seen beyond the last range band (> 400 m) are kept but marked ignore: a detection on them
     is neither a hit nor a false positive

Tracker (offline, per frame):
  1. camera motion: ORB features + RANSAC partial affine between consecutive frames (drone moves);
     every live track's box is warped into the new frame
  2. motion: constant center velocity in the compensated frame (EMA of the last displacements), size held
  3. association: Hungarian on 1 - IoU(predicted box, detection), IoU >= iou_gate;
     second stage for leftovers on center distance / box size < dist_gate (small fast boxes barely overlap)
  4. unmatched tracks coast up to max_gap frames; unmatched detections start new tracks
Afterwards: tracks shorter than min_hits detections are dropped (mostly flickering false positives), and so
are tracks nested inside another track on most of their frames (a part of a vehicle that has its own track).

Usage:
    python scripts/7_build_tracks.py --split data/eval
    python scripts/7_build_tracks.py --split data/eval --no-gmc   # skip camera-motion compensation (fast)
"""
import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distance import band_of, box_range_m  # noqa: E402
from src.utils import pred_arrays  # noqa: E402

SCORE_THR = 0.3
LOW_SCORE = 0.2  # under the labelers' floor (0.25): every fused box below the cut


@dataclass
class TrackConfig:
    iou_gate: float = 0.1
    dist_gate: float = 1.0      # center distance in units of sqrt(box area)
    max_gap: int = 5            # frames a track may coast without a detection (0.5 s at 10 fps)
    min_hits: int = 5           # detections a track needs to be kept
    nested_ios: float = 0.6     # a track whose box lies this much inside another track's box ...
    nested_frac: float = 0.8    # ... on this fraction of its frames is a duplicate (vehicle part), dropped
    vel_momentum: float = 0.7
    motion_scale: float = 0.25  # downscale for feature matching


# ---------------------------------------------------------------- tracker

def iou_matrix(a, b):
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-6)


class CameraMotion:
    """Affine from the previous frame to the current one (2x3, full-resolution pixels)."""

    def __init__(self, scale=0.25):
        self.scale = scale
        self.orb = cv2.ORB_create(2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev = None

    def __call__(self, img):
        gray = cv2.cvtColor(cv2.resize(img, None, fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        A = np.eye(2, 3, dtype=np.float32)
        if self.prev is not None and des is not None and self.prev[1] is not None:
            matches = self.matcher.match(self.prev[1], des)
            if len(matches) >= 10:
                src = np.float32([self.prev[0][m.queryIdx].pt for m in matches])
                dst = np.float32([kp[m.trainIdx].pt for m in matches])
                M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None and inliers.sum() >= 10:
                    A = M.astype(np.float32)
                    A[:, 2] /= self.scale  # translation back to full resolution
        self.prev = (kp, des)
        return A


def warp_boxes(boxes, A):
    """Warp xyxy boxes by a 2x3 affine; returns the axis-aligned box around the warped corners."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes
    corners = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [0, 3]], boxes[:, [2, 3]]], 1)  # N,4,2
    warped = corners @ A[:, :2].T + A[:, 2]
    return np.concatenate([warped.min(1), warped.max(1)], 1)


@dataclass
class Track:
    box: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))  # center px/frame
    gap: int = 0
    obs: list = field(default_factory=list)  # (frame_pos, box, score)

    def predicted(self):
        return self.box + np.tile(self.vel, 2)  # shift the center, keep the last observed size


def area(b):
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def associate(pred, boxes, cfg):
    """Two-stage Hungarian matching. Returns (matches [(track_i, det_j)], unmatched tracks, unmatched dets)."""
    un_t, un_d = list(range(len(pred))), list(range(len(boxes)))
    if not (len(pred) and len(boxes)):
        return [], un_t, un_d
    M = iou_matrix(pred, boxes)
    r, c = linear_sum_assignment(-M)
    ok = M[r, c] >= cfg.iou_gate
    matches = list(zip(r[ok], c[ok]))
    un_t = [i for i in un_t if i not in set(r[ok])]
    un_d = [j for j in un_d if j not in set(c[ok])]
    if un_t and un_d:
        pc = (pred[un_t, :2] + pred[un_t, 2:]) / 2
        dc = (boxes[un_d, :2] + boxes[un_d, 2:]) / 2
        size = np.sqrt(np.prod(pred[un_t, 2:] - pred[un_t, :2], 1)).clip(1)
        D = np.linalg.norm(pc[:, None] - dc[None], axis=2) / size[:, None]
        r2, c2 = linear_sum_assignment(D)
        ok2 = D[r2, c2] < cfg.dist_gate
        extra = [(un_t[i], un_d[j]) for i, j in zip(r2[ok2], c2[ok2])]
        matches += extra
        un_t = [i for i in un_t if i not in {m[0] for m in extra}]
        un_d = [j for j in un_d if j not in {m[1] for m in extra}]
    return matches, un_t, un_d


def track_clip(frames, cfg=TrackConfig()):
    """frames: iterable of (image or None, boxes Nx4, scores N), in time order.
    Image None disables camera-motion compensation for that frame.
    Returns kept tracks' observations [[(frame_pos, box[4], score), ...], ...], ordered by first frame."""
    motion = CameraMotion(cfg.motion_scale)
    live, done = [], []
    for pos, (img, boxes, scores) in enumerate(frames):
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        A = motion(img) if img is not None else np.eye(2, 3, dtype=np.float32)
        for t in live:
            t.box = warp_boxes(t.box, A)[0]
            t.vel = A[:, :2] @ t.vel

        pred = np.array([t.predicted() for t in live], np.float32).reshape(-1, 4)
        matches, un_t, un_d = associate(pred, boxes, cfg)

        for ti, di in matches:
            t = live[ti]
            step = ((boxes[di, :2] + boxes[di, 2:]) - (t.box[:2] + t.box[2:])) / 2 / (t.gap + 1)
            t.vel = cfg.vel_momentum * t.vel + (1 - cfg.vel_momentum) * step if len(t.obs) > 1 else step
            t.box, t.gap = boxes[di].copy(), 0
            t.obs.append((pos, boxes[di].copy(), float(scores[di])))
        for ti in un_t:
            t = live[ti]
            t.box, t.gap = t.predicted(), t.gap + 1
        for di in un_d:
            live.append(Track(boxes[di].copy(), obs=[(pos, boxes[di].copy(), float(scores[di]))]))

        done += [t for t in live if t.gap > cfg.max_gap]
        live = [t for t in live if t.gap <= cfg.max_gap]
    done += live

    kept = [t.obs for t in done if len(t.obs) >= cfg.min_hits]
    return sorted(drop_nested(kept, cfg), key=lambda o: o[0][0])


def drop_nested(tracks, cfg):
    """Drop tracks whose box lies inside another (longer) track's box on most of their frames."""
    by_pos = [{pos: box for pos, box, _ in obs} for obs in tracks]
    order = sorted(range(len(tracks)), key=lambda i: -len(tracks[i]))  # longer tracks absorb shorter ones
    kept = []
    for i in order:
        nested = False
        for j in kept:
            shared = [p for p in by_pos[i] if p in by_pos[j]]
            if len(shared) < cfg.nested_frac * len(by_pos[i]):
                continue
            a = np.array([by_pos[i][p] for p in shared]); b = np.array([by_pos[j][p] for p in shared])
            inter = (np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None)).prod(1)
            if (inter / np.maximum(area(a), 1e-6) >= cfg.nested_ios).mean() >= cfg.nested_frac:
                nested = True
                break
        if not nested:
            kept.append(i)
    return [tracks[i] for i in kept]


# ---------------------------------------------------------------- backward extension

@dataclass
class ExtendConfig:
    match_thr: float = 0.8      # normalized cross-correlation needed to keep following the vehicle back
    min_side: int = 10          # px; smaller templates match static background as well as the vehicle
    max_back: int = 50          # frames (5 s at 10 fps)
    min_search: int = 12        # px, search radius around the predicted position
    border: float = 2.0         # px: a box this close to the image border is entering, stop there


def touches_border(box, w, h, tol):
    return box[0] <= tol or box[1] <= tol or box[2] >= w - tol or box[3] >= h - tol


def center(b):
    b = np.asarray(b, np.float32)
    return (b[:2] + b[2:]) / 2


def extend_back(trk, read, w, h, cfg):
    """Follow a track back in time from its first box by template matching (the auto-labels pick small far
    vehicles up late). Stops when the match drops below match_thr, the box reaches the image border, or at
    frame 0. Adds boxes with src "back"; returns how many."""
    pos0 = min(trk)
    box0 = np.asarray(trk[pos0]["box"], np.float32)
    if pos0 == 0 or touches_border(box0, w, h, cfg.border):
        return 0
    det = sorted(p for p, e in trk.items() if e["src"] == "det")[:6]
    v = (center(trk[det[-1]]["box"]) - center(box0)) / max(det[-1] - pos0, 1) if len(det) > 1 else np.zeros(2)
    x1, y1, x2, y2 = np.round(box0).astype(int)
    bw, bh = x2 - x1, y2 - y1
    if min(bw, bh) < cfg.min_side:
        return 0
    tmpl = read(pos0)[y1:y2, x1:x2]
    radius = int(max(cfg.min_search, 0.5 * max(bw, bh), 2 * np.abs(v).max()))
    c, added = center(box0), 0
    for q in range(pos0 - 1, max(pos0 - cfg.max_back, 0) - 1, -1):
        pred = c - v
        sx1, sy1 = int(max(pred[0] - bw / 2 - radius, 0)), int(max(pred[1] - bh / 2 - radius, 0))
        sx2, sy2 = int(min(pred[0] + bw / 2 + radius, w)), int(min(pred[1] + bh / 2 + radius, h))
        win = read(q)[sy1:sy2, sx1:sx2]
        if win.shape[0] < bh or win.shape[1] < bw:
            break
        _, score, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED))
        if score < cfg.match_thr:
            break
        box = np.array([sx1 + mx, sy1 + my, sx1 + mx + bw, sy1 + my + bh], np.float32)
        trk[q] = {"box": box, "score": None, "src": "back", "match": round(float(score), 3)}
        added += 1
        c = center(box)
        if touches_border(box, w, h, cfg.border):
            break
    return added


def merge_duplicates(tracks, notes, min_iou=0.5, min_shared=3):
    """Two vehicles can't hold the same box at the same time: tracks overlapping on their shared frames
    (mean IoU >= min_iou over >= min_shared frames) are fragments of one vehicle (often revealed only once
    extended back) and are merged; detected boxes win over extended / interpolated ones."""
    rank = {"det": 0, "interp": 1, "back": 2, "manual": 3}
    merged = True
    while merged:
        merged = False
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                shared = sorted(set(tracks[i]) & set(tracks[j]))
                if len(shared) < min_shared:
                    continue
                ious = [iou_matrix(tracks[i][p]["box"], tracks[j][p]["box"])[0, 0] for p in shared]
                if np.mean(ious) < min_iou:
                    continue
                for p, e in tracks[j].items():
                    if p not in tracks[i] or rank[e["src"]] < rank[tracks[i][p]["src"]]:
                        tracks[i][p] = e
                notes[i] += notes[j] + [f"merged a duplicate track ({len(shared)} shared frames)"]
                del tracks[j], notes[j]
                merged = True
                break
            if merged:
                break
    return tracks, notes


def set_start(trk, start_pos, w, h):
    """Human-picked first-visible frame. Earlier than the track's first box: boxes are extrapolated back along
    the track's early motion (constant velocity, size held) and clipped to the image (a vehicle entering at
    the edge is partly outside), src "manual". Later: boxes before it are removed."""
    pos0 = min(trk)
    for q in [q for q in trk if q < start_pos]:
        del trk[q]
    if start_pos >= pos0:
        return
    early = sorted(trk)[:10]
    b0, b1 = np.asarray(trk[early[0]]["box"], np.float32), np.asarray(trk[early[-1]]["box"], np.float32)
    v = center(b1) - center(b0)
    v = v / max(early[-1] - early[0], 1)
    for q in range(start_pos, pos0):
        box = b0 - np.tile(v, 2) * (pos0 - q)
        box[[0, 2]] = box[[0, 2]].clip(0, w)
        box[[1, 3]] = box[[1, 3]].clip(0, h)
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:  # fully outside: widen to a 1 px sliver at the edge
            box[[0, 2]] = (0, 1) if box[0] <= 0 else (w - 1, w)
        trk[q] = {"box": box, "score": None, "src": "manual"}


# ---------------------------------------------------------------- review

def load_review(path):
    """Human review decisions per clip (review/eval_tracks/<clip>.json). Tracks are referenced by an anchor
    (first_file + first_box at review time), because track ids change whenever tracks are rebuilt."""
    return json.loads(path.read_text()) if path.exists() else {}


def find(tracks, frames, anchor, min_iou=0.5):
    """Index of the track holding a box that overlaps the anchor box in the anchor's frame."""
    pos = next(i for i, f in enumerate(frames) if f["file"] == anchor["first_file"])
    best, best_iou = None, min_iou
    for i, trk in enumerate(tracks):
        if pos in trk:
            iou = iou_matrix(trk[pos]["box"], anchor["first_box"])[0, 0]
            if iou >= best_iou:
                best, best_iou = i, iou
    if best is None:
        raise SystemExit(f"review anchor not found: {anchor['first_file']} {anchor['first_box']}")
    return best


def apply_review(tracks, review, frames, notes):
    """Merges and drops from the review; returns the remaining tracks and their notes."""
    gone = set()
    for m in review.get("merge", []):
        keep = find(tracks, frames, m["anchors"][str(m["keep"])])
        other = find(tracks, frames, m["anchors"][str(m["absorb"])])
        if m.get("mode") == "union":  # a towed trailer: one box around both, in every frame either is seen
            for pos, e in tracks[other].items():
                if pos in tracks[keep]:
                    a, b = np.asarray(tracks[keep][pos]["box"]), np.asarray(e["box"])
                    tracks[keep][pos] = {**tracks[keep][pos],
                                         "box": np.concatenate([np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])])}
                else:
                    tracks[keep][pos] = e
        elif m.get("mode") == "join":  # fragments of one vehicle in sequence; gaps are interpolated later
            for pos, e in tracks[other].items():
                tracks[keep].setdefault(pos, e)
        else:  # the absorbed track is the kept one's earlier part, up to absorb_until_s; the rest is dropped
            for pos, e in tracks[other].items():
                if pos not in tracks[keep] and frames[pos]["time_s"] <= m["absorb_until_s"]:
                    tracks[keep][pos] = e
        gone.add(other)
        notes[keep].append(f"merged: {m['reason']}")
    for anchor in review.get("drop", {}).values():
        gone.add(find(tracks, frames, anchor))
    return [t for i, t in enumerate(tracks) if i not in gone], [n for i, n in enumerate(notes) if i not in gone]


# ---------------------------------------------------------------- pipeline

def load_frames(clip_dir, preds, frames, w, h, score_lo, score_hi, gmc, exclude=None):
    """Yield (image or None, boxes, scores) per frame: fused boxes with score_lo <= score < score_hi, clipped
    to the image like the label files (src.utils.clip_boxes), scores kept aligned.
    exclude: {frame_pos: boxes}; boxes overlapping those (IoU >= 0.2) are skipped."""
    for pos, fr in enumerate(frames):
        boxes, scores = pred_arrays(preds[fr["file"]]["fused"])
        keep = (scores >= score_lo) & (scores < score_hi)
        boxes, scores = boxes[keep], scores[keep]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        ok = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        boxes, scores = boxes[ok], scores[ok]
        if exclude is not None and pos in exclude and len(boxes):
            free = iou_matrix(boxes, exclude[pos]).max(1) < 0.2
            boxes, scores = boxes[free], scores[free]
        img = cv2.imread(str(clip_dir / fr["file"])) if gmc else None
        yield img, boxes, scores


def to_dict(obs):
    """Tracker output [(pos, box, score)] -> {pos: {"box", "score", "src"}}."""
    return {pos: {"box": box, "score": round(score, 4), "src": "det"} for pos, box, score in obs}


def track_record(tid, trk, frames, w, h, notes):
    """One output track: its boxes plus linearly interpolated ones in the gaps (src "det" | "back" | "interp"),
    range at first sight; tracks first seen beyond the last range band are kept but marked ignore."""
    filled = dict(trk)
    ps = sorted(trk)
    for a, b in zip(ps, ps[1:]):
        for q in range(a + 1, b):
            t = (q - a) / (b - a)
            filled[q] = {"box": (1 - t) * np.asarray(trk[a]["box"]) + t * np.asarray(trk[b]["box"]),
                         "score": None, "src": "interp"}
    entries = [{"file": frames[q]["file"], "time_s": frames[q]["time_s"],
                "box": [round(float(v), 1) for v in filled[q]["box"]],
                **{k: v for k, v in filled[q].items() if k != "box"}} for q in sorted(filled)]
    # range from box size is only valid for a whole vehicle: a box cut by the image border (entering /
    # leaving) takes the range of the nearest box of the same track that lies fully inside the image
    ranges = box_range_m([e["box"] for e in entries], w, h)
    whole = np.array([not touches_border(e["box"], w, h, 2.0) for e in entries])
    if whole.any():
        idx = np.flatnonzero(whole)
        ranges = ranges[idx[np.abs(np.arange(len(entries))[:, None] - idx[None]).argmin(1)]]
    for e, r in zip(entries, ranges):
        e["range_m"] = round(float(r), 1)
    first_band = band_of(float(ranges[0]))
    ignore = first_band.startswith(">")
    return {"id": tid, "first_time_s": entries[0]["time_s"], "last_time_s": entries[-1]["time_s"],
            "first_range_m": round(float(ranges[0]), 1), "first_band": first_band,
            "min_range_m": round(float(ranges.min()), 1),
            "n_hits": sum(e["src"] == "det" for e in entries), "n_back": sum(e["src"] == "back" for e in entries),
            "n_manual": sum(e["src"] == "manual" for e in entries),
            "ignore": ignore, "ignore_reason": f"first seen at {first_band} m" if ignore else None,
            "review": notes, "boxes": entries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, default=Path("data/eval"))
    p.add_argument("--score-thr", type=float, default=SCORE_THR)
    p.add_argument("--low-score", type=float, default=LOW_SCORE,
                   help="floor of the second pass that recovers vehicles confirmed in review")
    p.add_argument("--no-gmc", action="store_true", help="no camera-motion compensation")
    p.add_argument("--review-dir", type=Path, default=ROOT / "review" / "eval_tracks",
                   help="human review decisions, <clip>.json (tracked in git: the GT must be reproducible)")
    p.add_argument("--no-review", action="store_true", help="ignore the review decisions")
    args = p.parse_args()

    cfg, ecfg = TrackConfig(), ExtendConfig()
    out_dir = args.split / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)

    for clip_dir in sorted(d for d in (args.split / "frames").iterdir() if d.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text())
        preds = json.loads((args.split / "predictions" / f"{clip_dir.name}.json").read_text())["frames"]
        frames, w, h = meta["frames"], meta["width"], meta["height"]
        review = {} if args.no_review else load_review(args.review_dir / f"{clip_dir.name}.json")

        obs = track_clip(load_frames(clip_dir, preds, frames, w, h, args.score_thr, np.inf, not args.no_gmc), cfg)
        tracks = [to_dict(o) for o in obs]
        notes = [[] for _ in tracks]

        # vehicles confirmed in review that only have boxes under the score cut: second pass on those boxes
        n_added = 0
        if review.get("add_from_low_score"):
            taken = {}
            for trk in tracks:
                for pos, e in trk.items():
                    taken.setdefault(pos, []).append(e["box"])
            taken = {k: np.array(v, np.float32) for k, v in taken.items()}
            low = [to_dict(o) for o in track_clip(load_frames(clip_dir, preds, frames, w, h, args.low_score,
                                                              args.score_thr, False, taken), cfg)]
            for a in review["add_from_low_score"]:
                tracks.append(low[find(low, frames, a)])
                notes.append([f"added from boxes under the score cut: {a['note']}"])
                n_added += 1

        tracks, notes = apply_review(tracks, review, frames, notes)

        cache = {}

        def read(pos):
            if pos not in cache:
                if len(cache) > 40:
                    cache.clear()
                cache[pos] = cv2.imread(str(clip_dir / frames[pos]["file"]))
            return cache[pos]

        for trk, n in zip(tracks, notes):
            k = extend_back(trk, read, w, h, ecfg)
            if k:
                n.append(f"extended back {k} frames by template matching")
        tracks, notes = merge_duplicates(tracks, notes)
        for st in review.get("start_at", []):  # human-picked first-visible frames, after extension and merges
            i = find(tracks, frames, st["anchor"])
            nearest = lambda t_: min(range(len(frames)), key=lambda k: abs(frames[k]["time_s"] - t_))  # noqa: E731
            set_start(tracks[i], nearest(st["time_s"]), w, h)
            if st.get("keyframes"):  # boxes placed by hand; frames between keyframes are interpolated
                kf = {nearest(k["time_s"]): np.asarray(k["box"], np.float32) for k in st["keyframes"]}
                first = min(p for p, e in tracks[i].items() if e["src"] != "manual")
                kf[first] = np.asarray(tracks[i][first]["box"], np.float32)
                ks = sorted(kf)
                for a_, b_ in zip(ks, ks[1:]):
                    for q in range(a_, b_):
                        t_ = (q - a_) / (b_ - a_)
                        tracks[i][q] = {"box": (1 - t_) * kf[a_] + t_ * kf[b_], "score": None, "src": "manual"}
            notes[i].append(f"first visible set by review: {st['time_s']} s ({st['reason']})")

        order = sorted(range(len(tracks)), key=lambda i: min(tracks[i]))
        records = [track_record(k, tracks[i], frames, w, h, notes[i]) for k, i in enumerate(order)]
        out = {"clip": clip_dir.name, "fps": meta["effective_fps"], "score_thr": args.score_thr,
               "gmc": not args.no_gmc, "config": asdict(cfg), "extend_config": asdict(ecfg),
               "review_applied": bool(review), "tracks": records}
        (out_dir / f"{clip_dir.name}.json").write_text(json.dumps(out))

        bands = Counter(r["first_band"] for r in records)
        ext = [r["n_back"] for r in records if r["n_back"]]
        print(f"{clip_dir.name}: {len(records)} tracks ({n_added} added in review, "
              f"{len(review.get('drop', {}))} dropped, {len(review.get('merge', []))} merged); "
              f"{len(ext)} extended back, median {np.median(ext) if ext else 0:.0f} frames; "
              f"first-seen band {dict(sorted(bands.items()))}; ignore {sum(r['ignore'] for r in records)}", flush=True)


if __name__ == "__main__":
    main()
