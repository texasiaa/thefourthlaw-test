"""Link eval auto-labels into vehicle tracks (ground-truth identities for time-to-first-detection).

Input: fused auto-labels from <split>/predictions/<clip>.json, score >= 0.3 (same cut as train labels).
Output: <split>/tracks/<clip>.json
  {"clip", "fps", "config", "tracks": [{"id", "first_time_s", "last_time_s", "first_range_m", "first_band",
    "min_range_m", "n_hits", "boxes": [{"file", "time_s", "box": xyxy, "score", "interp"}]}]}
Gaps inside a track (missed detections, up to max_gap frames) are filled by linear interpolation,
marked interp=true.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distance import band_of, box_range_m  # noqa: E402
from src.utils import pred_arrays  # noqa: E402

SCORE_THR = 0.3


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


# ---------------------------------------------------------------- pipeline

def load_frames(clip_dir, preds, frames, w, h, score_thr, gmc):
    """Yield (image or None, boxes, scores) per frame: fused boxes over the score cut, clipped to the image
    like the label files (src.utils.clip_boxes), scores kept aligned."""
    for fr in frames:
        boxes, scores = pred_arrays(preds[fr["file"]]["fused"])
        keep = scores >= score_thr
        boxes, scores = boxes[keep], scores[keep]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        ok = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        img = cv2.imread(str(clip_dir / fr["file"])) if gmc else None
        yield img, boxes[ok], scores[ok]


def track_record(tid, obs, frames, w, h):
    """One output track: observed boxes plus linearly interpolated ones in the gaps, range at first sight."""
    def entry(pos, box, score, interp):
        return {"file": frames[pos]["file"], "time_s": frames[pos]["time_s"],
                "box": [round(float(v), 1) for v in box], "score": score, "interp": interp}

    entries = []
    for k, (pos, box, score) in enumerate(obs):
        entries.append(entry(pos, box, round(score, 4), False))
        if k + 1 < len(obs):
            nxt_pos, nxt_box, _ = obs[k + 1]
            for q in range(pos + 1, nxt_pos):
                a = (q - pos) / (nxt_pos - pos)
                entries.append(entry(q, (1 - a) * box + a * nxt_box, None, True))
    ranges = box_range_m([e["box"] for e in entries], w, h)
    return {"id": tid, "first_time_s": entries[0]["time_s"], "last_time_s": entries[-1]["time_s"],
            "first_range_m": round(float(ranges[0]), 1), "first_band": band_of(float(ranges[0])),
            "min_range_m": round(float(ranges.min()), 1), "n_hits": len(obs), "boxes": entries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, default=Path("data/eval"))
    p.add_argument("--score-thr", type=float, default=SCORE_THR)
    p.add_argument("--no-gmc", action="store_true", help="no camera-motion compensation")
    args = p.parse_args()

    cfg = TrackConfig()
    out_dir = args.split / "tracks"
    out_dir.mkdir(parents=True, exist_ok=True)

    for clip_dir in sorted(d for d in (args.split / "frames").iterdir() if d.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text())
        preds = json.loads((args.split / "predictions" / f"{clip_dir.name}.json").read_text())["frames"]
        frames, w, h = meta["frames"], meta["width"], meta["height"]

        all_obs = track_clip(load_frames(clip_dir, preds, frames, w, h, args.score_thr, not args.no_gmc), cfg)
        tracks = [track_record(i, obs, frames, w, h) for i, obs in enumerate(all_obs)]
        out = {"clip": clip_dir.name, "fps": meta["effective_fps"], "score_thr": args.score_thr,
               "gmc": not args.no_gmc, "config": asdict(cfg), "tracks": tracks}
        (out_dir / f"{clip_dir.name}.json").write_text(json.dumps(out))

        n_dets = sum(int((pred_arrays(preds[fr["file"]]["fused"])[1] >= args.score_thr).sum()) for fr in frames)
        n_used = sum(t["n_hits"] for t in tracks)
        n_interp = sum(e["interp"] for t in tracks for e in t["boxes"])
        lens = np.array([t["last_time_s"] - t["first_time_s"] for t in tracks])
        bands = Counter(t["first_band"] for t in tracks)
        print(f"{clip_dir.name}: {len(tracks)} tracks from {n_dets} boxes "
              f"({n_used} in tracks, {n_dets - n_used} dropped as short/unlinked, {n_interp} interpolated); "
              f"duration s p25/p50/p90 {np.percentile(lens, [25, 50, 90]).round(1).tolist()}; "
              f"first-seen band {dict(sorted(bands.items()))}", flush=True)


if __name__ == "__main__":
    main()
