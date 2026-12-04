"""Render detector predictions against the reviewed ground truth on the eval clips: one video + sample frames.

Colors (same lenient matching and score threshold as 8_evaluate.py):
  green  = detection matched to a vehicle
  red    = false alarm
  yellow = vehicle missed in this frame
  gray   = ignored vehicle (first seen beyond 400 m)

Needs <run>/eval/preds.json written by 8_evaluate.py.

Usage:
    python scripts/9_render_video.py --weights runs/p2tiny_tiles640/weights/best.pt
Output: <run>/eval/eval_detections.mp4, docs/eval_frames/*.jpg
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "8_evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

GREEN, RED, YELLOW, GRAY, WHITE = (0, 200, 0), (0, 0, 255), (0, 220, 255), (160, 160, 160), (255, 255, 255)
LONG_SIDE = 1920  # output frames are scaled so the long side is 1920 px
EMPTY_GT = (np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, bool), np.zeros(0))


def draw_boxes(img, boxes, color, scale, thickness=2):
    for x1, y1, x2, y2 in (np.asarray(boxes, np.float32).reshape(-1, 4) * scale).astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def put_line(img, parts, y):
    """Draw text segments [(text, color), ...] left to right on one line."""
    x = 12
    for text, color in parts:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] + 18


def render_frame(img, det, scores, gt, conf, title):
    h, w = img.shape[:2]
    s = LONG_SIDE / max(h, w)
    out = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gb, _, ign, _ = gt
    keep = scores >= conf
    d, _, m = ev.split_ignore(det[keep], scores[keep], gb, ign, "lenient")
    hit = set(m[m >= 0].tolist())
    missed = [j for j in range(len(gb)) if not ign[j] and j not in hit]

    draw_boxes(out, gb[ign], GRAY, s, 1)
    draw_boxes(out, gb[missed], YELLOW, s)
    draw_boxes(out, d[m >= 0], GREEN, s)
    draw_boxes(out, d[m < 0], RED, s)

    cv2.rectangle(out, (0, 0), (out.shape[1], 80), (0, 0, 0), -1)
    put_line(out, [(title, WHITE)], 32)
    put_line(out, [(f"hit {len(hit)}", GREEN), (f"false alarm {int((m < 0).sum())}", RED),
                   (f"missed {len(missed)}", YELLOW), ("ignored", GRAY)], 66)
    return out


def fit(img, size):
    """Letterbox img into size (w, h) so all clips share one video frame size."""
    w, h = size
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--clips", nargs="+", default=["eval_32179597", "eval_11573674"])
    p.add_argument("--conf", type=float, default=0.25, help="same operating threshold as 8_evaluate.py")
    p.add_argument("--samples", type=int, default=3, help="sample frames per clip saved to docs/eval_frames")
    p.add_argument("--fps", type=float, default=10.0)
    args = p.parse_args()

    eval_dir = args.weights.parents[1] / "eval"
    preds = json.load(open(eval_dir / "preds.json"))
    video_path = eval_dir / "eval_detections.mp4"
    frames_dir = ROOT / "docs" / "eval_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    writer, size = None, None
    for clip in args.clips:
        frames = json.load(open(ROOT / "data/eval/frames" / clip / "meta.json"))["frames"]
        gt_by_frame = ev.frame_gt(json.load(open(ROOT / "data/eval/tracks" / f"{clip}.json"))["tracks"])
        picks = set(np.linspace(0, len(frames) - 1, args.samples + 2)[1:-1].round().astype(int).tolist())
        for k, f in enumerate(frames):
            img = cv2.imread(str(ROOT / "data/eval/frames" / clip / f["file"]))
            pr = preds[clip][f["file"]]
            det = np.array(pr["boxes"], np.float32).reshape(-1, 4)
            scores = np.array(pr["scores"], np.float32)
            out = render_frame(img, det, scores, gt_by_frame.get(f["file"], EMPTY_GT), args.conf,
                               f"{clip}   t = {f['time_s']:.1f} s")
            if writer is None:
                size = (out.shape[1], out.shape[0])
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
            writer.write(out if (out.shape[1], out.shape[0]) == size else fit(out, size))
            if k in picks:
                cv2.imwrite(str(frames_dir / f"{clip}_{f['time_s']:05.1f}s.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{clip}: {len(frames)} frames rendered", flush=True)
    writer.release()
    print(f"-> {video_path}\n-> {frames_dir}")


if __name__ == "__main__":
    main()
