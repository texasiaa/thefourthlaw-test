"""Evaluate a detector on the eval clips against the reviewed vehicle tracks (data/eval/tracks).

Matching rule (fixed before any result):
  - mAP@0.5: detection matches a GT box at IoU >= 0.5
  - detection rate / precision per range band: IoU >= 0.3, or for small GT boxes (area < 32^2 px, COCO small)
    the detection center within half the GT diagonal of the GT center
  - one-to-one per frame, detections in descending score order
  - ignore tracks (first seen > 400 m): detections on them are neither TP nor FP, the tracks are not misses
Time-to-first-detection: first frame a track's box is matched (lenient rule, score >= --conf) minus the track's
first-visible time; band = band at the first-visible frame.

    python scripts/8_evaluate.py --weights runs/p2tiny_tiles640/weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distance import band_of, box_range_m  # noqa: E402
from src.tiling import tiled_predict  # noqa: E402

BANDS = ["0-200", "200-400"]


def predict_clips(weights, clips, tile, overlap, conf, device):
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def fn(img):
        r = model.predict(img, conf=conf, imgsz=tile, device=device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32)

    out = {}
    for clip in clips:
        frames = json.load(open(ROOT / "data/eval/frames" / clip / "meta.json"))["frames"]
        out[clip] = {}
        for k, f in enumerate(frames):
            img = cv2.imread(str(ROOT / "data/eval/frames" / clip / f["file"]))
            b, s = tiled_predict(img, fn, tile=tile, overlap=overlap, full_frame=True)
            out[clip][f["file"]] = {"boxes": b.round(1).tolist(), "scores": s.round(4).tolist()}
            if k % 50 == 0:
                print(f"  {clip} {k}/{len(frames)}", flush=True)
    return out


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-6)


def match(det, gt, mode):
    """Greedy one-to-one, det sorted by score desc. Returns gt index per det (-1 = none)."""
    res = -np.ones(len(det), int)
    if not len(det) or not len(gt):
        return res
    ov = iou(det, gt)
    if mode == "strict":
        ok = ov >= 0.5
    else:
        gc, dc = (gt[:, :2] + gt[:, 2:]) / 2, (det[:, :2] + det[:, 2:]) / 2
        wh = gt[:, 2:] - gt[:, :2]
        small = wh.prod(1) < 32 ** 2
        near = np.linalg.norm(dc[:, None] - gc[None], axis=2) <= np.linalg.norm(wh, axis=1)[None] / 2
        ok = (ov >= 0.3) | (small[None] & near)
    used = np.zeros(len(gt), bool)
    for i in range(len(det)):
        cand = np.flatnonzero(ok[i] & ~used)
        if len(cand):
            j = cand[np.argmax(ov[i, cand])]
            res[i], used[j] = j, True
    return res


def frame_gt(tracks):
    """file -> (boxes, track ids, ignore flags, range_m)."""
    g = {}
    for t in tracks:
        for e in t["boxes"]:
            g.setdefault(e["file"], []).append((e["box"], t["id"], t["ignore"], e["range_m"]))
    return {f: (np.array([v[0] for v in L], np.float32), np.array([v[1] for v in L]),
                np.array([v[2] for v in L]), np.array([v[3] for v in L])) for f, L in g.items()}


def split_ignore(det, sc, gb, ign, mode):
    """Match to non-ignore GT; drop unmatched detections that match an ignore box."""
    order = np.argsort(-sc)
    det, sc = det[order], sc[order]
    keep_gt = np.flatnonzero(~ign)
    m = match(det, gb[keep_gt], mode)
    m = np.where(m >= 0, keep_gt[np.maximum(m, 0)], -1)
    if ign.any():
        free = m < 0
        mi = match(det[free], gb[ign], mode)
        drop = np.zeros(len(det), bool)
        drop[np.flatnonzero(free)[mi >= 0]] = True
        det, sc, m = det[~drop], sc[~drop], m[~drop]
    return det, sc, m


def ap(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-scores)
    tp = tp[o]
    rec = np.cumsum(tp) / n_gt
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.concatenate([[0], rec])
    return float(np.sum((r[1:] - r[:-1]) * prec))


def evaluate(preds, clips, conf):
    all_sc, all_tp, n_gt = [], [], 0
    band = {b: {"gt": 0, "hit": 0, "det": 0, "tp": 0} for b in BANDS + [">400"]}
    ttfd = []
    for clip in clips:
        meta = json.load(open(ROOT / "data/eval/frames" / clip / "meta.json"))
        frames = meta["frames"]
        T = json.load(open(ROOT / "data/eval/tracks" / f"{clip}.json"))["tracks"]
        G = frame_gt(T)
        h, w = cv2.imread(str(ROOT / "data/eval/frames" / clip / frames[0]["file"])).shape[:2]
        first_hit = {}
        for f in frames:
            p = preds[clip][f["file"]]
            det, sc = np.array(p["boxes"], np.float32).reshape(-1, 4), np.array(p["scores"], np.float32)
            gb, gid, ign, gr = G.get(f["file"], (np.zeros((0, 4), np.float32), np.zeros(0, int),
                                                 np.zeros(0, bool), np.zeros(0)))
            # mAP@0.5 over all scores
            d, s, m = split_ignore(det, sc, gb, ign, "strict")
            all_sc.append(s)
            all_tp.append(m >= 0)
            n_gt += int((~ign).sum())
            # lenient, at the operating threshold
            k = sc >= conf
            d, s, m = split_ignore(det[k], sc[k], gb, ign, "lenient")
            for j in np.flatnonzero(~ign):
                band[band_of(gr[j])]["gt"] += 1
            for j in m[m >= 0]:
                band[band_of(gr[j])]["hit"] += 1
                first_hit.setdefault(int(gid[j]), f["time_s"])
            for r, mm in zip(box_range_m(d, w, h), m):
                b = band_of(r)
                band[b]["det"] += 1
                band[b]["tp"] += int(mm >= 0)
        for t in T:
            if not t["ignore"]:
                hit = first_hit.get(t["id"])
                ttfd.append({"clip": clip, "id": t["id"], "band": t["first_band"],
                             "ttfd_s": None if hit is None else round(hit - t["first_time_s"], 2)})
    res = {"mAP50": ap(np.concatenate(all_sc), np.concatenate(all_tp).astype(float), n_gt), "conf": conf,
           "bands": {}, "ttfd": {}}
    for b, v in band.items():
        res["bands"][b] = {"gt_boxes": v["gt"], "det_rate": v["hit"] / max(v["gt"], 1),
                           "dets": v["det"], "precision": v["tp"] / max(v["det"], 1)}
    for b in BANDS:
        x = [t["ttfd_s"] for t in ttfd if t["band"] == b]
        got = [v for v in x if v is not None]
        res["ttfd"][b] = {"tracks": len(x), "detected": len(got),
                          "median_s": float(np.median(got)) if got else None,
                          "mean_s": float(np.mean(got)) if got else None,
                          "within_1s": sum(v <= 1.0 for v in got)}
    res["per_track"] = ttfd
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--clips", nargs="+", default=["eval_32179597", "eval_11573674"])
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--conf", type=float, default=0.25, help="operating threshold for rates and TTFD")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or args.weights.parents[1] / "eval"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "preds.json"
    if cache.exists():
        preds = json.load(open(cache))
    else:  # low conf so mAP sees the full PR curve
        preds = predict_clips(args.weights, args.clips, args.tile, args.overlap, 0.01, args.device)
        json.dump(preds, open(cache, "w"))
    res = evaluate(preds, args.clips, args.conf)
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    print(f"mAP@0.5 {res['mAP50']:.3f}   (rates / TTFD at score >= {args.conf})")
    for b, v in res["bands"].items():
        print(f"  {b:>8}: det rate {v['det_rate']:.3f} of {v['gt_boxes']} GT boxes, "
              f"precision {v['precision']:.3f} of {v['dets']} dets")
    for b, v in res["ttfd"].items():
        print(f"  TTFD {b}: {v['detected']}/{v['tracks']} tracks detected, median {v['median_s']} s, "
              f"mean {v['mean_s'] and round(v['mean_s'], 2)} s, within 1 s {v['within_1s']}")


if __name__ == "__main__":
    main()
