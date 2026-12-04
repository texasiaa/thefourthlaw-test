"""Compare reviewed labels with auto-labels: correction counts (rule 2) and auto-label quality per box group.

Box groups are (source, score bin), source = both | gdino | yolo. Precision of a group = share of its
auto boxes that survived review. Missing vehicles are traced back to where the reviewer found them:
restored from 'maybe_missed', restored from 'filtered', or drawn from scratch (missed by everything).

Usage:
    python scripts/4_count_corrections.py --split data/train --mode calibration \
        --reviewed data/train/review/calibration/reviewed_yolo11.zip
"""
import argparse
import importlib.util
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fusion import FuseConfig, filtered_out  # noqa: E402
from src.utils import pred_arrays  # noqa: E402

_spec = importlib.util.spec_from_file_location("flag", ROOT / "scripts" / "3_flag_suspicious.py")
flag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flag)

SCORE_BINS = [0.0, 0.3, 0.4, 0.5, 1.01]
UNCHANGED_IOU = 0.9


def score_bin(s):
    for lo, hi in zip(SCORE_BINS[:-1], SCORE_BINS[1:]):
        if lo <= s < hi:
            return f"{lo:.1f}+" if hi > 1 else f"{lo:.1f}-{hi:.1f}"
    return "?"


def read_cvat_yolo_zip(path):
    """-> {image_stem: [(label, cx, cy, w, h), ...]} in normalized coords."""
    out = {}
    with zipfile.ZipFile(path) as z:
        names_file = next(n for n in z.namelist() if n.endswith("obj.names"))
        labels = [s.strip() for s in z.read(names_file).decode().splitlines() if s.strip()]
        for n in z.namelist():
            if "obj_train_data/" in n and n.endswith(".txt"):
                rows = []
                for line in z.read(n).decode().splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        rows.append((labels[int(parts[0])], *map(float, parts[1:])))
                out[Path(n).stem] = rows
    return out


def to_xyxy(cx, cy, bw, bh, w, h):
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def greedy_match(a, b, thr):
    """One-to-one matching by IoU, best pairs first. Returns [(i, j, iou)]."""
    if len(a) == 0 or len(b) == 0:
        return []
    iou = box_iou(torch.from_numpy(np.asarray(a, np.float32)), torch.from_numpy(np.asarray(b, np.float32))).numpy()
    pairs = []
    while iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((int(i), int(j), float(iou[i, j])))
        iou[i, :] = -1
        iou[:, j] = -1
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--mode", default="calibration")
    p.add_argument("--reviewed", type=Path, required=True, help="CVAT export, YOLO 1.1 zip")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg = FuseConfig()
    sample = json.loads((args.split / "review" / args.mode / "sample.json").read_text())
    reviewed = read_cvat_yolo_zip(args.reviewed)
    caches = {}
    totals, groups, drawn_sizes = Counter(), defaultdict(Counter), []

    for name in sample:
        clip = Path(name).stem.rsplit("_", 1)[0]
        if clip not in caches:
            caches[clip] = json.loads((args.split / "predictions" / f"{clip}.json").read_text())
        e = caches[clip]["frames"][name]
        h, w = e["shape"]
        auto = np.array(e["fused"]["boxes"], np.float32).reshape(-1, 4)
        scores, sources = e["fused"]["scores"], e["fused"]["sources"]

        rows = reviewed.get(Path(name).stem, [])
        gt = np.array([to_xyxy(*r[1:], w, h) for r in rows if r[0] == "vehicle"], np.float32).reshape(-1, 4)
        totals["unresolved_labels"] += sum(r[0] != "vehicle" for r in rows)

        pairs = greedy_match(auto, gt, cfg.match_iou)
        matched_auto = {i: iou for i, _, iou in pairs}
        matched_gt = {j for _, j, _ in pairs}
        for i in range(len(auto)):
            g = groups[(sources[i], score_bin(scores[i]))]
            g["total"] += 1
            if i in matched_auto:
                g["kept"] += 1
                totals["unchanged" if matched_auto[i] >= UNCHANGED_IOU else "fixed"] += 1
            else:
                totals["removed"] += 1

        # trace vehicles missing from the auto-labels back to the review hints
        missing = gt[[j for j in range(len(gt)) if j not in matched_gt]]
        mm = flag.maybe_missed(e, cfg)
        flt = filtered_out(pred_arrays(e["gdino"]), pred_arrays(e["yolo"]), e["shape"], cfg)
        for key, cand in (("restored_maybe_missed", mm), ("restored_filtered", flt)):
            hit = greedy_match(missing, cand, cfg.match_iou)
            totals[key] += len(hit)
            missing = missing[sorted(set(range(len(missing))) - {i for i, _, _ in hit})]
        totals["drawn_new"] += len(missing)
        drawn_sizes += np.maximum(missing[:, 2] - missing[:, 0], missing[:, 3] - missing[:, 1]).tolist()

        totals["auto_boxes"] += len(auto)
        totals["reviewed_vehicles"] += len(gt)
        totals["shown_maybe_missed"] += len(mm)
        totals["shown_filtered"] += len(flt)

    t = totals
    kept = t["unchanged"] + t["fixed"]
    report = {
        "frames": len(sample),
        "counts": dict(t),
        "auto_precision": round(kept / max(t["auto_boxes"], 1), 3),
        "auto_recall": round(kept / max(t["reviewed_vehicles"], 1), 3),
        "filtered_restore_rate": round(t["restored_filtered"] / max(t["shown_filtered"], 1), 3),
        "maybe_missed_restore_rate": round(t["restored_maybe_missed"] / max(t["shown_maybe_missed"], 1), 3),
        "drawn_new_median_px": float(np.median(drawn_sizes)) if drawn_sizes else None,
        "groups": {f"{s}|{b}": {"kept": c["kept"], "total": c["total"],
                                "precision": round(c["kept"] / c["total"], 3)}
                   for (s, b), c in sorted(groups.items())},
    }

    print(f"frames: {report['frames']}")
    print(f"auto boxes {t['auto_boxes']} -> reviewed vehicles {t['reviewed_vehicles']}")
    print(f"  unchanged {t['unchanged']}, fixed {t['fixed']}, removed {t['removed']}")
    print(f"  added: restored maybe_missed {t['restored_maybe_missed']}/{t['shown_maybe_missed']}, "
          f"restored filtered {t['restored_filtered']}/{t['shown_filtered']}, drawn new {t['drawn_new']} "
          f"(median {report['drawn_new_median_px']} px)")
    if t["unresolved_labels"]:
        print(f"  WARNING: {t['unresolved_labels']} boxes still labeled maybe_missed/filtered (treated as not vehicle)")
    print(f"auto-label precision {report['auto_precision']}, recall {report['auto_recall']}")
    print("precision by group (source | score):")
    for k, v in report["groups"].items():
        print(f"  {k:14s} {v['kept']:4d}/{v['total']:4d} = {v['precision']:.2f}")

    out = args.out or ROOT / "docs" / f"{args.split.name}_{args.mode}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
