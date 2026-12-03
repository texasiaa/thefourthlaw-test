"""Tiled inference: split a large image into overlapping tiles, detect, merge with NMS."""

import numpy as np
import torch
from torchvision.ops import nms


def make_tiles(h, w, tile, overlap):
    stride = int(tile * (1 - overlap))
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    return [(x, y) for y in ys for x in xs]


def tiled_predict(image, predict_fn, tile=1024, overlap=0.2, iou=0.5, full_frame=True):
    """predict_fn(img_bgr) -> (boxes Nx4 xyxy float32, scores N). Returns merged boxes in full-image coords."""
    h, w = image.shape[:2]
    all_boxes, all_scores = [], []
    for x0, y0 in make_tiles(h, w, tile, overlap):
        boxes, scores = predict_fn(image[y0:y0 + tile, x0:x0 + tile])
        if len(boxes):
            all_boxes.append(boxes + np.array([x0, y0, x0, y0], dtype=np.float32))
            all_scores.append(scores)
    if full_frame:  # catches large close-up vehicles split by tile borders
        boxes, scores = predict_fn(image)
        if len(boxes):
            all_boxes.append(boxes)
            all_scores.append(scores)
    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    boxes = torch.from_numpy(np.concatenate(all_boxes)).float()
    scores = torch.from_numpy(np.concatenate(all_scores)).float()
    keep = nms(boxes, scores, iou)
    return boxes[keep].numpy(), scores[keep].numpy()
