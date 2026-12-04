"""Small helpers shared by the pipeline scripts and experiments."""
import numpy as np


def pred_arrays(pred):
    """Cached prediction {"boxes": [...], "scores": [...]} -> (boxes Nx4 float32, scores N float32)."""
    return np.array(pred["boxes"], np.float32).reshape(-1, 4), np.array(pred["scores"], np.float32)


def clip_boxes(boxes, w, h, min_size=2.0):
    """Clip xyxy boxes to the image and drop the ones narrower or shorter than min_size px."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    keep = (boxes[:, 2] - boxes[:, 0] >= min_size) & (boxes[:, 3] - boxes[:, 1] >= min_size)
    return boxes[keep]
