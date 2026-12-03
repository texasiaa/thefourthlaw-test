"""Side experiment: parameter count of the tiny detector for several width multipliers (limit: 500k).

Usage:
    python experiments/model_size.py
"""
import yaml
from ultralytics.nn.tasks import DetectionModel

cfg = yaml.safe_load(open("configs/yolo11-p2-tiny.yaml"))
for width in [0.25, 0.1875, 0.15625, 0.125]:
    d = dict(cfg, scales={"t": [0.50, width, 1024]}, scale="t")
    model = DetectionModel(d, ch=3, nc=1, verbose=False)
    n = sum(p.numel() for p in model.parameters())
    print(f"width {width:<8} params {n:>9,}  {'OK' if n < 500_000 else 'over limit'}")
