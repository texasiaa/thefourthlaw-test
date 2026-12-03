"""Labeler models wrapped to a common interface: img_bgr -> (boxes xyxy, scores)."""

import numpy as np
import torch
from PIL import Image

COCO_VEHICLES = [2, 3, 5, 7]  # car, motorcycle, bus, truck


class YoloDetector:
    def __init__(self, weights="yolo11x.pt", conf=0.15, imgsz=1024, device=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, img_bgr):
        r = self.model.predict(img_bgr, conf=self.conf, imgsz=self.imgsz, classes=COCO_VEHICLES,
                               device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32)


class GroundingDinoDetector:
    def __init__(self, model_id="IDEA-Research/grounding-dino-base", prompt="car. truck. bus.",
                 box_thr=0.25, text_thr=0.2, device=None):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.prompt, self.box_thr, self.text_thr = prompt, box_thr, text_thr

    @torch.no_grad()
    def __call__(self, img_bgr):
        img = Image.fromarray(np.ascontiguousarray(img_bgr[..., ::-1]))
        inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        # thresholds passed positionally: argument names differ across transformers versions
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, self.box_thr, self.text_thr, target_sizes=[img.size[::-1]])[0]
        return res["boxes"].cpu().numpy().astype(np.float32), res["scores"].cpu().numpy().astype(np.float32)
