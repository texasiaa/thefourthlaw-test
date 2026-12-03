"""Labeler models wrapped to a common interface: img_bgr -> (boxes xyxy, scores)."""
import numpy as np
import torch
from PIL import Image

COCO_VEHICLES = [2, 5, 7]  # car, bus, truck; motorcycle excluded by labeling policy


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
    """Two-wheelers are in the prompt on purpose: boxes the model assigns to them are dropped,
    instead of being absorbed into 'car'."""

    def __init__(self, model_id="IDEA-Research/grounding-dino-base",
                 prompt="car. truck. bus. motorcycle. bicycle.", drop_words=("motorcycle", "bicycle"),
                 box_thr=0.25, text_thr=0.2, device=None):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.prompt, self.drop_words = prompt, drop_words
        self.box_thr, self.text_thr = box_thr, text_thr

    @torch.no_grad()
    def __call__(self, img_bgr):
        img = Image.fromarray(np.ascontiguousarray(img_bgr[..., ::-1]))
        inputs = self.processor(images=img, text=self.prompt, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        # thresholds passed positionally: argument names differ across transformers versions
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, self.box_thr, self.text_thr, target_sizes=[img.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels"))
        keep = np.array([not any(w in str(lbl) for w in self.drop_words) for lbl in labels], dtype=bool)
        boxes = res["boxes"].cpu().numpy().astype(np.float32).reshape(-1, 4)
        scores = res["scores"].cpu().numpy().astype(np.float32)
        return boxes[keep], scores[keep]
