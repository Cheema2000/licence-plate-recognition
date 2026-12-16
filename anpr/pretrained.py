"""Wrappers around ready-made, already-trained models (no training needed).

DETECTORS (find the plate box)
  YoloPlateDetector    - YOLOv9 trained on real licence-plate photos
                         (library: open-image-models, runs with ONNX Runtime)
  ClassicalDetector    - our OpenCV edge/contour method from Step 2 (no learning at all)
  HybridDetector       - YOLO first; if it finds nothing, fall back to the classical method

READERS / OCR (turn the plate crop into text)
  FastPlateOCR         - a small transformer trained specifically on plates from
                         many countries (library: fast-plate-ocr)
  EasyOCRReader        - general-purpose OCR: CRAFT text detector + CRNN reader
                         (library: easyocr, runs with PyTorch)

Model weights are downloaded automatically the first time and cached on disk.
Every class has the same tiny interface so they can be swapped freely:
  detector.detect(bgr)  -> (box [x1, y1, x2, y2] or None, confidence)
  reader.read(crop_bgr) -> (text, confidence)
"""
import logging
import re
import warnings

import cv2
import numpy as np
import onnxruntime as ort

from .classical import detect_plate_classical

# Keep the console readable: hide library info/warning chatter (errors still show).
ort.set_default_logger_severity(3)
logging.getLogger("open_image_models").setLevel(logging.ERROR)
logging.getLogger("fast_plate_ocr").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)

_NOT_PLATE_CHAR = re.compile(r"[^A-Z0-9]")


def clean_text(text: str) -> str:
    """Keep only A-Z and 0-9 (drops spaces, dashes, padding symbols like '_')."""
    return _NOT_PLATE_CHAR.sub("", text.upper())


# ----------------------------------------------------------------- detectors
class YoloPlateDetector:
    name = "YOLOv9 (pretrained)"

    def __init__(self, model="yolo-v9-t-384-license-plate-end2end", conf=0.25):
        # The tiny 384-px model + a lowish threshold measured best on our test set
        # (bigger models were MORE strict about what a "real" plate looks like).
        # CPU provider: Apple's CoreML backend crashes on images with zero detections.
        from open_image_models import LicensePlateDetector
        self.model = LicensePlateDetector(detection_model=model, conf_thresh=conf,
                                          providers=["CPUExecutionProvider"])

    def detect(self, bgr):
        dets = self.model.predict(bgr)
        if not dets:
            return None, 0.0
        best = max(dets, key=lambda d: d.confidence)        # we assume one plate per image
        b = best.bounding_box
        H, W = bgr.shape[:2]
        return [max(0, b.x1), max(0, b.y1), min(W, b.x2), min(H, b.y2)], float(best.confidence)


class ClassicalDetector:
    name = "Classical OpenCV"

    def detect(self, bgr):
        box, score = detect_plate_classical(bgr)
        return box, score


class HybridDetector:
    name = "Hybrid (YOLO -> OpenCV)"

    def __init__(self):
        self.yolo, self.classical = YoloPlateDetector(), ClassicalDetector()

    def detect(self, bgr):
        box, conf = self.yolo.detect(bgr)
        if box is not None:
            return box, conf
        box, _ = self.classical.detect(bgr)
        return box, 0.0 if box is None else 0.5   # fixed score: the classical method has no probability


# ----------------------------------------------------------------- readers
class FastPlateOCR:
    name = "fast-plate-ocr"

    def __init__(self, model="cct-s-v2-global-model"):
        from fast_plate_ocr import LicensePlateRecognizer
        self.model = LicensePlateRecognizer(model)

    def read(self, crop_bgr):
        # OpenCV images are BGR; the model wants grayscale or RGB depending on how it was trained.
        mode = self.model.config.image_color_mode
        if mode == "grayscale":
            crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        else:
            crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pred = self.model.run_one(crop, return_confidence=True)
        probs = pred.char_probs
        conf = float(np.mean(probs)) if probs is not None and len(probs) else 0.0
        return clean_text(pred.plate), conf


class EasyOCRReader:
    name = "EasyOCR"

    def __init__(self, gpu=False):
        import easyocr
        self.model = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, crop_bgr):
        # Upscale small crops: EasyOCR's text detector struggles with tiny text.
        h = crop_bgr.shape[0]
        if h < 64:
            crop_bgr = cv2.resize(crop_bgr, None, fx=64 / h, fy=64 / h, interpolation=cv2.INTER_CUBIC)
        results = self.model.readtext(crop_bgr, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ")
        if not results:
            return "", 0.0
        results.sort(key=lambda r: min(p[0] for p in r[0]))   # read text pieces left -> right
        text = "".join(r[1] for r in results)
        return clean_text(text), float(np.mean([r[2] for r in results]))


DETECTORS = {"yolo": YoloPlateDetector, "classical": ClassicalDetector, "hybrid": HybridDetector}
READERS = {"fastplate": FastPlateOCR, "easyocr": EasyOCRReader}
