"""End-to-end ANPR: image -> plate box (detector) -> crop -> plate text (reader)."""
import time

import cv2

from .pretrained import DETECTORS, READERS


def crop_plate(bgr, box, pad=0.05):
    """Cut the plate out with a small margin so no character edge is lost."""
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(W, x2 + px)), int(min(H, y2 + py))
    return bgr[y1:y2, x1:x2]


class PlateReader:
    def __init__(self, detector="hybrid", reader="fastplate"):
        self.detector = DETECTORS[detector]()
        self.reader = READERS[reader]()

    def __call__(self, bgr):
        """Returns {"box", "det_score", "text", "ocr_score", "ms"} for one image."""
        t0 = time.perf_counter()
        box, det_score = self.detector.detect(bgr)
        text, ocr_score = ("", 0.0)
        if box is not None:
            text, ocr_score = self.reader.read(crop_plate(bgr, box))
        return {"box": box, "det_score": det_score, "text": text, "ocr_score": ocr_score,
                "ms": (time.perf_counter() - t0) * 1000}


def draw_result(bgr, result, gt_text=None):
    img = bgr.copy()
    ok = gt_text is None or result["text"] == gt_text
    color = (0, 200, 0) if ok else (0, 0, 255)
    if result["box"] is not None:
        x1, y1, x2, y2 = result["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        label = result["text"] or "?"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(img, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    else:
        cv2.putText(img, "no plate found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if gt_text is not None:
        cv2.putText(img, f"truth: {gt_text}", (10, img.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img
