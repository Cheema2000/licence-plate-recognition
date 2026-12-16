"""STEP 3 - Load the pretrained models and watch them work on one image.

No training happens here: we download models that other people already trained
on thousands of real licence-plate photos, and use them as-is (= inference only).

  a. YOLOv9 detector   -> draws a box around the plate, with a confidence score
  b. crop              -> we cut that box out of the image
  c. two readers       -> fast-plate-ocr (plate-specialised) and EasyOCR (general text)

Output: outputs/step3_walkthrough.jpg

Run:  python step3_pretrained_models.py            (uses test image 0)
      python step3_pretrained_models.py --index 7
"""
import argparse

import cv2
import numpy as np

from anpr.config import OUTPUT_DIR
from anpr.data import load_split
from anpr.pipeline import crop_plate
from anpr.pretrained import EasyOCRReader, FastPlateOCR, YoloPlateDetector

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()

    ann = load_split("test")[args.index]
    img = cv2.imread(ann["file"])
    print(f"Image: {ann['file']}\nTruth: box {ann['bbox']}  text {ann['text']}\n")

    print("a. Loading YOLOv9 plate detector (downloads ~10 MB the first time)...")
    box, conf = YoloPlateDetector().detect(img)
    print(f"   predicted box {box}  confidence {conf:.2f}")
    if box is None:
        raise SystemExit("   no plate found in this image - try another --index")

    crop = crop_plate(img, box)
    print(f"b. Cropped plate: {crop.shape[1]}x{crop.shape[0]} pixels")

    print("c. Loading readers (downloads the first time)...")
    fp_text, fp_conf = FastPlateOCR().read(crop)
    print(f"   fast-plate-ocr -> {fp_text!r}  confidence {fp_conf:.2f}")
    eo_text, eo_conf = EasyOCRReader().read(crop)
    print(f"   EasyOCR        -> {eo_text!r}  confidence {eo_conf:.2f}")

    # picture: full image with box | enlarged crop with both readings
    vis = img.copy()
    cv2.rectangle(vis, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 3)
    big = cv2.resize(crop, (640, int(640 * crop.shape[0] / crop.shape[1])))
    panel = np.full((480, 640, 3), 255, np.uint8)
    panel[20:20 + min(big.shape[0], 300), :] = big[:300]
    for i, line in enumerate([f"truth:          {ann['text']}",
                              f"fast-plate-ocr: {fp_text} ({fp_conf:.2f})",
                              f"EasyOCR:        {eo_text} ({eo_conf:.2f})"]):
        cv2.putText(panel, line, (15, 360 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
    OUTPUT_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(OUTPUT_DIR / "step3_walkthrough.jpg"), np.hstack([vis, panel]))
    print(f"\nPicture -> {OUTPUT_DIR / 'step3_walkthrough.jpg'}")
