"""STEP 5 - Use the system on your own images (real photos work best with the YOLO/hybrid detector).

Run:
  python step5_predict.py path/to/car.jpg another.jpg
  python step5_predict.py my_folder/
  python step5_predict.py car.jpg --detector yolo --reader easyocr

Annotated copies are written to outputs/predictions/.
"""
import argparse
from pathlib import Path

import cv2

from anpr.config import OUTPUT_DIR
from anpr.pipeline import PlateReader, draw_result
from anpr.pretrained import DETECTORS, READERS

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", help="image files or folders")
    p.add_argument("--detector", choices=list(DETECTORS), default="hybrid")
    p.add_argument("--reader", choices=list(READERS), default="fastplate")
    args = p.parse_args()

    paths = []
    for s in map(Path, args.inputs):
        paths += sorted(f for f in s.iterdir() if f.suffix.lower() in EXTS) if s.is_dir() else [s]

    reader = PlateReader(args.detector, args.reader)
    out_dir = OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path}: could not read image")
            continue
        res = reader(img)
        cv2.imwrite(str(out_dir / path.name), draw_result(img, res))
        if res["box"]:
            print(f"{path.name}: '{res['text']}'  box {res['box']}  "
                  f"(detector {res['det_score']:.2f}, ocr {res['ocr_score']:.2f}, {res['ms']:.0f} ms)")
        else:
            print(f"{path.name}: no plate found")
    print(f"Annotated images -> {out_dir}")
