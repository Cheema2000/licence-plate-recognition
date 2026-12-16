"""STEP 2 - Classical image-processing baseline (OpenCV only, nothing trained).

This is the "traditional" way to find plates. We measure how good it is on the
test set so we have a baseline to compare with the pretrained YOLO detector.

Outputs:
  outputs/step2_pipeline.jpg   - each processing stage for one image
  outputs/step2_metrics.json   - precision / recall / mean IoU

Run:  python step2_classical_detector.py
"""
import json

import cv2
import numpy as np

from anpr.classical import detect_plate_classical
from anpr.config import OUTPUT_DIR
from anpr.data import load_split
from anpr.metrics import detection_metrics


def show_pipeline(ann):
    img = cv2.imread(ann["file"])
    _, _, dbg = detect_plate_classical(img, return_debug=True)
    tiles = [img] + [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) if v.ndim == 2 else v for v in dbg.values()]
    names = ["0_input"] + list(dbg)
    for t, n in zip(tiles, names):
        cv2.putText(t, n, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    tiles.append(np.zeros_like(img))
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(OUTPUT_DIR / "step2_pipeline.jpg"), cv2.resize(grid, None, fx=0.6, fy=0.6))


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)
    anns = load_split("test")
    show_pipeline(anns[0])

    preds = [detect_plate_classical(cv2.imread(a["file"]))[0] for a in anns]
    metrics = detection_metrics(preds, [a["bbox"] for a in anns])
    print("Classical detector on test set:")
    for k, v in metrics.items():
        print(f"  {k:10s} {v:.3f}" if isinstance(v, float) else f"  {k:10s} {v}")
    (OUTPUT_DIR / "step2_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Pipeline stages image -> {OUTPUT_DIR / 'step2_pipeline.jpg'}")
