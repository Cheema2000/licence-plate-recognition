"""STEP 4 - Evaluate the pretrained models on the test set.

Measures three things separately, so you can see WHERE errors come from:
  A. detection   : classical OpenCV vs pretrained YOLOv9   (precision, recall, mean IoU)
  B. reading     : fast-plate-ocr vs EasyOCR on PERFECT boxes (ground truth)
                   -> isolates OCR errors from detection errors
  C. end-to-end  : every detector + reader combination  (is the whole plate read exactly right?)

Outputs:
  outputs/step4_results.json
  outputs/step4_examples.jpg   (best combination; green = correct, red = wrong)
  outputs/step4_failures.jpg   (only its mistakes - the most useful image to study)

Run:  python step4_evaluate.py            (all 400 test images, a few minutes)
      python step4_evaluate.py --limit 50 (quick check)
"""
import argparse
import json
import time
from collections import Counter

import cv2
import numpy as np

from anpr.config import OUTPUT_DIR
from anpr.data import load_split
from anpr.metrics import detection_metrics, recognition_metrics
from anpr.pipeline import crop_plate, draw_result
from anpr.pretrained import DETECTORS, READERS


def grid(tiles, cols=4, size=(400, 300)):
    tiles = [cv2.resize(t, size) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def char_confusions(preds, gts, top=8):
    """For same-length mistakes, which characters get swapped (e.g. O->0, I->1)?"""
    c = Counter()
    for p, g in zip(preds, gts):
        if p != g and len(p) == len(g):
            c.update(f"{gc}->{pc}" for gc, pc in zip(g, p) if gc != pc)
    return c.most_common(top)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    anns = load_split("test")[:args.limit]
    images = [cv2.imread(a["file"]) for a in anns]
    gt_boxes, gt_texts = [a["bbox"] for a in anns], [a["text"] for a in anns]
    print(f"Test set: {len(anns)} images\nLoading pretrained models...")
    detectors = {k: cls() for k, cls in DETECTORS.items()}
    readers = {k: cls() for k, cls in READERS.items()}
    results = {"n_images": len(anns), "detection": {}, "reading_on_true_boxes": {}, "end_to_end": {}}

    # A. detection
    boxes = {}
    for k, det in detectors.items():
        print(f"  detecting with {det.name}...")
        boxes[k] = [det.detect(im)[0] for im in images]
        results["detection"][k] = detection_metrics(boxes[k], gt_boxes)

    # B. reading on perfect boxes
    true_reads = {}
    for k, rd in readers.items():
        print(f"  reading true crops with {rd.name}...")
        true_reads[k] = [rd.read(crop_plate(im, b))[0] for im, b in zip(images, gt_boxes)]
        results["reading_on_true_boxes"][k] = {**recognition_metrics(true_reads[k], gt_texts),
                                               "top_char_confusions": char_confusions(true_reads[k], gt_texts)}

    # C. end-to-end: every detector x reader
    e2e_preds = {}
    for dk in detectors:
        for rk, rd in readers.items():
            preds = [rd.read(crop_plate(im, b))[0] if b is not None else ""
                     for im, b in zip(images, boxes[dk])]
            e2e_preds[(dk, rk)] = preds
            results["end_to_end"][f"{dk}+{rk}"] = recognition_metrics(preds, gt_texts)

    # --- readable report ---
    print("\nA. DETECTION                 precision   recall@IoU0.5   mean IoU")
    for k, m in results["detection"].items():
        print(f"   {detectors[k].name:24s}{m['precision']:>10.3f}{m['recall']:>16.3f}{m['mean_iou']:>11.3f}")
    print("\nB. READING (perfect boxes)   plate accuracy   char error rate")
    for k, m in results["reading_on_true_boxes"].items():
        print(f"   {readers[k].name:24s}{m['plate_accuracy']:>15.3f}{m['char_error_rate']:>18.3f}")
        print(f"      most common swaps (truth->read): {m['top_char_confusions'][:5]}")
    print("\nC. END-TO-END                plate accuracy   char error rate")
    for k, m in results["end_to_end"].items():
        print(f"   {k:24s}{m['plate_accuracy']:>15.3f}{m['char_error_rate']:>18.3f}")

    # time the best pipeline
    best = max(results["end_to_end"], key=lambda k: results["end_to_end"][k]["plate_accuracy"])
    dk, rk = best.split("+")

    t0 = time.perf_counter()
    for im in images[:50]:
        b, _ = detectors[dk].detect(im)
        if b is not None:
            readers[rk].read(crop_plate(im, b))
    results["best"] = {"pipeline": best, "ms_per_image": (time.perf_counter() - t0) * 1000 / min(50, len(images))}
    print(f"\nBest pipeline: {best}  ({results['best']['ms_per_image']:.0f} ms per image)")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "step4_results.json").write_text(json.dumps(results, indent=2))
    best_res = [{"box": b, "text": t} for b, t in zip(boxes[dk], e2e_preds[(dk, rk)])]
    cv2.imwrite(str(OUTPUT_DIR / "step4_examples.jpg"),
                grid([draw_result(images[i], best_res[i], gt_texts[i]) for i in range(min(12, len(images)))]))
    wrong = [i for i in range(len(anns)) if best_res[i]["text"] != gt_texts[i]][:12]
    if wrong:
        cv2.imwrite(str(OUTPUT_DIR / "step4_failures.jpg"),
                    grid([draw_result(images[i], best_res[i], gt_texts[i]) for i in wrong]))
    print(f"Saved results + example images in {OUTPUT_DIR}")
