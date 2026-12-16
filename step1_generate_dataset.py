"""STEP 1 - Prepare the dataset.

Generates labelled images (we know the exact plate box and text for each one).
This project uses PRETRAINED models, so we only need a TEST set to measure them.
(--train / --val are there if you later want to fine-tune or tune thresholds.)

Output layout:
  data/<split>/images/000000.jpg
  data/<split>/annotations.json
  outputs/step1_samples.jpg   (a grid of examples with their boxes drawn)

Run:  python step1_generate_dataset.py --test 400
"""
import argparse
import json

import cv2
import numpy as np

from anpr.config import DATA_DIR, OUTPUT_DIR
from anpr.synth import find_fonts, make_scene


def build_split(name, count, seed, fonts):
    rng = np.random.default_rng(seed)          # fixed seed -> same dataset every run
    img_dir = DATA_DIR / name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    anns = []
    for i in range(count):
        img, ann = make_scene(rng, fonts)
        fname = f"{i:06d}.jpg"
        quality = int(rng.integers(60, 96))      # JPEG compression artefacts, like a real camera
        cv2.imwrite(str(img_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        anns.append({"file": f"images/{fname}", **ann})
    (DATA_DIR / name / "annotations.json").write_text(json.dumps(anns, indent=1))
    print(f"  {name:5s}: {count} images -> {DATA_DIR / name}")
    return anns


def save_sample_grid(split="test", n=12):
    anns = json.loads((DATA_DIR / split / "annotations.json").read_text())[:n]
    tiles = []
    for a in anns:
        img = cv2.imread(str(DATA_DIR / split / a["file"]))
        x1, y1, x2, y2 = a["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.polylines(img, [np.int32(a["corners"])], True, (0, 0, 255), 1)
        cv2.putText(img, a["text"], (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        tiles.append(cv2.resize(img, (320, 240)))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    OUTPUT_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(OUTPUT_DIR / "step1_samples.jpg"), np.vstack(rows))
    print(f"  sample grid -> {OUTPUT_DIR / 'step1_samples.jpg'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=0)
    p.add_argument("--val", type=int, default=0)
    p.add_argument("--test", type=int, default=400)
    args = p.parse_args()

    fonts = find_fonts()
    print(f"Using {len(fonts)} fonts")
    # different seeds per split so no image is shared between splits
    for name, count, seed in [("train", args.train, 1), ("val", args.val, 2), ("test", args.test, 3)]:
        if count > 0:
            build_split(name, count, seed, fonts)
    save_sample_grid()
