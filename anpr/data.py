"""Reading the dataset written by Step 1."""
import json

from .config import DATA_DIR


def load_split(split: str):
    """Return the list of annotations for 'train', 'val' or 'test'.

    Each item looks like:
      {"file": ".../data/train/images/000001.jpg",
       "bbox": [x1, y1, x2, y2],          # axis-aligned plate box in pixels
       "corners": [[x, y] x 4],           # the 4 exact plate corners
       "text": "LEA1234",                  # label: only A-Z and 0-9
       "shown": "LEA-1234"}               # what is printed on the plate
    """
    split_dir = DATA_DIR / split
    ann_path = split_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"{ann_path} not found - run step1_generate_dataset.py first")
    anns = json.loads(ann_path.read_text())
    for a in anns:
        a["file"] = str(split_dir / a["file"])
    return anns
