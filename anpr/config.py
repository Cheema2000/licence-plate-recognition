"""Shared settings used by every step of the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"        # generated images + annotations (Step 1)
OUTPUT_DIR = ROOT / "outputs"   # plots, sample images, metrics

# Characters a plate can contain. Everything else (spaces, dashes) is stripped before comparing.
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Size of every synthetic scene image.
IMG_W, IMG_H = 640, 480
