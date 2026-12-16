"""Synthetic licence-plate scene generator (used by Step 1).

Why synthetic data?  It lets the whole project run offline with perfect labels.
Every image is built in four stages:

  1. background  - colour gradient + random lines/rectangles/circles (clutter)
  2. car         - a coloured body with windscreen, headlights, maybe a grille
  3. plate       - text rendered with a real font, then perspective-warped
                   (tilted/rotated) and pasted onto the car
  4. camera      - brightness/contrast change, shadow, blur, sensor noise

Because we place the plate ourselves, we know its exact box and text.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import IMG_H, IMG_W

FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"),       # macOS
             Path("/usr/share/fonts/truetype/dejavu"),          # Linux
             Path("C:/Windows/Fonts")]                          # Windows
FONT_NAMES = ["Arial Bold.ttf", "Arial Black.ttf", "Arial Narrow Bold.ttf",
              "DIN Alternate Bold.ttf", "DIN Condensed Bold.ttf", "Courier New Bold.ttf",
              "Verdana Bold.ttf", "Tahoma Bold.ttf", "Trebuchet MS Bold.ttf",
              "DejaVuSans-Bold.ttf", "arialbd.ttf"]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
# L = letter, D = digit. Mix of Pakistani / UK / EU-like layouts.
FORMATS = ["LLL-DDDD", "LLL-DDD", "LL-DD-LLL", "LLDD LLL", "LLL DDDD", "LL-DDDD"]

# (background colour, text colour) in RGB
PLATE_STYLES = [((235, 235, 235), (15, 15, 15)),   # white
                ((240, 200, 40), (15, 15, 15)),    # yellow
                ((220, 240, 220), (10, 60, 10)),   # light green
                ((25, 25, 25), (235, 235, 235))]   # black plate, white text


def find_fonts():
    fonts = [str(d / n) for d in FONT_DIRS for n in FONT_NAMES if (d / n).exists()]
    if not fonts:
        raise RuntimeError("No TrueType fonts found - add a .ttf path to FONT_NAMES in anpr/synth.py")
    return fonts


def random_plate_text(rng):
    """Returns (text printed on plate, label used for training)."""
    fmt = FORMATS[rng.integers(len(FORMATS))]
    shown = "".join(LETTERS[rng.integers(26)] if c == "L" else
                    DIGITS[rng.integers(10)] if c == "D" else c for c in fmt)
    label = shown.replace("-", "").replace(" ", "")
    return shown, label


def render_plate(shown, rng, fonts):
    """Draw a flat, front-facing plate. Returns an RGB numpy array."""
    bg, fg = PLATE_STYLES[rng.integers(len(PLATE_STYLES))]
    bg = tuple(int(np.clip(c + rng.integers(-15, 16), 0, 255)) for c in bg)
    font = ImageFont.truetype(fonts[rng.integers(len(fonts))], 64)
    left, top, right, bottom = font.getbbox(shown)
    pad_x, pad_y = int(rng.integers(14, 29)), int(rng.integers(12, 21))
    w, h = (right - left) + 2 * pad_x, (bottom - top) + 2 * pad_y
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w - 1, h - 1], outline=fg, width=int(rng.integers(2, 6)))
    draw.text((pad_x - left, pad_y - top), shown, font=font, fill=fg)
    return np.array(img)


def _rand_color(rng, lo=0, hi=256):
    return tuple(int(c) for c in rng.integers(lo, hi, size=3))


def random_background(rng):
    c1 = rng.integers(0, 256, 3).astype(np.float32)
    c2 = rng.integers(0, 256, 3).astype(np.float32)
    t = np.linspace(0, 1, IMG_H, dtype=np.float32)[:, None, None]
    img = ((c1 * (1 - t) + c2 * t) * np.ones((1, IMG_W, 1), np.float32)).astype(np.uint8)
    img = np.ascontiguousarray(img)
    pt = lambda: (int(rng.integers(0, IMG_W)), int(rng.integers(0, IMG_H)))
    for _ in range(rng.integers(5, 20)):
        k = rng.random()
        if k < 0.4:
            cv2.line(img, pt(), pt(), _rand_color(rng), int(rng.integers(1, 7)))
        elif k < 0.7:
            cv2.rectangle(img, pt(), pt(), _rand_color(rng), -1 if rng.random() < 0.5 else 2)
        else:
            cv2.circle(img, pt(), int(rng.integers(5, 80)), _rand_color(rng), -1)
    return img


def draw_car(img, rng):
    """Draw a simple car front. Returns its (x, y, w, h)."""
    cw = int(rng.integers(int(0.45 * IMG_W), int(0.9 * IMG_W)))
    ch = int(rng.integers(int(0.35 * IMG_H), int(0.7 * IMG_H)))
    x = int(rng.integers(0, IMG_W - cw))
    y = int(rng.integers(int(0.1 * IMG_H), IMG_H - ch))
    body = _rand_color(rng)
    cv2.rectangle(img, (x, y), (x + cw, y + ch), body, -1)
    cv2.rectangle(img, (x + cw // 8, y + ch // 12), (x + cw - cw // 8, y + ch // 3),
                  _rand_color(rng, 0, 90), -1)                      # windscreen
    r = max(6, ch // 10)
    for hx in (x + cw // 8 + r, x + cw - cw // 8 - r):              # headlights
        cv2.circle(img, (hx, y + ch // 2), r, _rand_color(rng, 180, 256), -1)
    if rng.random() < 0.4:                                          # grille = hard negative
        gx1, gx2 = x + cw // 3, x + 2 * cw // 3
        for gx in range(gx1, gx2, int(rng.integers(6, 14))):
            cv2.line(img, (gx, y + int(ch * 0.42)), (gx, y + int(ch * 0.55)), (20, 20, 20), 2)
    return x, y, cw, ch


def draw_distractors(img, rng):
    """Blank plate-shaped rectangles. A good detector must ignore them (no characters)."""
    for _ in range(rng.integers(0, 3)):
        w = int(rng.integers(70, 200)); h = int(w / rng.uniform(2.5, 5))
        x = int(rng.integers(0, IMG_W - w)); y = int(rng.integers(0, IMG_H - h))
        cv2.rectangle(img, (x, y), (x + w, y + h), _rand_color(rng, 170, 256), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (20, 20, 20), 2)


def paste_plate(img, plate_rgb, car, rng):
    """Perspective-warp the plate and paste it onto the car. Returns its 4 corners."""
    plate = cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2BGR)
    ph, pw = plate.shape[:2]
    tw = float(rng.integers(90, 231)); th = tw * ph / pw            # target size in scene
    x, y, cw, ch = car
    cx = x + cw / 2 + rng.uniform(-0.15, 0.15) * cw
    cy = y + 0.72 * ch + rng.uniform(-0.08, 0.08) * ch

    a = np.deg2rad(rng.uniform(-8, 8))                               # rotation
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    corners = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]])
    corners = corners @ rot.T + rng.normal(0, 0.03 * tw, (4, 2))     # rotate + perspective jitter
    # keep the plate fully inside the image
    cx = np.clip(cx, -corners[:, 0].min() + 2, IMG_W - corners[:, 0].max() - 2)
    cy = np.clip(cy, -corners[:, 1].min() + 2, IMG_H - corners[:, 1].max() - 2)
    dst = (corners + [cx, cy]).astype(np.float32)

    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(plate, M, (IMG_W, IMG_H))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (IMG_W, IMG_H))
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = (warped * alpha + img * (1 - alpha)).astype(np.uint8)
    return dst


def camera_effects(img, rng):
    out = img.astype(np.float32)
    out = out * rng.uniform(0.6, 1.3) + rng.uniform(-40, 40)        # contrast / brightness
    if rng.random() < 0.3:                                           # diagonal shadow
        yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
        side = (xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1) + rng.uniform(-300, 300)) > 0
        out[side] *= rng.uniform(0.45, 0.8)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    out += rng.normal(0, rng.uniform(0, 12), out.shape)              # sensor noise
    return np.clip(out, 0, 255).astype(np.uint8)


def make_scene(rng, fonts):
    """Build one image. Returns (BGR image, annotation dict)."""
    img = random_background(rng)
    car = draw_car(img, rng)
    draw_distractors(img, rng)
    shown, label = random_plate_text(rng)
    corners = paste_plate(img, render_plate(shown, rng, fonts), car, rng)
    img = camera_effects(img, rng)
    x1, y1 = corners.min(0); x2, y2 = corners.max(0)
    bbox = [int(max(0, x1)), int(max(0, y1)), int(min(IMG_W - 1, x2)), int(min(IMG_H - 1, y2))]
    return img, {"bbox": bbox, "corners": corners.round(1).tolist(), "text": label, "shown": shown}
