"""Classical (no machine learning) plate detector, built only from OpenCV operations.

Pipeline:
  1. grayscale        - colour is not needed to find edges
  2. bilateral filter - smooths noise but keeps sharp edges (plate border, characters)
  3. Canny edges      - finds strong intensity changes
  4. contours         - closed outlines of shapes
  5. shape filter     - keep outlines that are roughly 4-sided with a plate-like
                        width/height ratio and a sensible size
  6. text score       - a real plate has dark/light stripes (characters) across its
                        middle; a blank rectangle does not. Highest score wins.
"""
import cv2
import numpy as np


def text_score(gray_roi):
    """How 'text-like' a region is: count black<->white switches along its middle rows."""
    h, w = gray_roi.shape
    if h < 8 or w < 20:
        return 0.0
    _, binary = cv2.threshold(gray_roi, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    band = binary[int(h * 0.3):int(h * 0.7), int(w * 0.05):int(w * 0.95)]
    transitions = np.abs(np.diff(band.astype(np.int8), axis=1)).sum(axis=1).mean()
    ink = 1 - band.mean() if band.mean() > 0.5 else band.mean()   # fraction of minority colour
    if not 0.08 < ink < 0.6:
        return 0.0
    # 5+ characters give roughly 10-30 transitions per row
    return float(min(transitions, 30.0))


def detect_plate_classical(bgr, return_debug=False):
    """Returns (box [x1,y1,x2,y2] or None, score) and optionally debug images."""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(smooth, 30, 200)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # close small gaps
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:80]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if not 4 <= len(approx) <= 6:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        aspect, area = w / max(h, 1), w * h
        if not (1.8 <= aspect <= 7.0 and 1200 <= area <= 0.2 * H * W):
            continue
        score = text_score(smooth[y:y + h, x:x + w])
        if score > 4:
            candidates.append((score, [x, y, x + w, y + h], approx))

    best = max(candidates, key=lambda t: t[0]) if candidates else None
    box, score = (best[1], best[0]) if best else (None, 0.0)
    if not return_debug:
        return box, score

    shapes = bgr.copy()
    cv2.drawContours(shapes, [c[2] for c in candidates], -1, (0, 255, 255), 2)
    if box:
        cv2.rectangle(shapes, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 3)
    debug = {"1_gray": gray, "2_bilateral": smooth, "3_canny": edges, "4_candidates_and_pick": shapes}
    return box, score, debug
