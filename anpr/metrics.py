"""Evaluation metrics for detection and recognition."""


def iou(a, b):
    """Intersection-over-Union of two boxes [x1, y1, x2, y2]. 1.0 = perfect overlap."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_metrics(pred_boxes, gt_boxes, iou_thr=0.5):
    """One plate per image. pred_boxes[i] is a box or None (nothing found).

    precision = correct detections / detections made
    recall    = correct detections / plates that exist
    mean_iou  = average IoU over all images (a miss counts as 0)
    """
    ious = [iou(p, g) if p is not None else 0.0 for p, g in zip(pred_boxes, gt_boxes)]
    n_pred = sum(p is not None for p in pred_boxes)
    tp = sum(v >= iou_thr for v in ious)
    return {
        "precision": tp / n_pred if n_pred else 0.0,
        "recall": tp / len(gt_boxes),
        "mean_iou": sum(ious) / len(ious),
        "n_images": len(gt_boxes),
    }


def levenshtein(a: str, b: str) -> int:
    """Minimum number of character insertions/deletions/substitutions to turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def recognition_metrics(preds, gts):
    """plate_accuracy = whole plate read exactly right.
    char_error_rate = total edit distance / total ground-truth characters (lower is better)."""
    exact = sum(p == g for p, g in zip(preds, gts))
    edits = sum(levenshtein(p, g) for p, g in zip(preds, gts))
    chars = sum(len(g) for g in gts)
    return {"plate_accuracy": exact / len(gts), "char_error_rate": edits / chars, "n": len(gts)}
