"""Evaluator-only pilot gate, never a deployable visual instance resolver."""

import math
import numpy as np


def evaluate_book_box(label, camera_masks):
    """Check a proposed black/book box against privileged visible book pixels.

    This diagnostic gate cannot demonstrate autonomous identity binding and
    never certifies grasp feasibility, collisions, or placement safety.
    """
    if not isinstance(label, str):
        raise ValueError("candidate label required")
    label = label.casefold()
    eligible = any(term in label for term in ("book", "black", "dark")) and "milk" not in label
    rows = []
    for camera, mask, box in camera_masks:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2 or not mask.size:
            raise ValueError("invalid oracle diagnostic mask")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(
                type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1000
                for x in box
            )
        ):
            raise ValueError("invalid camera box")
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            raise ValueError("empty camera box")
        h, w = mask.shape
        x1 = max(0, int(left * w / 1000))
        x2 = min(w, math.ceil(right * w / 1000))
        y1 = max(0, int(top * h / 1000))
        y2 = min(h, math.ceil(bottom * h / 1000))
        overlap = int(mask[y1:y2, x1:x2].sum())
        total = int(mask.sum())
        rows.append(
            {
                "camera": camera,
                "book_pixels": total,
                "overlap_pixels": overlap,
                "coverage": overlap / max(total, 1),
            }
        )
    return {
        "oracle_diagnostic": True,
        "proposed_label": label,
        "name_eligible": eligible,
        "box_overlap": rows,
        "qualified": eligible
        and any(x["overlap_pixels"] >= 5 and x["coverage"] >= 0.05 for x in rows),
    }
