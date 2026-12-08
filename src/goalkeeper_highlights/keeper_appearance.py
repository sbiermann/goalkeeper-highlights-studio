from __future__ import annotations

import cv2
import numpy as np
from .models import Box


def _appearance_histogram(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """Independent torso and shorts descriptors, including dark and green clothing."""
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(width, int(box.x2)), min(height, int(box.y2))
    crop = frame[y1:y2, x1:x2]
    if x2-x1 < 8 or y2-y1 < 12:
        return None
    h, w = crop.shape[:2]
    parts = []
    for top, bottom in ((.15, .48), (.50, .72)):
        region = crop[int(h*top):max(int(h*top)+1,int(h*bottom)), int(w*.25):max(int(w*.25)+1,int(w*.75))]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0,1,2], None, [18,4,4], [0,180,0,256,0,256])
        parts.append(cv2.normalize(hist, None, 1, 0, cv2.NORM_L1).reshape(-1))
    return np.concatenate(parts).astype(np.float32).reshape(-1,1) / len(parts)


def _hist_similarity(reference: np.ndarray | None, current: np.ndarray | None) -> float:
    if reference is None or current is None:
        return 0.5
    distance = float(cv2.compareHist(reference, current, cv2.HISTCMP_BHATTACHARYYA))
    return max(0.0, min(1.0, 1.0-distance))


def _shirt_contrast(candidate: np.ndarray | None, peers: list[np.ndarray | None]) -> float:
    """How different a shirt is from the most similar visible outfield shirts."""
    if candidate is None:
        return 0.5
    distances = []
    for peer in peers:
        if peer is None:
            continue
        distances.append(float(cv2.compareHist(candidate, peer, cv2.HISTCMP_BHATTACHARYYA)))
    if not distances:
        return 0.5
    distances.sort()
    # Median of the three closest peers is robust against one similarly coloured referee.
    nearest = distances[:min(3, len(distances))]
    return max(0.0, min(1.0, float(np.median(nearest)) / 0.70))


