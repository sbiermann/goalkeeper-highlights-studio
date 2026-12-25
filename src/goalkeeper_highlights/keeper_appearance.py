from __future__ import annotations

import cv2
import numpy as np
from .models import Box


def _appearance_histogram(frame: np.ndarray, box: Box, *, include_socks: bool = False) -> np.ndarray | None:
    """Independent torso and shorts descriptors, including dark and green clothing."""
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(width, int(box.x2)), min(height, int(box.y2))
    crop = frame[y1:y2, x1:x2]
    if x2-x1 < 8 or y2-y1 < 12:
        return None
    h, w = crop.shape[:2]
    parts = []
    regions = ((.15, .48), (.50, .72), (.78, .94)) if include_socks else ((.15, .48), (.50, .72))
    for top, bottom in regions:
        region = crop[int(h*top):max(int(h*top)+1,int(h*bottom)), int(w*.25):max(int(w*.25)+1,int(w*.75))]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        # Separate chromatic clothing from neutral clothing; hue is unstable
        # for black, white and grey. Soft circular hue bins tolerate lighting.
        hue, sat, val = [hsv[..., i].astype(np.float32).ravel() for i in range(3)]
        chroma = np.clip((sat - 25.) / 65., 0., 1.) * np.clip((val - 15.) / 35., 0., 1.)
        position = hue / 10.
        lower = np.floor(position).astype(int) % 18
        fraction = position - np.floor(position)
        hist = np.bincount(lower, weights=chroma*(1-fraction), minlength=18)
        hist += np.bincount((lower+1)%18, weights=chroma*fraction, minlength=18)
        neutral = np.clip(val / 85., 0., 2.999)
        lo = np.floor(neutral).astype(int)
        frac = neutral-lo
        grey = np.bincount(lo, weights=(1-chroma)*(1-frac), minlength=4)
        grey += np.bincount(lo+1, weights=(1-chroma)*frac, minlength=4)
        hist = np.concatenate((hist, grey)).astype(np.float32)
        parts.append(hist / max(float(hist.sum()), 1e-6))
    return np.concatenate(parts).astype(np.float32).reshape(-1,1) / len(parts)


def _hist_similarity(reference: np.ndarray | None, current: np.ndarray | None) -> float:
    if reference is None or current is None or reference.shape != current.shape:
        return 0.0
    distance = float(cv2.compareHist(reference, current, cv2.HISTCMP_BHATTACHARYYA))
    return max(0.0, min(1.0, 1.0-distance))


def _shirt_contrast(candidate: np.ndarray | None, peers: list[np.ndarray | None]) -> float:
    """How different a shirt is from the most similar visible outfield shirts."""
    if candidate is None:
        return 0.5
    distances = []
    for peer in peers:
        if peer is None or peer.shape != candidate.shape:
            continue
        distances.append(float(cv2.compareHist(candidate, peer, cv2.HISTCMP_BHATTACHARYYA)))
    if not distances:
        return 0.5
    distances.sort()
    # Median of the three closest peers is robust against one similarly coloured referee.
    nearest = distances[:min(3, len(distances))]
    return max(0.0, min(1.0, float(np.median(nearest)) / 0.70))




def clothing_scores(reference: np.ndarray | None, current: np.ndarray | None) -> tuple[float, float, float]:
    """Compare corresponding garments independently; no compensation across regions."""
    if reference is None or current is None or reference.shape != (66, 1) or current.shape != (66, 1):
        return (0., 0., 0.)
    return tuple(_hist_similarity(reference[i:i+22], current[i:i+22]) for i in (0, 22, 44))


def clothing_visibility(frame: np.ndarray, box: Box, peers: list[Box], *, minimum_height: int = 48) -> tuple[bool, bool, bool]:
    """Estimate visibility per garment from geometry, not colour similarity.

    Truncated/tiny or unusually shaped boxes have uncertain region alignment.
    Overlap is evaluated per central garment crop; a hidden sock must not
    imply that the visible shirt is a mismatch.
    """
    h, w = frame.shape[:2]
    if box.height < minimum_height or box.width < 8:
        return (False, False, False)
    # A narrow or wide pose is not itself proof of occlusion.
    if box.x1 < 0 or box.y1 < 0 or box.x2 > w or box.y2 > h:
        return (False, False, False)
    x1, x2 = box.x1 + .25 * box.width, box.x1 + .75 * box.width
    visibility = []
    for top, bottom in ((.15, .48), (.50, .72), (.78, .94)):
        y1, y2 = box.y1 + top * box.height, box.y1 + bottom * box.height
        area = (x2-x1) * (y2-y1)
        overlap = sum(
            max(0., min(x2, peer.x2)-max(x1, peer.x1))
            * max(0., min(y2, peer.y2)-max(y1, peer.y1))
            for peer in peers if peer is not box
        )
        visibility.append(x1 >= 1 and x2 <= w-1 and y1 >= 1 and y2 <= h-1
                          and overlap <= .12 * area)
    return (visibility[0], visibility[1], visibility[2])


def full_clothing_visible(frame: np.ndarray, box: Box, peers: list[Box], *, minimum_height: int = 48) -> bool:
    return all(clothing_visibility(frame, box, peers, minimum_height=minimum_height))
