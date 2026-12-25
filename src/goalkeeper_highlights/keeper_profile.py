"""Recording-scoped, immutable manual appearance anchors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .keeper_appearance import _appearance_histogram, clothing_scores, full_clothing_visible


def profile_path(video, store):
    if store is None or not hasattr(store, "path"):
        return None
    paths = [Path(item.path) for item in video.files] if hasattr(video, "files") else [Path(video)]
    try:
        fingerprint = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    except OSError:
        return None
    key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
    # Outside the output directory so --overwrite does not erase the anchor.
    return Path(store.path).parent.parent / ".keeper_profiles" / (key + ".json")


def load_profile(path):
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            return None
        hist = np.asarray(data["histogram"], dtype=np.float32)
        if hist.shape != (66, 1) or not np.isfinite(hist).all() or (hist < 0).any():
            return None
        if not np.allclose(hist.reshape(3, 22).sum(axis=1), 1 / 3, atol=.01):
            return None
        return hist
    except (OSError, ValueError, TypeError, KeyError):
        return None


def load_retrack_profile(path: Path | None, *, retrack: bool, force_reselection: bool) -> np.ndarray | None:
    """Only explicit cached replay may reuse a recording's manual anchor."""
    if not retrack or force_reselection:
        return None
    return load_profile(path)


def save_profile(path, hist):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump({"version": 1, "histogram": hist.tolist()}, handle)
        except Exception:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def match_profile(frame, persons, hist, minimum=.55, margin=.10, minimum_height=48):
    ranked = sorted(
        [(min(clothing_scores(hist, _appearance_histogram(frame, box, include_socks=True))), box)
         for box in persons if full_clothing_visible(frame, box, persons, minimum_height=minimum_height)], key=lambda item: item[0], reverse=True)
    if not ranked or ranked[0][0] < minimum:
        return None
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < margin:
        return None
    return ranked[0][1]
