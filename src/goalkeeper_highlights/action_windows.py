"""Separate visual evidence windows from mutable export boundaries."""
from __future__ import annotations

import math
from .models import Candidate


def source_bounds(candidate, manifest, duration):
    trigger = float(candidate.trigger_time)
    if not math.isfinite(trigger) or not 0 <= trigger <= duration:
        raise ValueError(f"Invalid candidate trigger: {trigger}")
    files = getattr(manifest, "files", ())
    for index, item in enumerate(files):
        if item.global_start_seconds <= trigger < item.global_end_seconds or (
            index == len(files)-1 and trigger == item.global_end_seconds
        ):
            return float(item.global_start_seconds), min(duration, float(item.global_end_seconds))
    return 0., duration


def prepare_review_window(candidate: Candidate, manifest, duration: float) -> None:
    lo, hi = source_bounds(candidate, manifest, duration)
    trigger = candidate.trigger_time
    # Zero is the legacy unset sentinel except for actions starting at zero.
    start = candidate.action_start if candidate.action_start or candidate.start == 0 else trigger
    end = candidate.action_end if candidate.action_end else trigger
    start = start if math.isfinite(start) else trigger
    end = end if math.isfinite(end) else trigger
    candidate.review_start = max(lo, min(candidate.start, start, trigger))
    candidate.review_end = min(hi, max(candidate.end, end, trigger))
    candidate.review_source_start = lo
    candidate.review_source_end = hi


def enforce_export_window(candidate: Candidate, manifest, duration: float, allow_cross_source: bool = False) -> None:
    lo, hi = source_bounds(candidate, manifest, duration)
    if allow_cross_source:
        lo, hi = 0., duration
    elif candidate.score_breakdown.get("distribution_cross_source_tail_applied") and candidate.category in {"distribution", "goalkeeper_distribution"}:
        # Preserve the explicitly authorized distribution tail from the existing clamp.
        hi = min(duration, max(hi, candidate.end))
    trigger = candidate.trigger_time
    old = (candidate.start, candidate.end)
    start = candidate.start if math.isfinite(candidate.start) else trigger
    end = candidate.end if math.isfinite(candidate.end) else trigger
    candidate.start = max(lo, min(start, trigger))
    candidate.end = min(hi, max(end, trigger))
    if candidate.end <= candidate.start:
        candidate.start = max(lo, trigger - .25)
        candidate.end = min(hi, trigger + .25)
    if not candidate.start <= trigger <= candidate.end or candidate.end <= candidate.start:
        raise ValueError(f"Cannot export a valid window for trigger {trigger}")
    if old != (candidate.start, candidate.end):
        candidate.score_breakdown["trigger_window_repaired"] = 1.0
        candidate.score_breakdown["trigger_window_original_start"] = old[0]
        candidate.score_breakdown["trigger_window_original_end"] = old[1]
        candidate.clip_boundary_reason = "trigger_window_repair"
