"""Non-destructive, per-camera identity reconciliation for score review."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import dist

from .models import Box


def discontinuity(previous: Box, current: Box, elapsed: float) -> str | None:
    """Compare feet in apparent body heights. Allow turns, perspective and dives."""
    if not 0 <= elapsed <= 0.6:
        return None
    # A dive can turn a tall upright box into a wide horizontal one.
    # Preserve the apparent body span instead of treating that as a distant player.
    before, after = max(previous.height, previous.width), max(current.height, current.width)
    scale = max(before, after)
    ratio = scale / min(before, after)
    if ratio > 1.85 + elapsed * 1.8:
        return "scale_jump"
    step = dist((previous.center[0], previous.y2), (current.center[0], current.y2))
    if step > scale * (0.50 + 4.5 * elapsed):
        return "position_jump"
    return None


@dataclass(frozen=True, slots=True)
class Decision:
    original: int | None
    track: int | None
    confidence: float | None
    reason: str


@dataclass(slots=True)
class Sample:
    time: float
    raw: Decision
    people: dict[int, Box]


def _samples(store, start: float, end: float) -> list[Sample]:
    rows = store.connection.execute(
        """SELECT f.timestamp,f.keeper_track_id,f.keeper_identity_status,
        f.keeper_identity_confidence,f.keeper_identity_reason,d.track_id,
        d.x1,d.y1,d.x2,d.y2,d.confidence
        FROM frames f LEFT JOIN detections d ON d.frame_index=f.frame_index AND d.class_id=0
        WHERE f.timestamp>=? AND f.timestamp<? ORDER BY f.timestamp,d.confidence DESC,d.id""",
        (start, end),
    )
    samples = []
    for t, group in groupby(rows, lambda r: r[0]):
        people = {}
        for _, kid, status, confidence, reason, tid, x, y, u, v, prob in group:
            if tid is not None and tid not in people and u > x and v > y:
                people[tid] = Box(x, y, u, v, prob, 0, tid)
        track = kid if status in ("confirmed", "legacy") and kid in people else None
        raw = Decision(kid, track, confidence if track is not None else None, reason or status)
        samples.append(Sample(t, raw, people))
    return samples


def reconcile(samples: list[Sample]) -> dict[float, Decision]:
    """Protect an established track through a disputed interval.

    Long repairs need repeated confirmations on both sides and an observed,
    continuous person in every intervening frame. Never synthesize a box.
    """
    result = {s.time: s.raw for s in samples}
    stable = None
    streak = 0
    i = 0
    while i < len(samples):
        s = samples[i]
        candidate = s.raw.track
        if not i or s.time - samples[i - 1].time > 0.24:
            stable, streak = None, 0
        if stable is not None and streak >= 3 and candidate != stable:
            prev = samples[i - 1]
            box = prev.people[stable]
            # Do not let an isolated switch seed a new confirmed trajectory.
            j = i
            confirmations = 0
            conflict = None
            while j < len(samples):
                frame = samples[j]
                dt = frame.time - samples[j - 1].time
                current = frame.people.get(stable)
                if (
                    current is None
                    or dt > 0.24
                    or frame.time - prev.time > 45
                    or discontinuity(box, current, dt)
                ):
                    break
                box = current
                rival = frame.raw.track
                if rival is not None and rival != stable:
                    conflict = conflict or discontinuity(box, frame.people[rival], 0)
                confirmations = confirmations + 1 if rival == stable else 0
                j += 1
                if confirmations >= 3:
                    break
            if confirmations >= 3:
                # A plausible exchange of IDs at a crossing is ambiguous.
                gap = samples[i : j - 3]
                if conflict or all(f.raw.track is None for f in gap):
                    confidences = [
                        x for x in (prev.raw.confidence, samples[j - 1].raw.confidence) if x is not None
                    ]
                    quality = min(confidences) if confidences else None
                    for frame in gap:
                        result[frame.time] = Decision(
                            frame.raw.original, stable, quality, "bracketed_" + (conflict or "gap")
                        )
                    i = j
                    continue
            # One-sided evidence is deliberately short-lived and cannot fill
            # missing observations. Quarantine impossible jumps on track loss.
            k = i
            while k < len(samples) and samples[k].time - prev.time <= 0.6:
                frame = samples[k]
                tid = frame.raw.track
                if tid == stable:
                    break
                if tid is not None:
                    jump = discontinuity(prev.people[stable], frame.people[tid], frame.time - prev.time)
                    if not jump:
                        break
                    keep = k < j
                    result[frame.time] = Decision(
                        frame.raw.original,
                        stable if keep else None,
                        prev.raw.confidence if keep else None,
                        ("protected_" if keep else "blocked_") + jump,
                    )
                k += 1
            if k > i:
                stable, streak, i = None, 0, k
                continue
        streak = streak + 1 if candidate == stable else 1
        stable = candidate
        i += 1
    return result


def prepare(store, files) -> dict:
    store.review_identity = {}
    reports = {}
    for item in files:
        samples = _samples(store, item.global_start_seconds, item.global_end_seconds)
        decisions = reconcile(samples)
        store.review_identity.update(decisions)
        changes = []
        counts = Counter()
        for index, sample in enumerate(samples):
            d = decisions[sample.time]
            if d.track == sample.raw.track:
                continue
            counts[d.reason] += 1
            key = (d.original, d.track, d.reason)
            if changes and changes[-1]["key"] == key and changes[-1]["end"] == samples[index - 1].time:
                changes[-1]["end"] = sample.time
                changes[-1]["frames"] += 1
            else:
                changes.append(
                    {
                        "key": key,
                        "start": sample.time,
                        "end": sample.time,
                        "frames": 1,
                        "original": d.original,
                        "track": d.track,
                        "reason": d.reason,
                        "confidence": d.confidence,
                    }
                )
        for row in changes:
            row.pop("key")
        reports[item.path] = {
            "frames": len(samples),
            "changed_frames": sum(counts.values()),
            "reasons": dict(counts),
            "corrections": changes,
        }
    return reports
