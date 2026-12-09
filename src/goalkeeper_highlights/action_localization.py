"""Evidence-based recovery localization and final clip planning."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math

from .action_windows import source_bounds


@dataclass(frozen=True)
class Signal:
    time: float
    distance: float
    motion: float
    ball_motion: float
    confidence: float


class ActionEvidence:
    def __init__(self, rows, cfg):
        self.cfg = cfg
        self.signals = []
        previous = None
        seen = set()
        for row in sorted(rows, key=lambda r: (r["timestamp"], -r["ball_confidence"])):
            if row["frame_index"] in seen or row["ball_confidence"] < float(cfg.get("minimum_ball_confidence", .28)):
                continue
            seen.add(row["frame_index"])
            t = float(row["timestamp"])
            k = ((row["kx1"]+row["kx2"])/2, (row["ky1"]+row["ky2"])/2)
            b = ((row["bx1"]+row["bx2"])/2, (row["by1"]+row["by2"])/2)
            scale = max(1., math.hypot(row["kx2"]-row["kx1"], row["ky2"]-row["ky1"]))
            d = math.hypot(max(row["kx1"]-b[0], 0., b[0]-row["kx2"]), max(row["ky1"]-b[1], 0., b[1]-row["ky2"]))/scale
            km = bm = 0.
            if previous:
                pt, pk, pb, ps, track = previous
                dt = t-pt
                if .01 <= dt <= float(cfg.get("maximum_observation_gap", .5)) and track == row.get("keeper_track_id"):
                    km = math.dist(k, pk)/max(scale, ps)/dt
                    bm = math.dist(b, pb)/max(scale, ps)/dt
            previous = (t, k, b, scale, row.get("keeper_track_id"))
            if d <= float(cfg.get("maximum_contact_distance", .45)) and (km >= float(cfg.get("minimum_keeper_motion", .15)) or bm >= float(cfg.get("minimum_ball_motion", .4))):
                self.signals.append(Signal(t, d, km, bm, row["ball_confidence"]))
        self.times = [s.time for s in self.signals]

    def groups(self, start, end):
        groups = []
        for s in self.signals[bisect_left(self.times,start):bisect_right(self.times,end)]:
            if not groups or s.time-groups[-1][-1].time > float(self.cfg.get("activity_gap_seconds", 1.0)):
                groups.append([])
            groups[-1].append(s)
        return [g for g in groups if len(g) >= int(self.cfg.get("minimum_evidence_frames", 2))]


def localize_recovery(candidate, evidence, lo, hi):
    if not candidate.recovery_candidate:
        return
    start = max(lo, candidate.action_start or candidate.trigger_time)
    end = min(hi, max(candidate.action_end or candidate.trigger_time, candidate.trigger_time))
    groups = evidence.groups(start, end)
    if not groups:
        candidate.score_breakdown["localization_evidence_missing"] = 1.
        return
    # Prefer actual close dynamic observations, not the beginning of a search bucket.
    group = max(groups, key=lambda g: (max((1-s.distance)*s.confidence for s in g), len(g)))
    peak = max(group, key=lambda s: (1-s.distance)*s.confidence)
    candidate.score_breakdown.update({"localization_original_trigger": candidate.trigger_time,
        "localization_original_action_start": candidate.action_start,
        "localization_original_action_end": candidate.action_end,
        "localization_evidence_frames": len(group)})
    candidate.trigger_time = peak.time
    candidate.action_start = group[0].time
    candidate.action_end = group[-1].time


def plan_action_clips(candidates, evidence, manifest, duration, cfg):
    if not cfg.get("enabled", True):
        return
    accepted = sorted((c for c in candidates if c.accepted and not c.continuation_absorbed), key=lambda c: c.trigger_time)
    for index, c in enumerate(accepted):
        lo, hi = source_bounds(c, manifest, duration)
        start = min(c.trigger_time, c.action_start or c.trigger_time)
        end = max(c.trigger_time, c.action_end or c.trigger_time)
        start, end = max(lo,start), min(hi,end)
        # Do not compact unlocalized recovery or restart/corner sequences.
        if c.recovery_candidate and not c.score_breakdown.get("localization_evidence_frames"):
            continue
        if "corner" in c.category or "distribution" in c.category or c.category in {"goal_kick", "throw"}:
            continue
        next_trigger = accepted[index+1].trigger_time if index+1 < len(accepted) else hi
        limit = min(hi, next_trigger, end+float(cfg.get("continuation_search_seconds", 6.)))
        gap = float(cfg.get("activity_gap_seconds", 1.))
        for group in evidence.groups(end, limit):
            if group[0].time-end > gap:
                break
            if group[-1].time > end:
                end = group[-1].time
                c.score_breakdown["action_continuation_confirmed"] = 1.
        c.action_end = max(c.action_end, end)
        pre = float(cfg.get("pre_seconds", 5.))
        post = float(cfg.get("post_seconds", 5.))
        if c.category in {"diving_save", "save_or_deflection"}:
            post = float(cfg.get("save_post_seconds", 6.))
        old = (c.start,c.end)
        c.start = max(lo,start-pre)
        c.end = min(hi,end+post)
        # Never cut a known action to meet a fixed duration.
        c.score_breakdown.update({"action_plan_original_start":old[0], "action_plan_original_end":old[1],
                                  "action_plan_core_seconds":end-start})
        c.clip_boundary_reason = "evidence_based_action_window"
