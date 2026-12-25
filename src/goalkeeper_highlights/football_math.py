"""Independent football hypotheses on source-local observations, in global seconds."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import groupby

import numpy as np

from .football_sequences import bridge, decisions, phases
from .math_path import stabilize
from .pitch import Pitch, Point
from .qwen_ball_evidence import BallObservation, build_tracks

CATEGORIES = {
    "A": "Torverteidigung",
    "B": "Raumverteidigung",
    "C": "Spielaufbau",
    "D": "Standardsituationen",
}
PADDING = {"A": (5, 3), "B": (6, 3), "C": (3, 4), "D": (7, 6)}


def filter_balls(values: list[BallObservation], pitch: Pitch, shifts: dict) -> tuple[list, dict]:
    """Suppress persistent artifacts, preserving moving crossings and keeper possession."""
    items = [stabilize(x, shifts.get(x.timestamp, (0, 0))) for x in values]
    cells = defaultdict(set)
    step = max(4.0, pitch.width * 0.006)

    def cell(x):
        return tuple(round(v / step) for v in x.center)

    for x in items:
        cells[cell(x)].add(int(x.timestamp))
    rejected = {}
    for track in build_tracks(items):
        # A torso-locked detection follows a moving field player with almost
        # constant relative position. A genuine incoming/outgoing track survives.
        # Check short runs within a mixed track, including stationary shirt logos.
        run = []
        for x in track:
            box, gap = x.closest_field_player
            if box is None or gap > 0.04 or box[3] <= box[1] or x.actor == "keeper":
                run.clear()
                continue
            a, b, c, d = box
            rel = ((x.center[0] - (a + c) / 2) / (d - b), (x.center[1] - b) / (d - b))
            if not 0 <= rel[1] < 0.72:
                run.clear()
                continue
            if run and (x.timestamp - run[-1][0].timestamp > 0.16 or math.dist(rel, run[0][1]) > 0.10):
                run.clear()
            run.append((x, rel))
            if len(run) >= 4 and x.timestamp - run[0][0].timestamp >= 0.28:
                if rejected.get(id(run[-2][0])) != "person_locked":
                    for locked, _ in run:
                        rejected[id(locked)] = "person_locked"
                rejected[id(x)] = "person_locked"
        for i, x in enumerate(track):
            bins = cells[cell(x)]
            nearby = track[max(0, i - 2) : i + 3]
            moving = any(math.dist(y.center, x.center) > max(step, x.diameter) for y in nearby)
            if len(bins) >= 3 and max(bins) - min(bins) >= 5 and not moving and x.actor != "keeper":
                rejected[id(x)] = "recurring_background"
            # Broad upper bound for projected size at ground level. Airborne
            # points above the box cannot be assigned a reliable depth.
            depth = pitch.depth(x.center)
            if (
                0 <= depth <= 1.2
                and x.diameter > pitch.width * 0.085 / (1 + 2 * depth)
                and x.actor != "keeper"
            ):
                rejected[id(x)] = "implausible_size"
    kept, discarded = [], []
    for raw, x in zip(values, items):
        if id(x) in rejected:
            discarded.append({"time": raw.timestamp, "center": raw.center, "reason": rejected[id(x)]})
        else:
            kept.append(raw)
    return kept, {"counts": dict(Counter(x["reason"] for x in discarded)), "discarded": discarded}


@dataclass
class Frame:
    time: float
    keeper: Point | None
    height: float
    others: list[Point]
    other_heights: list[float] = field(default_factory=list)
    track_id: int | None = None


def frames(store, start: float, end: float) -> list[Frame]:
    """All detected players, including frames without a ball or confirmed keeper."""
    rows = store.connection.execute(
        """SELECT f.timestamp,f.keeper_track_id,f.keeper_identity_status,
        d.track_id,d.x1,d.y1,d.x2,d.y2 FROM frames f LEFT JOIN detections d
        ON f.frame_index=d.frame_index AND d.class_id=0
        WHERE f.timestamp>=? AND f.timestamp<? ORDER BY f.timestamp,d.confidence DESC""",
        (start, end),
    )
    result = []
    for t, group in groupby(rows, lambda r: r[0]):
        frame = Frame(t, None, 0.0, [])
        decision = getattr(store, "review_identity", {}).get(t)
        for _, kid, status, tid, a, b, c, d in group:
            if a is None or d <= b or c <= a:
                continue
            foot = ((a + c) / 2, d)
            if decision is not None:
                kid, status = decision.track, "confirmed"
            if kid is not None and tid == kid:
                if frame.keeper is None and status in ("confirmed", "legacy"):
                    frame.keeper, frame.height = foot, d - b
                    frame.track_id = tid
            else:
                frame.others.append(foot)
                frame.other_heights.append(d-b)
        result.append(frame)
    return result


def event(cat: str, kind: str, start: float, end: float, **evidence) -> dict:
    return {
        "category": cat,
        "kind": kind,
        "start": start,
        "end": end,
        "evidence": evidence,
        "status": "proposal",
    }


def trajectories(motion: dict, pitch: Pitch, lookup: dict, checks=None) -> list[dict]:
    events = []
    w = pitch.width
    ambiguous = set(motion["ambiguous_times"])
    for _, rows in groupby(motion["path"], lambda x: x["segment"]):
        chain = []
        for row in rows:
            t = row["time"]
            if t in ambiguous or row["phase"] == "unverified":
                chain.clear()
                continue
            if chain and t - chain[-1][0] > 0.16 and not row.get("bridged"):
                chain.clear()
            x, y = row["center"]
            dx, dy = row["camera_shift"]
            p = (x - dx, y - dy)
            chain = [v for v in chain if t - v[0] <= 0.65]
            chain.append((t, p))
            if len(chain) < 4:
                continue
            a, q = chain[0]
            speed = math.dist(q, p) / max(0.001, t - a) / w
            if speed < 0.20 or t - a < 0.1:
                continue
            if checks is not None:
                checks["fast_windows"] += 1
            # Growing apparent diameter provides a second approach cue for
            # rising shots. Never promote a projected goal to a confirmed score.
            diameters = motion.get("diameters", {})
            initial = diameters.get(a)
            final = diameters.get(t)
            if (
                initial
                and final
                and final > initial * 1.65
                and final > 0.013 * w
                and p[1] < q[1]
                and pitch.inside(pitch.goal, p)
                and any(pitch.inside(pitch.area, pt) for _, pt in chain)
            ):
                events.append(
                    event(
                        "A",
                        "rising_shot_candidate",
                        a,
                        t,
                        size_ratio=final / initial,
                        requires_visual_confirmation=True,
                    )
                )
            # Side entry, regardless of who clears or intercepts it.
            if (
                not pitch.inside(pitch.area, q)
                and pitch.inside(pitch.area, p)
                and abs(p[0] - q[0]) > 0.075 * w
                and abs(q[0] - pitch.spot[0]) > abs(p[0] - pitch.spot[0])
            ):
                events.append(event("B", "cross_into_box", a, t, speed_widths_s=speed))
            # Increasing image y alone is insufficient. Require a fast approach
            # from the field into the near goal corridor.
            if p[1] - q[1] > 0.075 * w and speed > 0.34 and pitch.depth(p) < 0.52 and pitch.depth(q) > 0.05:
                left, right = pitch.posts
                if left - 0.16 * w <= p[0] <= right + 0.16 * w:
                    kind = "shot_toward_goal" if left <= p[0] <= right else "shot_wide_candidate"
                    if pitch.depth(p) <= 0 and left <= p[0] <= right:
                        kind = "possible_goal_line_crossing"
                    events.append(
                        event("A", kind, a, t, speed_widths_s=speed, requires_visual_confirmation=True)
                    )
            mid = chain[len(chain) // 2][1]
            u, v = np.subtract(mid, q), np.subtract(p, mid)
            if (
                np.dot(u, v) < 0
                and min(np.linalg.norm(u), np.linalg.norm(v)) > 0.03 * w
                and pitch.woodwork_distance(mid) < 0.02 * w
            ):
                events.append(event("A", "possible_woodwork", a, t, requires_visual_confirmation=True))
    for action in motion["actions"]:
        kind = action["kind"]
        if action["category"] == "C":
            events.append(event("C", kind, action["start"], action["end"], phases=action["phases"]))
        elif kind in ("keeper_control", "direction_change_near_keeper"):
            if any(e["category"] == "A" and 0 <= action["near_start"] - e["end"] <= 0.6 for e in events):
                events.append(event("A", "save_candidate", action["start"], action["end"]))
            elif action["incoming"] and kind == "keeper_control":
                first = lookup.get(action["start"])
                f = lookup.get(action["near_start"])
                if first and f and first.keeper and f.keeper:
                    pressure = any(math.dist(p, f.keeper) < 1.25 * f.height for p in f.others)
                    advanced = pitch.depth(f.keeper) - pitch.depth(first.keeper) > 0.12
                    if pressure and advanced:
                        events.append(event("B", "interception_candidate", action["start"], action["end"]))
                    elif not pressure and not advanced:
                        events.append(
                            event(
                                "C",
                                "unpressured_reception_candidate",
                                action["start"],
                                action["end"],
                                pass_origin_unverified=True,
                            )
                        )
    return events


def keeper_runs(samples: list[Frame], pitch: Pitch) -> list[dict]:
    events = []
    history = []
    for f in samples:
        if f.keeper is None:
            history.clear()
            continue
        if history and f.time - history[-1].time > 0.22:
            history.clear()
        history = [x for x in history if f.time - x.time <= 1.2]
        history.append(f)
        old = history[0]
        if f.time - old.time < 0.6 or pitch.depth(f.keeper) - pitch.depth(old.keeper) < 0.22:
            continue
        if math.dist(old.keeper, f.keeper) < 0.42 * old.height:
            continue
        nearest = min((math.dist(p, f.keeper) for p in f.others), default=math.inf)
        if nearest < 1.6 * f.height or pitch.inside(pitch.small, old.keeper):
            kind = "one_on_one_candidate" if nearest < 0.75 * f.height else "sweeping_run"
            events.append(event("B", kind, old.time, f.time, role_unverified=True))
    return events


def build_up(motion: dict, lookup: dict, pitch: Pitch) -> list[dict]:
    events = []
    ambiguous = set(motion["ambiguous_times"])
    for _, rows in groupby(motion["path"], lambda x: x["segment"]):
        near = []
        held = []
        release = None
        for row in rows:
            t = row["time"]
            f = lookup.get(t)
            if not f or not f.keeper or t in ambiguous or row["phase"] == "unverified":
                near, held, release = [], [], None
                continue
            if near and t - near[-1].time > 0.16:
                near = []
            p = row["center"]
            distance = math.dist(p, f.keeper) / f.height
            # A sustained body-height interval followed by a separation at
            # hand height or a drop to foot height before the kick.
            height = (f.keeper[1] - p[1]) / f.height
            lateral = abs(f.keeper[0] - p[0]) / f.height
            if held and t - held[-1] > 0.16:
                held = []
            if release and t - release[1] > 0.65:
                release = None
            if 0.28 < height < 0.85 and lateral < 0.34:
                held.append(t)
                if len(held) >= 4 and t - held[0] >= 0.32:
                    release = (held[0], t, False)
            elif release:
                if distance < 0.32:
                    release = (release[0], release[1], True)
                if (
                    lateral > 0.68
                    and (height > 0.25 or release[2])
                    and all(math.dist(p, q) > 0.32 * f.height for q in f.others)
                ):
                    events.append(
                        event("C", "punt_candidate" if release[2] else "throw_candidate", release[0], t)
                    )
                    release = None
                    held = []
            if distance <= 0.32 and all(math.dist(p, q) > 0.32 * f.height for q in f.others):
                near.append(f)
                if (
                    len(near) >= 6
                    and t - near[0].time >= 0.8
                    and math.dist(f.keeper, near[0].keeper) > 0.65 * f.height
                ):
                    events.append(event("C", "dribble_candidate", near[0].time, t))
            else:
                if (
                    near
                    and near[-1].time - near[0].time >= 0.4
                    and distance > 0.65
                    and t - near[-1].time <= 0.16
                ):
                    kind = (
                        "goal_kick_candidate"
                        if pitch.inside(pitch.small, near[0].keeper)
                        else "pass_candidate"
                    )
                    events.append(event("C", kind, near[0].time, t))
                near = []
    return events


def restarts(balls: list[BallObservation], lookup: dict, pitch: Pitch, checks=None) -> list[dict]:
    """Search before static suppression: stationary ball + formation + observed restart."""
    events = []
    w = pitch.width
    for track in build_tracks([replace(b, flags=[]) for b in balls]):
        if len(track) < 6:
            continue
        anchor = track[0]
        for i, x in enumerate(track[1:], 1):
            if math.dist(anchor.center, x.center) < 0.012 * w:
                continue
            f = lookup.get(anchor.timestamp)
            p = anchor.center
            if f and track[i - 1].timestamp - anchor.timestamp >= 0.6 and f.others:
                if checks is not None:
                    checks["rest_then_motion_with_players"] += 1
                inside = [q for q in f.others if pitch.inside(pitch.area, q)]
                taker = min(math.dist(q, p) for q in f.others) < 0.085 * w
                kind = None
                if taker and any(math.dist(p, c) < 0.055 * w for c in pitch.corners) and len(inside) >= 3:
                    kind = "opponent_corner_candidate"
                elif (
                    taker
                    and math.dist(p, pitch.spot) < 0.035 * w
                    and f.keeper
                    and abs(pitch.depth(f.keeper)) < 0.17
                    and len(inside) <= 2
                ):
                    kind = "penalty_candidate"
                elif taker and 1 < pitch.depth(p) < 2.5 and abs(p[0] - pitch.spot[0]) < 0.9 * w:
                    wall = any(sum(math.dist(q, r) < 0.115 * w for r in inside) >= 3 for q in inside)
                    if wall:
                        kind = "dangerous_free_kick_candidate"
                if checks is not None and kind:
                    checks["restart_formations"] += 1
                for y in track[i:]:
                    if y.timestamp - x.timestamp > 0.7:
                        break
                    toward_box = math.dist(y.center, pitch.spot) < math.dist(p, pitch.spot)
                    if (
                        kind
                        and math.dist(y.center, p) > 0.06 * w
                        and (kind == "penalty_candidate" or toward_box)
                    ):
                        events.append(
                            event("D", kind, anchor.timestamp, y.timestamp, players_in_area=len(inside))
                        )
                        break
            anchor = x
    return events


def detect(values, originals, shifts, baseline, rules, samples, pitch, *, reactions=None):
    from .math_review import global_motion

    lookup = {f.time: f for f in samples}
    kept, audit = filter_balls(values, pitch, shifts)
    motion = global_motion(kept, originals, shifts, baseline, rules)
    sizes = {(b.timestamp, round(b.center[0], 3), round(b.center[1], 3)): b.diameter for b in kept}
    diameters = {
        r["time"]: sizes.get((r["time"], round(r["center"][0], 3), round(r["center"][1], 3)))
        for r in motion["path"]
    }
    joined, links = bridge(motion, pitch.width)
    sequences, stats = phases(joined["path"], lookup, pitch, event)
    checks = Counter()
    findings = (
        sequences
        + trajectories(dict(joined, diameters=diameters), pitch, lookup, checks)
        + keeper_runs(samples, pitch)
        + build_up(motion, lookup, pitch)
    )
    # A resting ball can be an actual restart. Do not mask it as background.
    findings += restarts(values, lookup, pitch, checks)
    stats.update(checks)
    # Report contiguous evidence once per event type, not once per frame.
    merged = []
    for _, items in groupby(sorted(findings, key=lambda e: (e["kind"], e["start"])), lambda e: e["kind"]):
        current = None
        for e in items:
            if current and e["start"] <= current["end"] + 0.16:
                current["end"] = max(current["end"], e["end"])
            else:
                current = e
                merged.append(current)
    result = {
        "motion": motion,
        "filter": audit,
        "bridges": links,
        "phase_counts": stats,
        "decisions": decisions(merged, stats, pitch.corners),
        "events": sorted(merged, key=lambda e: e["start"]),
        "frames": len(samples),
        "keeper_frames": sum(f.keeper is not None for f in samples),
        "corner_areas": len(pitch.corners),
    }
    if reactions is not None:
        from .review_reactions import review

        result["reaction_review"] = review(motion, lookup, pitch, reactions, kept, shifts)
    return result


def plan(events: list[dict], snapshot: list[dict], lo: float, hi: float) -> list[dict]:
    """Merge action cores, never just overlapping context padding."""
    groups = []
    for e in sorted(events, key=lambda x: x["start"]):
        if not lo <= e["start"] <= e["end"] <= hi:
            raise ValueError("Football event outside source")
        if groups and e["start"] <= groups[-1]["end"] + (0.95 if "D" in groups[-1]["categories"] else 0.4):
            g = groups[-1]
            g["end"] = max(g["end"], e["end"])
            if e["category"] not in g["categories"]:
                g["categories"].append(e["category"])
            if e["kind"] not in g["kinds"]:
                g["kinds"].append(e["kind"])
        else:
            groups.append(
                {
                    "start": e["start"],
                    "end": e["end"],
                    "categories": [e["category"]],
                    "kinds": [e["kind"]],
                    "heuristic": [],
                }
            )
    for g in groups:
        g["clip_start"] = max(lo, g["start"] - max(PADDING[k][0] for k in g["categories"]))
        g["clip_end"] = min(hi, g["end"] + max(PADDING[k][1] for k in g["categories"]))
    for i, c in enumerate(snapshot, 1):
        if not c["accepted"] or c.get("continuation_absorbed") or not lo <= c["trigger_time"] < hi:
            continue
        a = max(lo, min(c.get("action_start") or c["trigger_time"], c["trigger_time"]))
        b = min(hi, max(c.get("action_end") or c["trigger_time"], c["trigger_time"]))
        hits = [g for g in groups if g["start"] <= b and g["end"] >= a and not g["heuristic"]]
        if hits:
            g = hits[0]
            # One accepted historical action core can already span several
            # related phases. Absorb those cores once, never other padded clips.
            for other in hits[1:]:
                for field in ("categories", "kinds"):
                    g[field].extend(k for k in other[field] if k not in g[field])
                g["clip_start"] = min(g["clip_start"], other["clip_start"])
                g["clip_end"] = max(g["clip_end"], other["clip_end"])
                g["end"] = max(g["end"], other["end"])
                groups.remove(other)
        else:
            g = {
                "start": a,
                "end": b,
                "categories": [],
                "kinds": [],
                "heuristic": [],
                "clip_start": a,
                "clip_end": b,
            }
            groups.append(g)
        g["heuristic"].append(i)
        g["start"] = min(g["start"], a)
        g["end"] = max(g["end"], b)
        g["clip_start"] = max(lo, min(g["clip_start"], c["start"], a))
        g["clip_end"] = min(hi, max(g["clip_end"], c["end"], b))
    return sorted(groups, key=lambda g: g["start"])


def compare(snapshot, sources, scenes):
    visual = {s["candidate"]: s.get("qwen", {}) for s in scenes}
    result = []
    for i, c in enumerate(snapshot, 1):
        events = [
            e
            for src in sources
            if src["start"] <= c["trigger_time"] < src["end"]
            for e in src["events"]
            if e["start"] < max(c["end"], c.get("action_end") or 0)
            and e["end"] > min(c["start"], c.get("action_start") or c["start"])
        ]
        result.append(
            {
                "candidate": i,
                "heuristic_accepted": c["accepted"],
                "heuristic_category": c["category"],
                "categories": sorted({e["category"] for e in events}),
                "kinds": sorted({e["kind"] for e in events}),
                "qwen": {k: v["categories"] for k, v in visual.get(i, {}).items()} or None,
            }
        )
    return result
