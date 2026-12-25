"""Actor and execution evidence for recall-first review, in source-local windows."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from statistics import median

from .football_math import Frame, event
from .football_sequences import position
from .pitch import Pitch, Point


@dataclass(frozen=True)
class Measurement:
    t: float
    point: Point
    keeper_gap: float
    other_gap: float
    height: float
    track_id: int | None


def segments(motion: dict, frames: dict[float, Frame]) -> list[list[Measurement]]:
    """Never borrow an actor from another frame or infer contact inside a link."""
    bad = set(motion["ambiguous_times"])
    groups = []
    last = None
    for row in motion["path"]:
        t = row["time"]
        f = frames.get(t)
        if not f or t in bad or row["phase"] in ("ambiguous", "unverified") or row.get("bridged"):
            last = None
            continue
        if last is None or row["segment"] != last["segment"] or not 0 < t - last["time"] <= 0.16:
            groups.append([])
        p = row["center"]
        keeper = dist(p, f.keeper) / f.height if f.keeper and f.height else float("inf")
        other = min(
            (
                dist(p, foot) / max(1, f.other_heights[i] if i < len(f.other_heights) else f.height)
                for i, foot in enumerate(f.others)
            ),
            default=float("inf"),
        )
        groups[-1].append(Measurement(t, position(row), keeper, other, f.height, f.track_id))
        last = row
    return groups


def quick_touches(groups: list[list[Measurement]], pitch: Pitch) -> list[dict]:
    """A measured turn at the feet can last one frame, including after a whistle."""
    actions = []
    for group in groups:
        # A controlled stop is useful technique even when play ends there.
        # Require a moving approach, then a settled ball at an uncontested foot.
        for a, b, c, d in zip(group, group[1:], group[2:], group[3:]):
            if (
                not all(m.height and m.track_id == c.track_id and m.other_gap > 0.4 for m in (a, b, c, d))
                or pitch.depth(c.point) < -0.04
                or max(c.keeper_gap, d.keeper_gap) > 0.25
            ):
                continue
            if (
                a.keeper_gap > b.keeper_gap > c.keeper_gap
                and a.keeper_gap - c.keeper_gap > 0.30
                and dist(a.point, c.point) > 0.30 * c.height
                and dist(b.point, c.point) > 0.08 * c.height
                and dist(c.point, d.point) / (d.t - c.t) < 0.3 * dist(b.point, c.point) / (c.t - b.t)
            ):
                actions.append(
                    event(
                        "C",
                        "controlled_reception",
                        a.t,
                        d.t,
                        actor="keeper",
                        contact=c.t,
                        evidence_frames=4,
                    )
                )
        for a, b, c in zip(group, group[1:], group[2:]):
            if b.keeper_gap > 0.26 or b.other_gap < 0.42 or pitch.depth(b.point) < -0.04:
                continue
            if (
                not (a.track_id == b.track_id == c.track_id)
                or min(a.keeper_gap, c.keeper_gap) <= b.keeper_gap
                or not a.height
                or not c.height
                or min(a.other_gap, c.other_gap) < 0.20
            ):
                continue
            u, v = dist(a.point, b.point), dist(b.point, c.point)
            if min(u, v) < 0.10 * b.height or max(u, v) > 1.25 * b.height:
                continue
            cosine = (dist(a.point, c.point) ** 2 - u * u - v * v) / (2 * u * v)
            if cosine < 0.60:
                actions.append(
                    event(
                        "C",
                        "direct_touch_candidate",
                        a.t,
                        c.t,
                        actor="keeper",
                        contact=b.t,
                        evidence_frames=3,
                    )
                )
    return actions


def assess(
    group: dict, paths: list[list[Measurement]], frames: dict[float, Frame], pitch: Pitch, scores: dict
) -> str:
    """Only demote isolated weak evidence. Preserve independent shots/contacts."""
    if "reactive_delivery_candidate" in group["kinds"]:
        return "keeper_reaction_with_flight"
    if set(group["kinds"]) - {"clearance_candidate"}:
        return "independent_action"
    if not group["score_only"] and not group["kinds"]:
        return "action_review"
    a, b = group["start"], group["end"]
    near = [f for f in frames.values() if a - 1 <= f.time <= b + 1]
    if any(scores[f.time][2] >= 75 or scores[f.time][3] >= 90 for f in near):
        return "keeper_or_restart"
    width = pitch.width
    crowd = median([sum(pitch.inside(pitch.area, q) for q in f.others) for f in near] or [0])
    # A keeper moving across goal during a crowded restart is worth reviewing
    # even if the ball disappears. This is not proof of a kick.
    keepers = [f for f in near if f.keeper and f.height]
    if (
        crowd >= 5
        and keepers
        and any(
            keepers[0].track_id == f.track_id
            and dist(keepers[0].keeper, f.keeper) > 0.75 * max(f.height, keepers[0].height)
            for f in keepers
        )
    ):
        return "keeper_reaction_in_crowd"
    if group["kinds"] == ["clearance_candidate"]:
        return "isolated_field_clearance"
    field_exit = False
    settled = False
    delivered = False
    outside = False
    for path in paths:
        if not path or path[-1].t < a - 1 or path[0].t > b + 2.5:
            continue
        local = [x for x in path if a - 1 <= x.t <= b + 2.5]
        if len(local) < 3:
            continue
        if any(x.keeper_gap < 0.39 and x.other_gap > 0.35 for x in local):
            return "near_keeper_review"
        if any(pitch.inside(pitch.small, x.point) for x in local):
            return "six_yard_threat"
        # Require a measured ball flight. Players walking into the box or a
        # tiny change in the position of a placed ball do not execute a kick.
        for i, x in enumerate(local):
            window = []
            for y in local[i + 1 :]:
                if y.t - x.t > 1.1:
                    break
                window.append(y)
            if not window:
                continue
            travel = max(dist(x.point, y.point) for y in window)
            if window[-1].t - x.t >= 0.4 and travel < 0.012 * width and x.other_gap < 0.35:
                settled = True
            if any(
                dist(x.point, y.point) > 0.075 * width
                and pitch.inside(pitch.area, y.point)
                and (
                    (
                        pitch.depth(x.point) - pitch.depth(y.point) > 0.18
                        and abs(y.point[0] - pitch.spot[0])
                        <= abs(x.point[0] - pitch.spot[0]) + 0.035 * width
                    )
                    or abs(x.point[0] - pitch.spot[0]) - abs(y.point[0] - pitch.spot[0]) > 0.06 * width
                )
                for y in window
            ):
                delivered = True
            if x.other_gap >= 0.38 or x.keeper_gap < 0.45 or not x.height:
                continue
            for y in window:
                if y.t - x.t < 0.08 or dist(x.point, y.point) < 0.045 * width:
                    continue
                side = abs(y.point[0] - pitch.spot[0]) - abs(x.point[0] - pitch.spot[0])
                outward = pitch.depth(y.point) - pitch.depth(x.point)
                if (
                    (side > 0.045 * width or outward > 0.15)
                    and y.height
                    and x.track_id == y.track_id
                    and y.keeper_gap > x.keeper_gap
                ):
                    field_exit = True
        if (
            all(pitch.depth(x.point) > 1 for x in local)
            and any(x.other_gap < 0.35 for x in local)
            and any(a <= x.t <= b and scores[x.t][4] >= 55 for x in local)
            and all(x.keeper_gap > 0.42 and x.height for x in local)
        ):
            outside = True
    if delivered:
        return "observed_delivery"
    if field_exit:
        return "isolated_field_clearance"
    if settled and crowd >= 3:
        return "setup_without_execution"
    if outside:
        return "field_play_outside_box"
    return "retain_uncertain_threat"


REVIEW_ONLY = {"isolated_field_clearance", "setup_without_execution", "field_play_outside_box"}


def select(
    proposals: list[dict], samples: list[Frame], pitch: Pitch, scores: dict, analyses: list[dict]
) -> tuple[list[dict], list[dict]]:
    frames = {f.time: f for f in samples}
    paths = [path for analysis in analyses for path in segments(analysis["motion"], frames)]
    selected, uncertain = [], []
    for group in proposals:
        reason = assess(group, paths, frames, pitch, scores)
        group["selection_reason"] = reason
        if reason in REVIEW_ONLY:
            uncertain.append(dict(group, reason=reason))
        else:
            selected.append(group)
    return selected, uncertain
