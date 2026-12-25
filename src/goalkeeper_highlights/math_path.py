"""Source-local Viterbi search with a Kalman state per surviving motion mode."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .qwen_ball_evidence import BallObservation, build_tracks

Point = tuple[float, float]


@dataclass(slots=True)
class Node:
    score: float
    obs: BallObservation
    mode: str
    xy: Point
    velocity: Point
    covariance: tuple[float, float, float]
    previous: Node | None
    restart: bool


def stabilize(obs: BallObservation, shift: Point) -> BallObservation:
    dx, dy = shift

    def move(box):
        a, b, c, d = box
        return a - dx, b - dy, c - dx, d - dy

    return replace(
        obs,
        box=move(obs.box),
        keeper=move(obs.keeper) if obs.keeper else None,
        other_people=tuple(map(move, obs.other_people)),
        flags=[],
        track=-1,
    )


def transition(old: Node, obs: BallObservation, mode: str, reward: float) -> Node | None:
    """Independent x/y constant velocity filters sharing covariance. A more
    agile mode tolerates accelerations and contact-related direction changes.
    """
    dt = obs.timestamp - old.obs.timestamp
    h = max(old.obs.keeper_height, obs.keeper_height)
    size = max(old.obs.diameter, obs.diameter)
    ratio = size / max(1.0, min(old.obs.diameter, obs.diameter))
    distance = math.dist(old.obs.center, obs.center)
    if ratio > 2.3 or distance > max(2.5 * size, 9 * h * dt):
        return None
    if dt > 0.18 and (
        old.obs.actor in ("field_player", "ambiguous") or obs.actor in ("field_player", "ambiguous")
    ):
        return None
    p, c, v = old.covariance
    q = ((6 if mode == "smooth" else 45) * h) ** 2
    p, c, v = p + 2 * dt * c + dt * dt * v + q * dt**4 / 4, c + dt * v + q * dt**3 / 2, v + q * dt**2
    r = max(1.5, 0.24 * size) ** 2
    variance = p + r
    predicted = tuple(x + dt * u for x, u in zip(old.xy, old.velocity))
    delta = tuple(x - y for x, y in zip(obs.center, predicted))
    error = sum(x * x for x in delta) / variance
    if error > 25 or (dt > 0.18 and math.hypot(*delta) > max(2 * size, 0.24 * h)):
        return None
    gain, speed_gain = p / variance, c / variance
    xy = tuple(x + gain * d for x, d in zip(predicted, delta))
    velocity = tuple(u + speed_gain * d for u, d in zip(old.velocity, delta))
    cost = (
        0.18 * error
        + 0.18 * math.log(variance / r)
        + 0.4 * abs(math.log(ratio))
        + 0.24 * (old.mode != mode)
        + 0.11 * (mode == "agile")
        + 4 * max(0.0, dt - 0.07)
    )
    return Node(
        old.score + reward - cost,
        obs,
        mode,
        xy,
        velocity,
        ((1 - gain) * p, (1 - gain) * c, v - speed_gain * c),
        old,
        False,
    )


def optimize(
    values: list[BallObservation], originals: set[int], shifts: dict[float, Point]
) -> tuple[list, dict]:
    """Max-sum dynamic programming. Skip detections freely, pay for restarts.
    Each detection/mode retains the best predecessor and its filter state.
    """
    groups = defaultdict(list)
    cached = set()
    for x in values:
        y = stabilize(x, shifts.get(x.timestamp, (0.0, 0.0)))
        groups[x.timestamp].append(y)
        if id(x) in originals:
            cached.add(id(y))
    active = []
    best = None
    penalties = {}
    for track in build_tracks([x for items in groups.values() for x in items]):
        if len(track) < 3:
            continue
        stationary = track[-1].timestamp - track[0].timestamp >= 0.3 and max(
            math.dist(x.center, track[0].center) for x in track
        ) < max(3.0, 0.5 * track[0].diameter)
        body_locked = False
        if all(x.keeper and x.foot for x in track):
            offsets = [
                (
                    (x.center[0] - (x.keeper[0] + x.keeper[2]) / 2) / x.keeper_height,
                    (x.center[1] - x.keeper[3]) / x.keeper_height,
                )
                for x in track
            ]
            body_locked = max(math.dist(o, offsets[0]) for o in offsets) < 0.08
        for x in track:
            if stationary or body_locked:
                penalties[id(x)] = "static" if stationary else "shoe"
    ambiguous = set()
    for t, items in sorted(groups.items()):
        active = [a for a in active if t - a.obs.timestamp <= 0.48]
        new = []
        for x in items:
            if id(x) in penalties:
                continue
            reward = 0.68 + min(0.85, x.confidence) + 0.35 * (id(x) in cached)
            if x.foot:
                reward -= 0.20
            for mode in ("smooth", "agile"):
                start = Node(
                    (best.score if best else 0.0) + reward - 3.0,
                    x,
                    mode,
                    x.center,
                    (0.0, 0.0),
                    (4.0, 0.0, (4 * x.keeper_height) ** 2),
                    best,
                    True,
                )
                choices = [start]
                for a in active:
                    node = transition(a, x, mode, reward)
                    if node:
                        choices.append(node)
                new.append(max(choices, key=lambda a: a.score))
        # Near-tied paths on spatially separate balls do not prove a touch.
        if new:
            winner = max(new, key=lambda a: a.score)
            if any(
                winner.score - a.score < 0.15
                and math.dist(winner.obs.center, a.obs.center) > max(winner.obs.diameter, a.obs.diameter)
                for a in new
            ):
                ambiguous.add(t)
        active.extend(new)
        for node in new:
            if node.score > (best.score if best else 0.0):
                best = node
    segments = []
    selected = {}
    split = True
    while best:
        selected[best.obs.timestamp] = best
        if not segments or split:
            segments.append([])
        segments[-1].append(best.obs)
        split = best.restart
        best = best.previous
    paths = [list(reversed(s)) for s in reversed(segments)]
    summary = {
        "ambiguous_times": sorted(ambiguous.intersection(selected)),
        "selected_frames": len(selected),
        "segments": len(paths),
        "modes": dict(Counter(n.mode for n in selected.values())),
        "penalties": dict(Counter(penalties.values())),
        "selected_original_frames": sum(id(n.obs) in cached for n in selected.values()),
    }
    return paths, summary


def phases(paths: list[list[BallObservation]]) -> list[list]:
    """Trace possession hypotheses. A hidden interval cannot establish a
    touch, start control or release the ball. Require reacquisition first.
    """
    events = []
    for path in paths:
        state = "free"
        near = []
        history = []
        last = None
        for x in path:
            if x.keeper is None or x.actor in ("field_player", "ambiguous"):
                state, near, history, last = "free", [], [], None
                continue
            if last and x.timestamp - last.timestamp > 0.16:
                if (
                    state == "controlled"
                    and x.actor == "keeper"
                    and x.timestamp - last.timestamp <= 0.48
                    and math.dist(last.center, x.center) < 0.6 * x.keeper_height
                ):
                    history.append(["occluded", last.timestamp, x.timestamp])
                    state = "reacquired"
                    history.append(["reacquired", x.timestamp])
                    near = []
                else:
                    state, near, history = "free", [], []
            if x.actor == "keeper":
                if state == "free":
                    state = "near"
                    history = [["near", x.timestamp]]
                    if last and x.timestamp - last.timestamp <= 0.16 and last.gap > x.gap:
                        history.insert(0, ["approach_candidate", last.timestamp])
                near.append(x)
                if (
                    state in ("near", "reacquired")
                    and len(near) >= 3
                    and x.timestamp - near[0].timestamp >= 0.32
                ):
                    state = "controlled"
                    history.append(["control_candidate", x.timestamp])
            elif state == "controlled" and last and x.gap > last.gap:
                history.append(["departure_candidate", x.timestamp])
                events.append(history)
                state, near, history = "free", [], []
            else:
                state, near, history = "free", [], []
            last = x
        if history and state in ("controlled", "reacquired"):
            events.append(history)
    return events
