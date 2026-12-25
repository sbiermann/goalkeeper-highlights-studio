"""Look for executed deliveries before the score threshold, independently per source."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import dist
from statistics import median

from .football_math import Frame, event
from .math_path import stabilize
from .pitch import Pitch
from .qwen_ball_evidence import BallObservation, build_tracks, supported
from .review_context import segments


@dataclass(frozen=True)
class Reaction:
    players: float
    start: float
    end: float
    displacement: float


def reaction_seeds(samples: list[Frame], pitch: Pitch) -> dict[float, Reaction]:
    """Pair a sustained crowd with a continuous keeper run of at most one second.

    Index the result by possible flight start. The keeper can react just before
    the first measured ball position or up to a second later.
    """
    times = [f.time for f in samples]
    crowd = [sum(pitch.inside(pitch.area, q) for q in f.others) for f in samples]
    runs = []
    for i, first in enumerate(samples):
        if not first.keeper or not first.height:
            continue
        best = 0.0
        for j in range(i + 1, len(samples)):
            last = samples[j]
            if (
                last.time - first.time > 1.000001
                or last.time - samples[j - 1].time > 0.16
                or last.track_id != first.track_id
                or not last.keeper
                or not last.height
            ):
                break
            distance = dist(first.keeper, last.keeper) / max(first.height, last.height)
            if distance >= 0.75 and distance > best:
                runs.append((first.time, last.time, distance))
                best = distance
    seeds = {}
    for start, end, distance in runs:
        for i in range(bisect_left(times, end - 1.000001), bisect_right(times, start + 0.400001)):
            t = times[i]
            if t in seeds and seeds[t].displacement >= distance:
                continue
            players = median(crowd[bisect_left(times, t - 0.400001) : bisect_right(times, t + 1.000001)])
            if players >= 5:
                seeds[t] = Reaction(players, start, end, distance)
    return seeds


def _flights(paths, seeds: dict[float, Reaction], pitch: Pitch, origin: str) -> list[dict]:
    """Only use continuous measured positions. Never project height onto the pitch."""
    hits = []
    for path in paths:
        for i, (t, first) in enumerate(path):
            reaction = seeds.get(t)
            if not reaction:
                continue
            length = 0.0
            for j in range(i + 1, len(path)):
                u, point = path[j]
                if u - t > 0.500001 or not 0 < u - path[j - 1][0] <= 0.160001:
                    break
                length += dist(path[j - 1][1], point)
                travel = dist(first, point)
                if j - i < 2 or u - t < 0.099999 or travel <= 0.075 * pitch.width or travel < 0.80 * length:
                    continue
                # A misplaced single detection followed by a static dot is not a flight.
                if not any(
                    min(dist(first, mid), dist(mid, point)) > 0.15 * travel for _, mid in path[i + 1 : j]
                ):
                    continue
                hits.append(
                    event(
                        "D",
                        "reactive_delivery_candidate",
                        t,
                        u,
                        path_source=origin,
                        players_in_area=reaction.players,
                        keeper_start=reaction.start,
                        keeper_end=reaction.end,
                        keeper_heights=round(reaction.displacement, 3),
                        travel_goal_widths=round(travel / pitch.width, 3),
                        flight_start=first,
                        flight_end=point,
                        measured_positions=j - i + 1,
                        role_unverified=True,
                        requires_visual_confirmation=True,
                    )
                )
                break
    return hits


def review(
    motion: dict,
    frames: dict[float, Frame],
    pitch: Pitch,
    seeds: dict[float, Reaction],
    observations: list[BallObservation],
    shifts: dict,
) -> dict:
    """Recheck filtered raw observations independently of the global optimizer.

    A second hypothesis can support a delivery, never a keeper touch. Work on
    copies so linking does not mutate the cached ball or the primary track.
    """
    times = sorted(t for t in frames if t in seeds)
    if not times:
        return {"reaction_frames": 0, "alternative_tracks": 0, "events": []}
    primary = [[(m.t, m.point) for m in group] for group in segments(motion, frames)]
    hits = _flights(primary, seeds, pitch, "selected")
    blocked = sorted(motion["ambiguous_times"])
    candidates = []
    for obs in observations:
        t = obs.timestamp
        i = bisect_right(times, t)
        if i and t - times[i - 1] <= 0.500001:
            candidates.append(stabilize(obs, shifts.get(t, (0.0, 0.0))))
    alternatives = []
    for track in build_tracks(candidates):
        path = None
        for x in track:
            if x.timestamp in blocked or not supported(x):
                path = None
                continue
            if path is None or bisect_right(blocked, path[-1][0]) < bisect_right(blocked, x.timestamp):
                path = []
                alternatives.append(path)
            path.append((x.timestamp, x.center))
    hits += _flights(alternatives, seeds, pitch, "alternative")
    # Keep one explanation per burst, preferring the primary path.
    chosen = []
    for hit in sorted(hits, key=lambda e: e["start"]):
        if chosen and hit["start"] <= chosen[-1]["end"] + 0.25:
            if (
                chosen[-1]["evidence"]["path_source"] == "alternative"
                and hit["evidence"]["path_source"] == "selected"
            ):
                chosen[-1] = hit
            continue
        chosen.append(hit)
    return {"reaction_frames": len(times), "alternative_tracks": len(alternatives), "events": chosen}
