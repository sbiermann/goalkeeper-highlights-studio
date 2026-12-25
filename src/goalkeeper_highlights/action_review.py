"""Experimental action-first edit, independent of production acceptance."""

import itertools
from bisect import bisect_left, bisect_right
from math import dist
from statistics import median

from .football_math import event

RUN = {"sweeping_run", "one_on_one_candidate"}
CROSS = {"cross_into_box", "lateral_delivery_candidate"}
PAD = {"A": (5, 5), "B": (6, 4), "C": (4, 5), "D": (8, 6)}


def window(rows, times, a, b):
    return rows[bisect_left(times, a) : bisect_right(times, b)]


def evidence(rows, lookup, pitch):
    """Measure foot control, separation, lateral entry and sustained forward play."""
    near = []
    inside = []
    valid = []
    for r in rows:
        t = r["time"]
        f = lookup.get(t)
        p = r["center"]
        if not f or not f.keeper or not f.height:
            continue
        d = dist(f.keeper, p) / f.height
        if pitch.depth(p) < -0.04 and d < 0.55:
            continue
        valid.append((t, p, d, r["segment"]))
        if d < 0.42 and all(dist(o, p) > 0.35 * f.height for o in f.others):
            near.append(t)
            if pitch.inside(pitch.small, f.keeper) or pitch.inside(pitch.small, p):
                inside.append(t)
    release = None
    for i, (t, p, d, seg) in enumerate(valid):
        if d >= 0.42 or t not in near:
            continue
        # A stationary setup can disappear from the motion path before the kick.
        setup = t in inside and sum(t - 4 <= x <= t for x in inside) >= 5
        if not setup and sum(t - 0.65 <= x <= t for x in near) < 3:
            continue
        for u, q, g, j in valid[i + 1 :]:
            if u - t > 1.25:
                break
            if g > 0.8 and dist(p, q) > 0.06 * pitch.width and (seg == j or u - t < 0.65):
                release = (t, u)
                break
        if release:
            break
    return near, inside, release, valid


def plan_actions(events, baseline, scenes, scan, samples, pitch, lo, hi, *, verified_releases=None):
    lookup = {f.time: f for f in samples}
    paths = []
    for analysis in [scan] + [s["football_native"] for s in scenes if "football_native" in s]:
        m = analysis["motion"]
        bad = set(m["ambiguous_times"])
        path = sorted(
            (r for r in m["path"] if r["time"] not in bad and r["phase"] != "unverified"),
            key=lambda r: r["time"],
        )
        paths.append((path, [r["time"] for r in path]))

    def local(a, b):
        return max((window(rows, times, a, b) for rows, times in paths), key=len)

    times = [f.time for f in samples]
    proposals = []
    held = []

    def hold(e, reason):
        held.append(dict(e, reason=reason))

    # A heuristic alone never creates an accepted clip. Check for an observed
    # reception followed by independent ball movement around the trigger.
    pool = list(events)
    for s in scenes:
        if not s["heuristic"]["accepted"]:
            continue
        t = s["trigger"]
        if any(e["start"] <= t + 2 and e["end"] >= t - 2 for e in events):
            continue
        near, _, release, _ = evidence(local(t - 3, t + 3), lookup, pitch)
        if release:
            observed = event("C", "observed_release", near[0], release[1], release=release[0])
            pool.append(observed)
    for e in sorted(pool, key=lambda z: z["start"]):
        a, b = e["start"], e["end"]
        k = e["kind"]
        rows = local(a - 2, b + 7 if k in CROSS or k == "rising_shot_candidate" else b + 3)
        near, small, release, valid = evidence(rows, lookup, pitch)
        players = window(samples, times, a - 2, b + 0.5)
        crowd = median([sum(pitch.inside(pitch.area, o) for o in f.others) for f in players] or [0])
        entry = [(t, p) for t, p, d, j in valid if a - 1 <= t <= b + 0.3]
        lateral = bool(entry and max(abs(p[0] - pitch.spot[0]) for t, p in entry) > 0.32 * pitch.width)
        # Compare actual trajectories around a restart, not just player count.
        executed = False
        for t, p, _, seg in valid:
            if not a - 0.4 <= t <= b:
                continue
            travel = [
                q
                for u, q, _, j in valid
                if j == seg
                and 0.12 <= u - t <= 1.2
                and dist(p, q) > 0.11 * pitch.width
                and dist(q, pitch.spot) < dist(p, pitch.spot)
            ]
            if len(travel) >= 3:
                executed = True
                break
        if k in CROSS and any(
            z["kind"] == "dangerous_free_kick_candidate" and abs(z["start"] - a) < 2 for z in pool
        ):
            hold(e, "check_restart_first")
            continue
        # A loose cluster after the ball stops is not enough for a free kick.
        if k == "dangerous_free_kick_candidate":
            executed = (
                executed
                and sum(
                    b < t <= b + 1.5 and pitch.inside(pitch.area, q) and pitch.depth(q) < 0.75
                    for t, q, _, _ in valid
                )
                >= 3
            )
        if e["category"] == "C" and (
            not near
            or not any(a - 1 <= t <= b + 1 and d > 0.7 for t, _, d, _ in valid)
            and k != "dribble_candidate"
            and not release
        ):
            hold(e, "no_in_play_control")
            continue
        if k in RUN and (
            not any(a - 0.5 <= t <= b + 0.4 for t in near)
            or not any(a - 0.6 <= t <= b + 0.4 and d > 0.7 for t, _, d, _ in valid)
        ):
            hold(e, "run_without_live_ball")
            continue
        if e["category"] == "D" and not executed:
            hold(e, "restart_execution_unverified")
            continue
        if (
            k in CROSS
            and crowd >= 5
            and lateral
            and executed
            and any(
                t < a and pitch.depth(q) > 1.5 and any(j == seg and a <= u <= b for u, _, _, j in valid)
                for t, q, _, seg in valid
                if t >= a - 1
            )
            and not any(z["kind"] == "possible_goal_line_crossing" and 0 < a - z["end"] < 6 for z in pool)
        ):
            e = event(
                "D",
                "possible_corner" if not pitch.corners else "wide_restart_candidate",
                a,
                b,
                players_in_area=crowd,
                requires_visual_confirmation=True,
            )
        elif (k in CROSS or k == "rising_shot_candidate") and len(small) >= 4 and crowd <= 3:
            # A ball placed or controlled in the six-yard area is only a
            # restart hypothesis. Preserve any independently observed shot.
            if k == "rising_shot_candidate" and not any(
                z["kind"] in CROSS and abs(z["start"] - a) < 2 for z in pool
            ):
                proposals.append(e)
                continue
            e = event(
                "C",
                "goal_kick_setup_candidate",
                max(small[0], release[0] - 3) if release else small[0],
                release[1] if release else small[-1],
                requires_visual_confirmation=True,
            )
            if not release and not any(z["category"] == "C" and abs(z["start"] - a) < 4 for z in pool):
                hold(e, "setup_without_release")
                continue
        elif (
            k in CROSS
            and (not lateral or not executed)
            and not any(
                z["kind"] in ("catch_candidate", "clearance_candidate") and abs(z["start"] - a) < 2
                for z in pool
            )
        ):
            hold(e, "delivery_without_sustained_entry")
            continue
        if verified_releases is not None and k == "observed_release":
            verified_releases.append(e)
        proposals.append(e)
    groups = []
    for e in sorted(proposals, key=lambda z: z["start"]):
        a, b = e["start"], e["end"]
        prev = groups[-1] if groups else None
        gap = a - prev["end"] if prev else float("inf")
        continuing = prev and e["category"] == "C" and "C" in prev["categories"] and gap <= 3
        follow = (
            prev
            and gap <= 5
            and e["kind"] in CROSS
            and ("C" in prev["categories"] or "possible_goal_line_crossing" in prev["kinds"])
        )
        # Connect a second ball after a clearance only while play stays around
        # the keeper and no independent restart intervenes.
        second_ball = False
        if (
            prev
            and "clearance_candidate" in prev["kinds"]
            and e["kind"] in {"catch_candidate", "catch_after_delivery_candidate"}
            and gap <= 24
        ):
            intervening = local(prev["end"], a)
            second_ball = all(
                any(t <= r["time"] < t + 4 for r in intervening)
                for t in range(int(prev["end"]), int(a) - 3, 4)
            )
        if prev and (gap <= 1 or continuing or follow or second_ball):
            g = prev
            g["end"] = max(b, g["end"])
        else:
            g = {"start": a, "end": b, "categories": [], "kinds": [], "heuristic": []}
            groups.append(g)
        for key, val in (("categories", e["category"]), ("kinds", e["kind"])):
            if val not in g[key]:
                g[key].append(val)
    for g in groups:
        a, b = g["start"], g["end"]
        pre, post = map(max, zip(*(PAD[k] for k in g["categories"])))
        if "goal_kick_setup_candidate" in g["kinds"]:
            pre, post = (4 if b - a > 3 else 5), 6
        if "possible_goal_line_crossing" in g["kinds"]:
            pre, post = 7, 4
        if "distribution_candidate" in g["kinds"] and "receive_control_release" in g["kinds"] and b - a > 4:
            post = max(post, 7)
        if "C" in g["categories"]:
            # Allow for an approach and follow the departing ball while visible.
            rows = local(a - 6, b + 7)
            near, _, release, valid = evidence(rows, lookup, pitch)
            if near and a - 5 <= near[0] < a:
                pre = max(pre, a - near[0] + 1)
            if release:
                post = max(post, min(7, release[1] + 5 - b))
        g.update(clip_start=max(lo, a - pre), clip_end=min(hi, b + post))
    for left, right in itertools.pairwise(groups):
        if left["clip_end"] > right["clip_start"]:
            cut = (left["end"] + right["start"]) / 2
            left["clip_end"] = min(left["clip_end"], cut)
            right["clip_start"] = max(right["clip_start"], cut)
    uncertain = []
    for old in baseline:
        hits = [g for g in groups if g["start"] <= old["end"] and g["end"] >= old["start"]]
        for g in hits:
            g["heuristic"].extend(i for i in old["heuristic"] if i not in g["heuristic"])
        if not hits:
            uncertain.append(
                {k: v for k, v in old.items() if k not in ("clip", "clip_error")}
                | {"reason": "no_verified_action"}
            )
    return groups, uncertain, held
