"""Recall-first, source-local review. Scores rank evidence, not probabilities."""

import itertools
from bisect import bisect_left
from dataclasses import replace
from math import dist
from types import SimpleNamespace

import cv2

from .football_math import event
from .review_context import segments, quick_touches


# Records: time, threat, keeper, situation, winning score
def boost(scores, t, column, value):
    row = scores[t]
    row[column] = max(row[column], value)
    row[4] = max(row[1:4])


def score(samples, pitch, analysis):
    scores = {f.time: [f.time, 0, 0, 0, 0] for f in samples}
    lookup = {f.time: f for f in samples}
    motion = analysis["motion"]
    bad = set(motion["ambiguous_times"])
    chain = []
    contacts = list(analysis.get("reaction_review", {}).get("events", []))
    crowd = {}
    last = None
    for f in samples:
        crowd[f.time] = sum(pitch.inside(pitch.area, o) for o in f.others)
        if crowd[f.time] >= 5:
            boost(scores, f.time, 3, 20)
        if last and crowd[f.time] >= 5 and crowd[f.time] >= crowd[last.time] + 2:
            boost(scores, f.time, 3, 40)
        if last and f.keeper and last.keeper and f.track_id == last.track_id and 0 < f.time - last.time < 0.55:
            run = dist(last.keeper, f.keeper) / max(1, f.height)
            if run > 0.4 or (last.height > 0 and f.height < 0.68 * last.height):
                boost(scores, f.time, 2, 40)
            if run > 0.5 and last.height > 0 and f.height < 0.68 * last.height:
                boost(scores, f.time, 2, 75)
        if not last or f.time - last.time >= 0.32:
            last = f
    w = pitch.width
    for r in motion["path"]:
        t = r["time"]
        if t not in lookup or t in bad or r["phase"] in ("ambiguous", "unverified"):
            chain = []
            continue
        f = lookup[t]
        p = r["center"]
        q = tuple(x - s for x, s in zip(p, r["camera_shift"]))
        if chain and (t - chain[-1][0] > 0.24 or chain[-1][2] != r["segment"]):
            chain = []
        chain = [v for v in chain if t - v[0] <= 0.65]
        chain.append((t, q, r["segment"]))
        depth = pitch.depth(q)
        if depth < -0.04:
            chain = []
            continue
        gap = cv2.pointPolygonTest(pitch.area, q, True)
        risk = 5 if gap < -0.1 * w else 25 if gap < -0.035 * w else 45 if gap < 0 else 65
        if pitch.inside(pitch.small, q):
            risk = 85
        if 0 <= depth < 0.08 and pitch.posts[0] <= q[0] <= pitch.posts[1]:
            risk = 95
        # A single detection or a stationary spot cannot open a clip.
        moving = False
        if len(chain) >= 3:
            a, origin, _ = chain[0]
            travel = dist(q, origin) / w
            moving = travel > 0.008 and travel / max(0.001, t - a) > 0.035
            approach = pitch.depth(origin) - depth
            lateral = abs(q[0] - pitch.spot[0]) - abs(origin[0] - pitch.spot[0])
            if moving:
                if approach > 0.1 and travel / max(0.001, t - a) > 0.10:
                    risk += 25
                elif approach < -0.08:
                    risk -= 15
                if lateral > 0.035 * w:
                    risk -= 10
                if crowd[t] >= 5:
                    risk += 15
                if (
                    crowd[t] >= 5
                    and lateral < -0.09 * w
                    and abs(origin[0] - pitch.spot[0]) > 0.27 * w
                    and gap > -0.12 * w
                    and approach > 0.02
                ):
                    boost(scores, t, 3, 90)
                    contacts.append(event("D", "possible_corner", a, t, role_unverified=True))
        if f.keeper and f.height > 0:
            h = f.height
            d = dist(p, f.keeper) / h
            if moving and d < 1.3 and dist(origin, f.keeper) - dist(q, f.keeper) > 0.25 * h:
                risk += 20
                boost(scores, t, 2, 45)
            if d < 0.45:
                boost(scores, t, 2, 40)
            if moving and scores[t][2] >= 40 and d < 1.3:
                old = lookup[chain[0][0]]
                if old.keeper and old.track_id == f.track_id and dist(old.keeper, q) - dist(f.keeper, q) > 0.18 * h:
                    boost(scores, t, 2, 75)
        boost(scores, t, 1, int(min(100, risk) if moving else max(0, min(24, risk - 20))))
    # Reuse control with observed arrival even when no subtype was assigned.
    for action in motion.get("actions", []):
        if action["kind"] not in {"keeper_control", "receive_and_distribute", "direction_change_near_keeper"}:
            continue
        if not action.get("incoming"):
            continue
        feet = action.get("foot_observations", 0) > 0
        kind = "controlled_reception" if feet else "body_control_candidate"
        if action["kind"] == "direction_change_near_keeper":
            kind = "direct_touch_candidate" if feet else "save_candidate"
        contacts.append(event("C" if feet else "B", kind, action["start"], action["end"]))
    # Test the measured vertex at the keeper, within one observed track.
    path = motion["path"]
    for i, r in enumerate(path):
        t = r["time"]
        f = lookup.get(t)
        if not f or not f.keeper or not f.height or i < 2 or i + 2 >= len(path):
            continue
        rows = path[i - 2 : i + 3]
        if any(x["time"] in bad or x["phase"] in ("ambiguous", "unverified") for x in rows):
            continue
        if any(not 0 < y["time"] - x["time"] <= 0.16 for x, y in itertools.pairwise(rows)):
            continue
        h = f.height
        p = r["center"]
        if (
            dist(f.keeper, p) > 0.32 * h
            or pitch.depth(p) < -0.04
            or any(dist(o, p) < 0.32 * h for o in f.others)
        ):
            continue
        a, mid, _, after, b = [tuple(c - s for c, s in zip(x["center"], x["camera_shift"])) for x in rows]
        q = tuple(c - s for c, s in zip(p, r["camera_shift"]))
        incoming = dist(a, q)
        outgoing = dist(b, q)
        if min(incoming, outgoing) < 0.14 * h or max(incoming, outgoing) > 2 * h:
            continue
        if any(x.get("bridged") or x["time"] not in lookup or
               lookup[x["time"]].track_id != f.track_id for x in rows):
            continue
        if len({x["segment"] for x in rows}) != 1:
            continue
        if not (dist(mid, q) < incoming and dist(after, q) < outgoing):
            continue
        cos = sum((y - x) * (z - y) for x, y, z in zip(a, q, b)) / (incoming * outgoing)
        speed_ratio = outgoing * (t - rows[0]["time"]) / (incoming * (rows[-1]["time"] - t))
        if cos < 0.76 or speed_ratio > 1.8 or speed_ratio < 0.55:
            boost(scores, t, 2, 95)
            contacts.append(event("C", "direct_touch_candidate", rows[0]["time"], rows[-1]["time"]))
    for touch in quick_touches(segments(motion, lookup), pitch):
        if not any(e["start"] <= touch["evidence"]["contact"] <= e["end"]
                   and e["category"] == "C" for e in contacts):
            contacts.append(touch)
    # Apply interaction evidence before looking for uncovered windows as well.
    apply_events(scores, contacts + analysis.get("events", []))
    return scores, contacts


def merge_scores(target, source):
    for t, row in source.items():
        if t in target:
            for j in (1, 2, 3):
                boost(target, t, j, row[j])


def search_windows(scores, covered, lo, hi, *, reaction_times=()):
    """Expand activity seeds, subtract measured windows and split long runs."""
    # Preserve exact time lists for existing tile-cache entries. Only schedule
    # a new window for a reaction outside the ordinary search and native scans.
    normal = list(_windows((t for t, row in scores.items() if row[4] >= 35), covered, lo, hi))
    yield from normal
    if reaction_times:
        yield from _windows(sorted(reaction_times), [*covered, *normal], lo, hi)


def _windows(times, covered, lo, hi):
    spans = []
    for t in times:
        if any(a <= t < b for a, b in covered):
            continue
        if spans and t - 3 <= spans[-1][1]:
            spans[-1][1] = min(hi, t + 4)
        else:
            spans.append([max(lo, t - 3), min(hi, t + 4)])
    for a, b in sorted(covered):
        spans = [part for x, y in spans for part in ((x, min(y, a)), (max(x, b), y)) if part[1] > part[0]]
    for a, b in spans:
        while a < b:
            yield a, min(b, a + 24)
            a += 24


def additional(
    output, manifest, store, detector, samples, observed, pitch, rules, windows, refresh, progress, *, reactions=None
):
    from .football_math import detect
    from .math_native import measurements
    from .vlm_ball_search import iou

    result = []
    for n, (a, b) in enumerate(windows):
        frames = [f for f in samples if a <= f.time < b]
        if not frames:
            continue
        times = [f.time for f in frames]
        item = {"start": a, "end": b}
        result.append(item)
        if progress:
            progress(1.0, f"Zusatzsuche {n + 1}/{len(windows)}")
        try:
            extra, diag, shifts = measurements(
                output,
                manifest,
                SimpleNamespace(trigger_time=times[0]),
                store,
                detector,
                times,
                refresh,
                None,
            )
            item["search"] = diag
            base = [x for x in observed if a <= x.timestamp < b]
            fused = base + [
                x
                for x in extra
                if not any(x.timestamp == y.timestamp and iou(x.box, y.box) >= 0.5 for y in base)
            ]
            item["analysis"] = detect(
                fused, base, shifts, {"actions": []}, replace(rules, confidence=0.06), frames, pitch,
                reactions=reactions,
            )
            if diag["decoded"] != len(times):
                item["error"] = "incomplete decode"
        except Exception as exc:  # noqa: BLE001 - record failures per search window
            item["error"] = str(exc)
    return result


def apply_events(scores, events):
    times = list(scores)
    for e in events:
        k = e["kind"]
        column, value = 3, 0
        if k in (
            "catch_candidate",
            "catch_after_delivery_candidate",
            "save_candidate",
            "body_control_candidate",
        ):
            column, value = 2, 100
        elif k in (
            "controlled_reception",
            "receive_and_distribute",
            "unpressured_reception_candidate",
            "interception_candidate",
            "direct_touch_candidate",
            "distribution_candidate",
            "receive_control_release",
            "observed_release",
            "pass_candidate",
            "throw_candidate",
            "punt_candidate",
            "goal_kick_candidate",
        ):
            column, value = 2, 95
        elif k == "dribble_candidate":
            column, value = 2, 90
        elif k in ("possible_goal_line_crossing", "possible_woodwork", "rising_shot_candidate"):
            column, value = 1, 100
        elif k in ("possible_corner", "opponent_corner_candidate", "penalty_candidate", "reactive_delivery_candidate"):
            value = 90
        if value:
            for t in times[bisect_left(times, e["start"]) : bisect_left(times, e["end"] + 0.00001)]:
                boost(scores, t, column, value)


def edit(scores, events, previous, lo, hi):
    times = list(scores)
    apply_events(scores, events)
    cores = []
    start = last = None
    peak = 0
    for t, _, _, _, s in scores.values():
        if last is not None and t - last >= 3:
            if peak >= 55:
                cores.append((start, last))
            start = last = None
            peak = 0
        if start is None and s >= 35:
            start = t
        if start is not None and s >= 25:
            last = t
            peak = max(peak, s)
    if peak >= 55:
        cores.append((start, last))
    # Preserve complete verified chains. Labels are added only after selection.
    spans = cores + [(p["start"], p["end"]) for p in previous]
    groups = []
    for a, b in sorted(spans):
        if groups and a - groups[-1]["end"] < 3:
            groups[-1]["end"] = max(b, groups[-1]["end"])
        else:
            groups.append({"start": a, "end": b})
    for g in groups:
        a, b = g["start"], g["end"]
        related = [p for p in previous if p["start"] <= b and p["end"] >= a]
        labels = [e for e in events if e["start"] <= b and e["end"] >= a]
        g.update(
            categories=sorted(
                {e["category"] for e in labels} | {k for p in related for k in p["categories"]}
            ),
            kinds=sorted({e["kind"] for e in labels} | {k for p in related for k in p["kinds"]}),
            heuristic=sorted({i for p in related for i in p["heuristic"]}),
            clip_start=max(lo, min([a - 5] + [p["clip_start"] for p in related])),
            clip_end=min(hi, max([b + 4] + [p["clip_end"] for p in related])),
            score_only=not related,
            peak=max(
                (scores[t][4] for t in times[bisect_left(times, a) : bisect_left(times, b + 0.00001)]),
                default=0,
            ),
        )
    for x, y in itertools.pairwise(groups):
        if x["clip_end"] > y["clip_start"]:
            cut = (x["end"] + y["start"]) / 2
            x["clip_end"] = min(cut, x["clip_end"])
            y["clip_start"] = max(cut, y["clip_start"])
    return groups
