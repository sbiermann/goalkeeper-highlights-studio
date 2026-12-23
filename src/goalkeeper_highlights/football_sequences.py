"""Review-only phase evidence. Never synthesize ball detections inside gaps."""

from itertools import groupby
from math import dist, hypot


def position(row):
    return tuple(a - b for a, b in zip(row["center"], row["camera_shift"]))


def bridge(motion, width):
    """Require motion on both sides and agreement with the displacement across the gap."""
    groups = []
    blocked = set(motion["ambiguous_times"])
    current = []
    for row in motion["path"]:
        if row["time"] in blocked or row["phase"] == "unverified":
            blocked.add(row["time"])
            current = []
            continue
        if (
            not current
            or row["segment"] != current[-1]["segment"]
            or row["time"] - current[-1]["time"] > 0.16
        ):
            current = []
            groups.append(current)
        current.append(row)
    links = []
    result = []
    segment = 0
    for i, group in enumerate(groups):
        left = groups[i - 1] if i else []
        linked = False
        if len(left) >= 3 and len(group) >= 3:
            a, b = left[-1], group[0]
            dt = b["time"] - a["time"]
            if 0 < dt <= 0.45 and not any(a["time"] < t < b["time"] for t in blocked):
                delta = tuple(y - x for x, y in zip(position(a), position(b)))

                def agrees(u, v, dt=dt, delta=delta):
                    duration = v["time"] - u["time"]
                    if duration <= 0:
                        return False
                    pred = tuple((y - x) * dt / duration for x, y in zip(position(u), position(v)))
                    return sum(x * y for x, y in zip(pred, delta)) > 0.65 * hypot(*delta) * hypot(
                        *pred
                    ) and dist(pred, delta) < 0.012 * width + 0.45 * hypot(*delta)

                linked = (
                    0.025 * width * dt < hypot(*delta) < 1.5 * width * dt
                    and agrees(left[-3], a)
                    and agrees(b, group[2])
                )
                if linked:
                    links.append([a["time"], b["time"]])
        if not linked:
            segment += 1
        result.extend(dict(r, segment=segment, bridged=bool(linked and j == 0)) for j, r in enumerate(group))
    return dict(motion, path=result), links


def phases(path, lookup, pitch, event):
    """Use keeper heights for local distances and stabilized pixels for actual travel."""
    events = []
    markers = []
    controls = []
    for _, rows in groupby(path, lambda r: r["segment"]):
        chain = []
        for r in rows:
            t = r["time"]
            f = lookup.get(t)
            p = r["center"]
            q = position(r)
            chain = [v for v in chain if t - v[0] <= 0.85]
            chain.append((t, q))
            if not f or not f.keeper or not f.height:
                continue
            h = f.height
            x, y = f.keeper
            dx, dy = r["camera_shift"]
            foot = (x - dx, y - dy)
            side = abs(p[0] - x) / h
            elevation = (y - p[1]) / h
            other = min((dist(p, o) / h for o in f.others), default=100.0)
            if len(chain) >= 4:
                t0, q0 = chain[0]
                travel = dist(q0, q) / h
                if (
                    travel > 0.55
                    and abs(q0[0] - pitch.spot[0]) > 0.28 * pitch.width
                    and abs(q0[0] - q[0]) > 0.48 * h
                    and abs(q[0] - pitch.spot[0]) < abs(q0[0] - pitch.spot[0])
                    and pitch.inside(pitch.area, q)
                ):
                    markers.append((t, "delivery", t0))
                if other < 0.26 and side > 0.48 and travel > 0.35:
                    markers.append((t, "field_player_near", t0))
                # A reversal at the player must not be averaged over the incoming flight.
                recent, origin = chain[-4]
                if (
                    side > 0.75
                    and dist(origin, q) > 0.36 * h
                    and other > 0.35
                    and dist(q, foot) > dist(origin, foot) + 0.30 * h
                ):
                    markers.append((t, "departure", recent))
                if dist(origin, q) > 0.35 * h and q[1] < origin[1] - 0.23 * h and side > 0.5:
                    markers.append((t, "outward", recent))
                if travel > 0.3 and dist(p, f.keeper) < dist(q0, foot) - 0.25 * h:
                    markers.append((t, "arrival", t0))
            if other < 0.35:
                continue
            mode = (
                "feet"
                if dist(p, f.keeper) / h < 0.39
                else "hands"
                if side < 0.29 and 0.3 < elevation < 0.88
                else None
            )
            if not mode:
                continue
            if not controls or controls[-1][0] != mode or t - controls[-1][2] > 0.18:
                controls.append([mode, t, t, 1])
            else:
                controls[-1][2] = t
                controls[-1][3] += 1

    stable = [c for c in controls if c[3] >= 4 and c[2] - c[1] >= 0.16]
    # Two observed control intervals may flank a short occlusion at the keeper.
    for i, (mode, start, end, _) in enumerate(stable):
        before = [m for m in markers if start - 1.6 <= m[0] <= start + 0.16 and m[1] == "arrival"]
        if not before:
            continue
        if mode == "feet":
            finish = end
            for kind, a, b, _ in stable[i + 1 :]:
                if kind != "feet" or a - finish > 1.5 or b - start > 5:
                    break
                if any(finish < t < a and k in ("departure", "field_player_near") for t, k, _ in markers):
                    break
                finish = b
            after = next(
                (
                    m
                    for m in markers
                    if finish < m[0] <= finish + 1.25 and m[1] == "departure" and m[2] >= finish - 0.25
                ),
                None,
            )
            if after:
                events.append(
                    event(
                        "C",
                        "receive_control_release",
                        before[-1][2],
                        after[0],
                        control=[start, finish],
                        release=after[0],
                        requires_visual_confirmation=True,
                    )
                )
        else:
            delivery = next(
                (m for m in reversed(markers) if start - 10 <= m[0] < start and m[1] == "delivery"), None
            )
            if pitch.inside(pitch.area, lookup[start].keeper) and start - before[-1][0] <= 0.7:
                events.append(
                    event(
                        "B",
                        "catch_after_delivery_candidate" if delivery else "catch_candidate",
                        start,
                        end,
                        delivery=delivery[0] if delivery else None,
                        approach=before[-1][2],
                        requires_visual_confirmation=True,
                    )
                )
    # Multiple consecutive measurements are needed for a lateral delivery.
    entries = [m for m in markers if m[1] == "delivery"]
    for first, last in zip(entries, entries[2:]):
        if last[0] - first[0] <= 0.24 and last[0] - first[2] >= 0.16:
            events.append(event("B", "lateral_delivery_candidate", first[2], last[0], role_unverified=True))
    for t, k, a in markers:
        if k != "field_player_near":
            continue
        delivery = next((m for m in reversed(markers) if t - 2 <= m[0] < t and m[1] == "delivery"), None)
        away = next(
            (m for m in markers if t < m[0] <= t + 0.8 and m[1] == "outward" and m[2] >= t - 0.16), None
        )
        if delivery and away:
            events.append(
                event("B", "clearance_candidate", t, away[0], delivery=delivery[0], role_unverified=True)
            )
    return events, {
        "arrivals": sum(k == "arrival" for _, k, _ in markers),
        "departures": sum(k == "departure" for _, k, _ in markers),
        "deliveries": sum(k == "delivery" for _, k, _ in markers),
        "field_player_near": sum(k == "field_player_near" for _, k, _ in markers),
        "foot_controls": sum(c[0] == "feet" for c in stable),
        "hand_controls": sum(c[0] == "hands" for c in stable),
    }


def decisions(events, stats, corners):
    reasons = {
        "A": ["no_supported_shot_or_goal_path"],
        "B": [],
        "C": [],
        "D": ["no_confirmed_restart_pattern"],
    }
    if not stats.get("fast_windows"):
        reasons["A"] = ["no_fast_continuous_path"]
    if not stats.get("rest_then_motion_with_players"):
        reasons["D"] = ["no_rest_then_motion_with_players"]
    elif not stats.get("restart_formations"):
        reasons["D"] = ["no_matching_restart_formation"]
    else:
        reasons["D"] = ["restart_direction_or_distance"]
    if not corners:
        reasons["D"].append("corner_areas_missing")
    for cat, keys in (
        ("B", ("deliveries", "hand_controls")),
        ("C", ("arrivals", "foot_controls", "departures")),
    ):
        reasons[cat] = ["missing_" + key for key in keys if not stats[key]] or ["phase_order_or_timing"]
    result = {}
    for cat, missing in reasons.items():
        kinds = sorted({e["kind"] for e in events if e["category"] == cat})
        result[cat] = {"proposed": bool(kinds), "kinds": kinds, "reasons": [] if kinds else missing}
    return result
