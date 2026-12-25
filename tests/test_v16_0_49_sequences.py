import pytest
from test_v16_0_45_football import P, ball, motion

from goalkeeper_highlights import football_math as fm
from goalkeeper_highlights.football_sequences import bridge, decisions, phases


@pytest.mark.parametrize("reverse,blocked,expected", [(False, False, 1), (True, False, 0), (False, True, 0)])
def test_bridge(reverse, blocked, expected):
    m = motion([(100, 600), (110, 600), (120, 600), (180, 600), (190, 600), (200, 600)])
    for i, r in enumerate(m["path"][3:]):
        r.update(segment=1, time=0.32 + 0.04 * i)
        if reverse:
            r["center"] = (180 - i * 10, 600)
    if blocked:
        m["ambiguous_times"] = [0.2]
    joined, links = bridge(m, P.width)
    assert len(links) == expected
    assert len(joined["path"]) == 6 and not any("bridged" in r for r in m["path"])


def evaluate(points, others=()):
    path = motion(points)["path"]
    lookup = {r["time"]: fm.Frame(r["time"], (500, 700), 100, others) for r in path}
    return phases(path, lookup, P, fm.event)


def test_control_requires_release_and_no_competing_player():
    points = [(x, 695) for x in [600, 580, 560, 540, 520, 515, 510, 505, 500, 500, 500]]
    assert not evaluate(points)[0]
    points += [(500 - i * 18, 695) for i in range(1, 13)]
    assert "receive_control_release" in {e["kind"] for e in evaluate(points)[0]}
    assert not any(e["category"] == "C" for e in evaluate(points, [(500, 695)])[0])


def test_later_catch_does_not_require_a_clearance():
    points = [(x, 650) for x in [610, 595, 575, 555, 535, 520, 515, 510, 505, 500, 500, 500]]
    events, _ = evaluate(points)
    assert any("catch" in e["kind"] for e in events)
    assert not any("clearance" in e["kind"] for e in events)


def test_stationary_logo_and_free_ball():
    values = [ball(i, 300, 600, ((290, 565, 310, 665),)) for i in range(24)]
    values.append(ball(24, 320, 605))
    kept, audit = fm.filter_balls(values, P, {})
    assert audit["counts"]["person_locked"] == 24
    assert kept == values[-1:]


def test_explain_missing_phases():
    events, stats = evaluate([])
    result = decisions(events, stats, [])
    assert set(result) == set("ABCD")
    assert all(v["reasons"] for v in result.values())
    assert "missing_foot_controls" in result["C"]["reasons"]
    assert "corner_areas_missing" in result["D"]["reasons"]


def test_clearance_requires_field_player_and_outward_motion():
    inbound = [(x, 650) for x in range(830, 589, -20)]
    outbound = [(590 + i * 10, 650 - i * 12) for i in range(1, 6)]
    for points, others, expected in [
        (inbound, [(590, 650)], False),
        (inbound + outbound, [], False),
        (inbound + outbound, [(590, 650)], True),
    ]:
        events, _ = evaluate(points, others)
        assert any(e["kind"] == "clearance_candidate" for e in events) == expected
