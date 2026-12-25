from test_v16_0_45_football import P, motion

from goalkeeper_highlights.action_review import plan_actions
from goalkeeper_highlights.football_math import Frame, event


def review(events, points=(), others=(), baseline=()):
    m = motion(points)
    frames = [Frame(r["time"], (500, 750), 100, list(others)) for r in m["path"]]
    return plan_actions(events, baseline, [], {"motion": m}, frames, P, 0, 50)


def test_unsupported_heuristic_separate():
    old = {"start": 3, "end": 10, "heuristic": [1], "clip_start": 0, "clip_end": 15}
    clips, uncertain, _ = review([], baseline=[old])
    assert not clips and uncertain[0]["reason"] == "no_verified_action"
    assert "reason" not in old


def test_separate_cores_and_no_overlap():
    events = [event("A", "save_candidate", t, t + 1) for t in (2, 9, 35)]
    old = {"start": 1, "end": 40, "heuristic": [1], "clip_start": 0, "clip_end": 45}
    clips, uncertain, _ = review(events, baseline=[old])
    assert not uncertain and len(clips) == 3
    assert clips[0]["clip_start"] == 0
    assert clips[0]["clip_end"] == clips[1]["clip_start"]
    assert clips[-1]["clip_end"] < old["clip_end"]


def test_no_live_ball_or_unexecuted_restart():
    events = [
        event("B", "sweeping_run", 0, 1),
        event("D", "dangerous_free_kick_candidate", 0, 1),
        event("C", "distribution_candidate", 0, 1),
    ]
    clips, _, held = review(events, [(500, 900)] * 50)
    assert not clips and len(held) == 3


def test_corner_from_wide_flight_without_clicks():
    from dataclasses import replace

    path = motion([(900 - i * 12, 200 + i * 12) for i in range(34)])
    samples = [
        Frame(r["time"], (500, 750), 100, [(x, 650) for x in range(300, 800, 80)]) for r in path["path"]
    ]
    groups, _, _ = plan_actions(
        [event("B", "cross_into_box", 0.4, 1)],
        [],
        [],
        {"motion": path},
        samples,
        replace(P, corners=[]),
        0,
        20,
    )
    assert groups[0]["kinds"] == ["possible_corner"]


def test_complete_release_merges_fragments():
    points = [(500, 750)] * 10 + [(500 + i * 10, 750) for i in range(20)] + [(500, 750)] * 20
    events = [event("C", "distribution_candidate", 0, 0.45), event("C", "receive_control_release", 1.3, 1.8)]
    clips, _, _ = review(events, points)
    assert len(clips) == 1 and len(clips[0]["kinds"]) == 2 and clips[0]["clip_end"] >= 6.8
