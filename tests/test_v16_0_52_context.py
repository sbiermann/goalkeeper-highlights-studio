from types import SimpleNamespace

import pytest
from test_v16_0_45_football import P, motion
from test_v16_0_51_score import run
from test_v16_keeper_identity import identity, person

from goalkeeper_highlights import football_math as fm
from goalkeeper_highlights import highlight_score as hs
from goalkeeper_highlights.models import Box
from goalkeeper_highlights.qwen_ball_evidence import cached_observations, people_at
from goalkeeper_highlights.review_context import select
from goalkeeper_highlights.review_identity import Decision, Sample, prepare, reconcile
from goalkeeper_highlights.store import AnalysisStore


def sample(i, kid, missing=False, rival_x=20, rival_h=30):
    people = {2: Box(rival_x, 200 - rival_h, rival_x + 30, 200, 0.9, 0, 2)}
    if not missing:
        people[1] = Box(450, 50, 550, 200, 0.9, 0, 1)
    return Sample(i / 25, Decision(kid, kid, 0.8, "existing"), people)


@pytest.mark.parametrize(("x", "height", "reason"), [(485, 30, "scale_jump"), (20, 150, "position_jump")])
def test_long_repair_needs_continuity_and_future_confirmation(x, height, reason):
    rows = [sample(i, 2 if 5 <= i < 90 else 1, rival_x=x, rival_h=height) for i in range(100)]
    repaired = reconcile(rows)
    assert all(v.track == 1 for v in repaired.values())
    assert repaired[1.0].reason == "bracketed_" + reason
    assert repaired[1.0].original == 2
    assert reconcile(rows[:90])[1.0].track == 2
    rows[25] = sample(25, 2, missing=True)
    assert reconcile(rows)[1.0].track == 2


def test_short_unknown_or_jump_and_plausible_handover():
    rows = [sample(i, 1) for i in range(4)]
    assert reconcile(rows + [sample(4, 2)])[0.16].track == 1
    assert reconcile(rows + [sample(4, 2, missing=True)])[0.16].track is None
    assert reconcile(rows + [sample(4, 2, rival_x=480, rival_h=149)])[0.16].track == 2
    assert reconcile(rows + [sample(4, None)])[0.16].track is None


def test_live_jump_does_not_replace_continuous_keeper():
    tracker, image = identity({"reid_confirmation_frames": 1})
    assert tracker.match(image, [person(140, 2)], 0.04) is None
    assert tracker.last_match_reason == "position_jump"
    assert tracker.match(image, [person(10, 1), person(140, 2)], 0.08).box.track_id == 1


def test_read_only_two_sources_match_people_and_balls(tmp_path):
    db = tmp_path / "analysis.sqlite3"
    store = AnalysisStore(db)
    store.append_frames([(i, i / 25, 3, 2, 1, 1 if i < 4 else 2) for i in range(13)])
    store.append_detections(
        [
            (i, i / 25, tid, cls, 0.9, *box)
            for i in range(13)
            for tid, cls, box in [
                (1, 0, (450, 50, 550, 200)),
                (2, 0, (10, 170, 40, 200)),
                (3, 32, (490, 180, 505, 195)),
            ]
        ]
    )
    store.close()
    original = db.read_bytes()
    store = AnalysisStore(db, read_only=True)

    def file(name, a, b):
        return SimpleNamespace(path=name, global_start_seconds=a / 25, global_end_seconds=b / 25)

    try:
        assert people_at(store, 0.2)[0][0] == 10
        reports = prepare(store, [file("first", 0, 6), file("second", 6, 13)])
        assert reports["first"]["changed_frames"] == 2
        assert reports["second"]["changed_frames"] == 0
        assert people_at(store, 0.2)[0][0] == 450
        assert people_at(store, 0.24)[0][0] == 10
        assert cached_observations(store, 0.2, 0.24, 0.1)[0].keeper[0] == 450
        frame = fm.frames(store, 0.2, 0.24)[0]
        assert frame.keeper == (500, 200) and frame.others == [(25, 200)]
        assert (
            store.connection.execute("select keeper_track_id from frames where frame_index=5").fetchone()[0]
            == 2
        )
    finally:
        store.close()
    assert db.read_bytes() == original


@pytest.mark.parametrize(
    ("points", "kind"),
    [
        ([(470, 320), (500, 320), (500, 290)], "direct_touch_candidate"),
        ([(440, 320), (470, 320), (500, 320), (501, 320)], "controlled_reception"),
    ],
)
def test_technique_survives_without_followup_or_live_play(points, kind):
    scores, events = run(points)
    assert any(e["kind"] == kind for e in events)
    assert max(r[2] for r in scores.values()) == 95
    assert not run(points, others=[(500, 320)])[1]
    assert not run(points, bad=[0.04])[1]


def test_no_contact_across_gap_or_during_static_ball_test():
    m = motion([(470, 320), (500, 320), (500, 290)])
    m["path"][-1]["segment"] = 1
    frames = [fm.Frame(r["time"], (500, 320), 100, []) for r in m["path"]]
    assert not hs.score(frames, P, {"motion": m})[1]
    assert not run([(500, 320)] * 20)[1]


def decide(points, others, kinds=(), keeper=(500, 810), keeper_score=0):
    m = motion(points)
    frames = [fm.Frame(r["time"], keeper, 100, list(others)) for r in m["path"]]
    scores = {f.time: [f.time, 65, keeper_score, 0, max(65, keeper_score)] for f in frames}
    proposal = {"start": 0, "end": frames[-1].time, "score_only": True, "kinds": list(kinds)}
    return select([proposal], frames, P, scores, [{"motion": m}])


def test_field_exit_without_keeper_is_retained_only_for_review():
    points = [(650 + i * 11, 570) for i in range(10)]
    selected, held = decide(points, [(650, 570)])
    assert not selected and held[0]["reason"] == "isolated_field_clearance"
    for kind in (
        "possible_goal_line_crossing",
        "catch_candidate",
        "shot_wide_candidate",
        "possible_corner",
    ):
        assert decide(points, [(650, 570)], [kind])[0]
    assert decide(points, [(650, 570)], keeper_score=75)[0]
    assert decide(points, [(650, 570)], keeper=None)[0]


def test_setup_separate_from_delivery_and_no_flag_required():
    players = [(300, 510), (350, 530), (450, 530), (500, 540), (600, 540)]
    points = [(300, 510)] * 18
    selected, held = decide(points, players)
    assert not selected and held[0]["reason"] == "setup_without_execution"
    selected, _ = decide(points + [(300 + i * 12, 510 + i * 5) for i in range(12)], players)
    assert selected[0]["selection_reason"] == "observed_delivery"


def test_release_is_scored_only_over_observed_interval():
    from goalkeeper_highlights.action_review import plan_actions

    m = motion([(500, 750)] * 10 + [(500 + i * 10, 750) for i in range(20)])
    frames = [fm.Frame(r["time"], (500, 750), 100, []) for r in m["path"]]
    scored = []
    scenes = [{"heuristic": {"accepted": True}, "trigger": 0.4}]
    groups, _, _ = plan_actions([], [], scenes, {"motion": m}, frames, P, 0, 5, verified_releases=scored)
    assert groups and scored[0]["kind"] == "observed_release"
    scores = {f.time: [f.time, 0, 0, 0, 0] for f in frames}
    hs.apply_events(scores, scored)
    assert scores[0.4][2] == 95 and scores[1.16][2] == 0


def test_keeper_track_switch_in_crowd_does_not_count_as_reaction():
    m = motion([(300, 510)] * 18)
    players = [(300, 510), (350, 530), (450, 530), (500, 540), (600, 540)]
    samples = [
        fm.Frame(r["time"], (500, 810) if i < 9 else (800, 810), 100, players, track_id=i // 9)
        for i, r in enumerate(m["path"])
    ]
    scores, _ = hs.score(samples, P, {"motion": m})
    assert max(row[2] for row in scores.values()) == 0
    selected, held = select(
        [{"start": 0, "end": 0.68, "score_only": True, "kinds": []}], samples, P, scores, [{"motion": m}]
    )
    assert not selected and held[0]["reason"] == "setup_without_execution"


def test_dive_preserves_body_scale():
    from goalkeeper_highlights.review_identity import discontinuity

    standing = Box(450, 50, 550, 200, 0.9, 0, 1)
    diving = Box(490, 155, 640, 200, 0.9, 0, 1)
    assert discontinuity(standing, diving, 0.04) is None
