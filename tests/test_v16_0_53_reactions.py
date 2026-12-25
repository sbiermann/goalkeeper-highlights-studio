import json
import os

import pytest
from test_v16_0_45_football import P, ball, motion

from goalkeeper_highlights import football_math as fm
from goalkeeper_highlights import highlight_score as scoring
from goalkeeper_highlights import review_reactions as reactions
from goalkeeper_highlights.math_review import MotionRules
from goalkeeper_highlights.review_changes import compare_previous
from goalkeeper_highlights.review_context import select


def frames(count=5, step=4, switch=False, missing=False):
    crowd = [(200 + j * 80, 600) for j in range(count)]
    return [
        fm.Frame(
            i / 25,
            None if missing and i == 12 else (400 + i * step, 790),
            100,
            crowd,
            track_id=1 + int(switch and i > 12),
        )
        for i in range(26)
    ]


def assess(samples, m, observations=(), shifts=None):
    idx = {f.time: f for f in samples}
    seeds = reactions.reaction_seeds(samples, P)
    return reactions.review(m, idx, P, seeds, list(observations), shifts or {})


def flight():
    return motion([(200 + i * 11, 300 - i * 6) for i in range(8)])


def test_high_incoming_flight_before_selection_no_contact_or_original_candidate():
    samples = frames()
    m = flight()
    assert not P.inside(P.area, m["path"][0]["center"])
    review = assess(samples, m)
    assert len(review["events"]) == 1
    assert review["events"][0]["evidence"]["players_in_area"] == 5
    assert review["events"][0]["evidence"]["path_source"] == "selected"
    analysis = {"motion": m, "reaction_review": review}
    scores, events = scoring.score(samples, P, analysis)
    assert scores[0][3:] == [90, 90] and scores[0][2] == 0
    proposed = scoring.edit(scores, events, [], 0, 1.04)
    chosen, held = select(proposed, samples, P, scores, [analysis])
    assert not held and chosen[0]["categories"] == ["D"]
    assert chosen[0]["selection_reason"] == "keeper_reaction_with_flight"
    assert chosen[0]["clip_start"] == 0 and chosen[0]["clip_end"] == 1.04


@pytest.mark.parametrize("samples", [frames(4), frames(step=2), frames(switch=True), frames(missing=True)])
def test_insufficient_or_discontinuous_keeper_evidence(samples):
    assert not assess(samples, flight())["events"]


def test_preparation_no_flight_no_trigger():
    assert not assess(frames(), motion([(300, 510)] * 20))["events"]
    assert not assess(frames(), motion([(300, 510)] * 3 + [(400, 510)] * 5))["events"]
    assert not assess(frames(), motion([(300 + i, 510) for i in range(20)]))["events"]
    assert not assess(frames(), motion([]))["events"]


def test_alternative_flight_from_filtered_observations_without_changing_primary():
    samples = frames()
    observations = [ball(i, 210 + 12 * i, 300) for i in range(6)]
    for o in observations:
        o.track = 42
    m = motion([(230, 520)] * 6)
    extra = assess(samples, m, observations)
    assert extra["events"][0]["evidence"]["path_source"] == "alternative"
    assert all(o.track == 42 and o.flags == [] for o in observations)
    assert not assess(samples, m, observations, {i / 25: (12 * i, 0) for i in range(6)})["events"]
    m["ambiguous_times"] = [0.08]
    assert not assess(samples, m, observations)["events"]


def test_secondary_path_is_checked_during_detection():
    fs = frames()
    obs = [ball(i, 210 + 12 * i, 300) for i in range(6)]
    report = fm.detect(
        obs, obs, {}, {"actions": []}, MotionRules(), fs, P, reactions=reactions.reaction_seeds(fs, P)
    )
    assert report["reaction_review"]["alternative_tracks"] > 0
    assert report["reaction_review"]["events"]
    json.dumps(report, allow_nan=False)


def test_window_inherits_whole_source_context_without_leaking_to_another_source():
    fs = frames()
    short = {f.time: f for f in fs[:8]}
    full = reactions.reaction_seeds(fs, P)
    assert reactions.review(flight(), short, P, full, [], {})["events"]
    assert not assess(fs[:8], flight())["events"]
    assert not assess(frames(count=0), flight())["events"]


def test_extra_search_keeps_tile_cache_windows_and_bounds():
    scores = {i: [i, 0, 0, 0, 0] for i in range(100, 130)}
    scores[111][-1] = 40
    windows = list(
        scoring.search_windows(scores, [(100, 103)], 100, 130, reaction_times=[101, 110, 117, 129])
    )
    assert windows == [(108, 115), (115, 121), (126, 130)]


def proposal(start, end):
    return {"start": start, "end": end, "clip_start": start - 5, "clip_end": end + 5}


def report(first=(), second=(), held=()):
    return {
        "status": "completed",
        "mode": "cached_plus_native_ball",
        "scenes": [{"candidate": 1}],
        "football": {
            "score_review": True,
            "sources": [
                {"source": "a", "start": 0, "end": 70, "proposals": first, "uncertain": held},
                {"source": "b", "start": 70, "end": 100, "proposals": second, "uncertain": []},
            ],
        },
    }


def save(folder, name, r, when):
    path = folder / ("run_" + name) / "report.json"
    path.parent.mkdir()
    path.write_text(json.dumps(r), encoding="utf-8")
    os.utime(path, (when, when))
    return str(path)


def test_previous_run_comparison_by_source_and_action_not_padding(tmp_path):
    old = report([proposal(10, 11), proposal(20, 21), proposal(25, 26)], [proposal(80, 81)])
    current = report([proposal(25.1, 26), proposal(35, 36)], [], [proposal(10, 11)])
    assert compare_previous(tmp_path, current)["status"] == "no_comparable_run"
    path = save(tmp_path, "ok", old, 1)
    save(tmp_path, "partial", dict(old, status="completed_with_errors"), 2)
    save(tmp_path, "wrong_mode", dict(old, mode="cached_only"), 3)
    save(tmp_path, "wrong_indices", dict(old, scenes=[]), 4)
    other = report()
    other["football"]["sources"][0]["source"] = "different"
    save(tmp_path, "different", other, 5)
    save(tmp_path, "broken", {}, 6)
    change = compare_previous(tmp_path, current)
    assert change["report"] == path
    assert change["retained"] == [{"previous": "01_003", "current": ["01_001"]}]
    assert [g["id"] for g in change["added"]] == ["01_002"]
    assert [g["status"] for g in change["lost"]] == ["demoted", "missing", "missing"]
    assert change["lost"][0]["uncertain_ids"] == ["01_003"]
    assert change["lost"][-1]["local_start"] == 10
