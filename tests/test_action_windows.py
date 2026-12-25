from types import SimpleNamespace
import pytest
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.action_windows import prepare_review_window, enforce_export_window


def manifest():
    return SimpleNamespace(files=[
        SimpleNamespace(global_start_seconds=0., global_end_seconds=100.),
        SimpleNamespace(global_start_seconds=100., global_end_seconds=200.),
    ])


def test_review_contains_core_without_changing_export():
    c = Candidate(20., 30., 32., .1, 1, action_start=25., action_end=40.)
    prepare_review_window(c, manifest(), 200.)
    assert (c.review_start, c.review_end) == (20., 40.)
    assert (c.start, c.end) == (20., 30.)
    enforce_export_window(c, manifest(), 200.)
    assert (c.start, c.end) == (20., 40.)
    assert c.score_breakdown["action_window_repaired"] == 1.
    assert (c.action_start, c.action_end) == (25., 40.)
    assert c.score_breakdown["trigger_window_repaired"] == 1.


@pytest.mark.parametrize("start,end,trigger", [(110., 120., 105.), (80., 90., 100.), (200., 200., 200.)])
def test_export_contains_trigger_and_has_positive_duration(start, end, trigger):
    c = Candidate(start, end, trigger, .1, 1)
    enforce_export_window(c, manifest(), 200.)
    assert 100. <= c.start <= trigger <= c.end <= 200.
    assert c.end > c.start


def test_review_stays_in_source():
    c = Candidate(90., 120., 105., .1, 1, action_start=95., action_end=125.)
    prepare_review_window(c, manifest(), 200.)
    assert (c.review_start, c.review_end) == (100., 125.)


def test_invalid_trigger_is_not_silently_moved():
    c = Candidate(0., 10., 201., .1, 1)
    with pytest.raises(ValueError):
        enforce_export_window(c, manifest(), 200.)

@pytest.mark.parametrize("accepted", [True, False])
def test_export_preserves_entire_action_for_accepted_and_rejected(accepted):
    c = Candidate(22., 31., 25., .1, 1, action_start=19., action_end=37., accepted=accepted)
    enforce_export_window(c, manifest(), 200.)
    assert (c.start, c.end) == (19., 37.)
    assert (c.action_start, c.action_end, c.trigger_time) == (19., 37., 25.)
    assert c.clip_boundary_reason == "action_window_repair"


def test_action_exceeds_source_boundary_is_reported_not_rewritten():
    c = Candidate(80., 99., 90., .1, 1, action_start=84., action_end=105.)
    enforce_export_window(c, manifest(), 200.)
    assert c.end == 100.
    assert c.action_end == 105.
    assert c.score_breakdown["action_window_source_limited"] == 1.
    assert c.score_breakdown["action_window_missing_after_seconds"] == 5.


def test_cross_source_permission_preserves_entire_core():
    c = Candidate(80., 99., 90., .1, 1, action_start=84., action_end=105.)
    enforce_export_window(c, manifest(), 200., allow_cross_source=True)
    assert c.end == 105.
    assert not c.score_breakdown.get("action_window_source_limited")


def test_export_preserves_action_starting_at_zero():
    c = Candidate(2., 5., 3., .1, 1, action_start=0., action_end=4.)
    enforce_export_window(c, manifest(), 200.)
    assert (c.start, c.end) == (0., 5.)


def test_legacy_unset_core_does_not_expand_clip():
    c = Candidate(20., 30., 25., .1, 1)
    enforce_export_window(c, manifest(), 200.)
    assert (c.start, c.end) == (20., 30.)
