from goalkeeper_highlights.store import AnalysisStore
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.classification import refine_compact_windows


def test_cached_frames_preserve_empty_frames_and_track_ids(tmp_path):
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    try:
        store.append_frames([(0, 0., 1, 1, 0, 7), (2, .08, 0, 0, 0, None)])
        store.append_detections([(0, 0., 7, 0, .9, 10, 20, 30, 50)])
        frames = list(store.cached_detection_frames())
        assert len(frames) == 2
        assert frames[0][2][0].track_id == 7
        assert frames[1] == (2, .08, [])
    finally:
        store.connection.close()


def test_adaptive_window_preserves_observed_action():
    candidate = Candidate(0., 40., 15., .1, 1, category="diving_save",
                          action_start=12., action_end=17., approach_speed=1.5)
    refine_compact_windows([candidate], {"compact_action_windows": {"enabled": True}})
    assert 0 < candidate.start <= 12
    assert 17 <= candidate.end < 40
    assert candidate.score_breakdown["compact_window_applied"] == 1.


def test_adaptive_window_preserves_controlled_release():
    candidate = Candidate(0., 40., 15., .1, 1, category="catch_or_control",
                          action_start=12., action_end=17.,
                          score_breakdown={"controlled_release_detected": 1.})
    refine_compact_windows([candidate], {"compact_action_windows": {"enabled": True}})
    assert (candidate.start, candidate.end) == (0., 40.)
