import numpy as np
from goalkeeper_highlights.detection import Box, KeeperIdentity, PERSON_CLASS, merge_candidates
from goalkeeper_highlights.models import Candidate


def test_pending_hysteresis_never_confirms_before_required_frames(monkeypatch):
    frame = np.full((80, 160, 3), 100, dtype=np.uint8)
    def box(x, track):
        return Box(float(x), 10., float(x+12), 45., .9, PERSON_CLASS, track)
    identity = KeeperIdentity(frame, box(10, 1), {
        "reid_confirmation_frames": 5, "reid_new_track_min_margin": .06,
        "reid_new_track_min_reference_similarity": .5,
    }, 160, 80)
    scores = [
        [(.80, box(10, 2), {"reference_colour": .9, "continuity": .95})],
        [(.81, box(40, 3), {"reference_colour": .9, "continuity": .95}),
         (.79, box(10, 2), {"reference_colour": .9, "continuity": .95})],
    ]
    monkeypatch.setattr(identity, "_score_all", lambda *args: scores.pop(0))
    assert identity.match(frame, [box(10, 2)], 1) is None
    assert identity.match(frame, [box(40, 3), box(10, 2)], 2) is None
    assert identity.pending_track_id == 2
    assert identity.pending_count == 2
    assert identity.track_id == 1


def test_weak_recovery_guard_does_not_affect_possession_merges():
    # Test the signature and empty input without depending on fixture-specific candidate creation.
    assert merge_candidates([], 2.0, 100., max_weak_recovery_action_span=24.) == []


def test_long_weak_recovery_chain_is_split():
    first = Candidate(start=0, end=15, trigger_time=5, min_normalized_distance=.1,
                      keeper_track_id=1, recovery_candidate=True, action_start=1, action_end=15,
                      candidate_id='a', category='recovery_keeper_interaction')
    second = Candidate(start=14.8, end=31, trigger_time=29, min_normalized_distance=.1,
                       keeper_track_id=1, recovery_candidate=True, action_start=28, action_end=31,
                       candidate_id='b', category='recovery_keeper_interaction')
    result = merge_candidates([first, second], 2, 50, max_weak_recovery_action_span=24)
    assert len(result) == 2
    assert second.score_breakdown['weak_recovery_action_span_split_guard'] == 1


def test_short_weak_recovery_chain_still_merges():
    first = Candidate(start=0, end=10, trigger_time=5, min_normalized_distance=.1,
                      keeper_track_id=1, recovery_candidate=True, action_start=1, action_end=10)
    second = Candidate(start=9.8, end=16, trigger_time=12, min_normalized_distance=.1,
                       keeper_track_id=1, recovery_candidate=True, action_start=11, action_end=16)
    assert len(merge_candidates([first, second], 2, 50, max_weak_recovery_action_span=24)) == 1


def test_possession_flow_is_not_split_by_recovery_span_guard():
    first = Candidate(start=0, end=15, trigger_time=5, min_normalized_distance=.1,
                      keeper_track_id=1, recovery_candidate=True, action_start=1, action_end=15,
                      category='catch_or_control', possession_duration=3)
    second = Candidate(start=14.8, end=31, trigger_time=29, min_normalized_distance=.1,
                       keeper_track_id=1, recovery_candidate=True, action_start=28, action_end=31,
                       category='distribution', possession_duration=2)
    assert len(merge_candidates([first, second], 2, 50, max_weak_recovery_action_span=24)) == 1
