import numpy as np
from goalkeeper_highlights.detection import Box, KeeperIdentity, PERSON_CLASS


def person(x, track):
    return Box(float(x), 10., float(x + 12), 45., 0.9, PERSON_CLASS, track)


def identity(cfg=None):
    frame = np.full((80, 160, 3), 100, dtype=np.uint8)
    return KeeperIdentity(frame, person(10, 1), cfg or {}, 160, 80), frame


def test_new_track_is_not_keeper_until_confirmed():
    keeper, frame = identity({'reid_confirmation_frames': 3, 'reid_new_track_min_margin': 0., 'reid_new_track_min_reference_similarity': 0.})
    assert keeper.match(frame, [person(10, 2)], 1) is None
    assert keeper.track_id == 1
    assert keeper.match(frame, [person(10, 2)], 2) is None
    assert keeper.track_id == 1
    match = keeper.match(frame, [person(10, 2)], 3)
    assert match is not None and match.reidentified
    assert keeper.track_id == 2


def test_ambiguous_new_tracks_are_not_assigned_to_keeper():
    keeper, frame = identity({'reid_new_track_min_margin': 0.06})
    assert keeper.match(frame, [person(10, 2), person(10, 3)], 1) is None
    assert keeper.last_match_reason == 'ambiguous_candidates'


def test_exact_track_remains_usable():
    keeper, frame = identity()
    match = keeper.match(frame, [person(10, 1)], 1)
    assert match is not None and match.box.track_id == 1
    assert keeper.last_match_reason == 'existing_track'


def test_source_reset_does_not_immediately_accept_new_track():
    keeper, frame = identity({'reid_confirmation_frames': 2, 'reid_new_track_min_margin': 0.})
    keeper.reset_tracking_state_for_new_source()
    assert keeper.match(frame, [person(10, 9)], 10) is None
    assert keeper.match(frame, [person(10, 9)], 11).reidentified


def test_provisional_observation_keeps_confirmed_identity_unchanged():
    keeper, frame = identity({'reid_confirmation_frames': 5, 'reid_provisional_min_frames': 2,
                              'reid_new_track_min_margin': 0., 'reid_new_track_min_reference_similarity': 0.})
    assert keeper.match(frame, [person(10, 2)], 1) is None
    assert keeper.provisional_match is None
    assert keeper.match(frame, [person(10, 2)], 2) is None
    assert keeper.provisional_match is not None
    assert keeper.provisional_match.box.track_id == 2
    assert keeper.track_id == 1
    assert keeper.last_match_reason == 'pending_confirmation'


def test_provisional_observation_cleared_on_ambiguity_and_source_reset():
    keeper, frame = identity({'reid_confirmation_frames': 5, 'reid_provisional_min_frames': 2,
                              'reid_new_track_min_margin': 0.06})
    keeper.match(frame, [person(10, 2)], 1)
    keeper.match(frame, [person(10, 2)], 2)
    assert keeper.provisional_match is not None
    assert keeper.match(frame, [person(10, 2), person(10, 3)], 3) is None
    assert keeper.provisional_match is None
    keeper.match(frame, [person(10, 2)], 4)
    keeper.match(frame, [person(10, 2)], 5)
    assert keeper.provisional_match is not None
    keeper.reset_tracking_state_for_new_source()
    assert keeper.provisional_match is None
