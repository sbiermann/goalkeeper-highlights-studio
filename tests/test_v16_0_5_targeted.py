import numpy as np
from goalkeeper_highlights.detection import KeeperIdentity, Box, PERSON_CLASS, _has_real_keeper_interaction
from goalkeeper_highlights.models import Candidate


def _save(**kwargs):
    values = dict(start=285.0, end=295.0, trigger_time=288.4,
                  min_normalized_distance=.662, keeper_track_id=1,
                  category='diving_save', contact_frames=8,
                  ball_confidence=.48, identity_confidence=.689,
                  approach_speed=.405, departure_speed=2.72,
                  direction_change=.0038, keeper_motion=1.37)
    values.update(kwargs)
    return Candidate(**values)


def test_distant_unverified_save_rejected():
    candidate = _save()
    assert not _has_real_keeper_interaction(candidate, {'interaction_validation': {}})
    assert candidate.rejection_reason == 'unverified_distant_diving_save'


def test_close_or_credible_diving_saves_remain_valid():
    for kwargs in ({'min_normalized_distance': .30},
                   {'direction_change': .15},
                   {'identity_confidence': .85}):
        assert _has_real_keeper_interaction(_save(**kwargs), {'interaction_validation': {}})


def test_strong_handover_respects_normal_cooldown(monkeypatch):
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    old = Box(10, 10, 20, 45, .9, PERSON_CLASS, 1)
    new = Box(30, 10, 40, 45, .9, PERSON_CLASS, 2)
    identity = KeeperIdentity(frame, old, {'reid_confirmation_frames': 3,
                                          'reid_switch_cooldown_seconds': 1.5,
                                          'reid_new_track_min_margin': 0.0}, 160, 80)
    identity.last_switch_timestamp = 10.0
    monkeypatch.setattr(identity, '_score_all', lambda *_: [(.82, new, {'reference_colour': .8, 'continuity': .95})])
    assert identity.match(frame, [new], 10.10) is None
    assert identity.match(frame, [new], 10.20) is None
    assert identity.match(frame, [new], 10.40) is None
    assert identity.match(frame, [new], 11.60) is not None


def test_weak_handover_keeps_normal_cooldown(monkeypatch):
    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    old = Box(10, 10, 20, 45, .9, PERSON_CLASS, 1)
    new = Box(30, 10, 40, 45, .9, PERSON_CLASS, 2)
    identity = KeeperIdentity(frame, old, {'reid_confirmation_frames': 2,
                                          'reid_switch_cooldown_seconds': 1.5,
                                          'reid_new_track_min_margin': 0.0}, 160, 80)
    identity.last_switch_timestamp = 10.0
    monkeypatch.setattr(identity, '_score_all', lambda *_: [(.66, new, {'reference_colour': .52, 'continuity': .95})])
    assert identity.match(frame, [new], 10.10) is None
    assert identity.match(frame, [new], 10.40) is None
    assert identity.match(frame, [new], 11.60) is not None
