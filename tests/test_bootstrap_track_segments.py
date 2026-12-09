import numpy as np
from goalkeeper_highlights.keeper_bootstrap import AutomaticGoalkeeperDetector
from goalkeeper_highlights.models import Box


def test_recycled_track_id_splits_on_position_jump():
    detector = AutomaticGoalkeeperDetector({}, 400, 200)
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    detector.observe(frame, [Box(10, 20, 40, 80, .9, 0, 1)], [], 0.)
    detector.observe(frame, [Box(12, 20, 42, 80, .9, 0, 1)], [], .08)
    detector.observe(frame, [Box(300, 20, 330, 80, .9, 0, 1)], [], .16)
    assert detector.segment_splits == 1
    assert [e.observations for e in detector.tracks.values()] == [2, 1]


def test_recycled_track_id_splits_on_appearance_change():
    detector = AutomaticGoalkeeperDetector({}, 200, 100)
    box = Box(20, 10, 60, 90, .9, 0, 1)
    red = np.full((100, 200, 3), (0, 0, 255), dtype=np.uint8)
    blue = np.full((100, 200, 3), (255, 0, 0), dtype=np.uint8)
    detector.observe(red, [box], [], 0.)
    detector.observe(blue, [box], [], .08)
    assert detector.segment_splits == 1
    assert len(detector.tracks) == 2
