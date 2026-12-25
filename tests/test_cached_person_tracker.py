import numpy as np
from goalkeeper_highlights.cached_person_tracker import CachedPersonTracker
from goalkeeper_highlights.models import Box


def test_recycled_ids_are_ignored():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :100] = (0, 0, 255)
    frame[:, 100:] = (255, 0, 0)
    tracker = CachedPersonTracker()
    a = Box(10, 10, 40, 80, .9, 0, 1)
    b = Box(130, 10, 160, 80, .9, 0, 2)
    first = tracker.update(frame, [a, b], 0.)
    second = tracker.update(frame, [Box(130, 10, 160, 80, .9, 0, 1),
                                    Box(10, 10, 40, 80, .9, 0, 2)], .08)
    assert [x.track_id for x in second] == [first[1].track_id, first[0].track_id]


def test_source_reset_and_ball_preservation():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    tracker = CachedPersonTracker()
    person = Box(10, 10, 40, 80, .9, 0, 1)
    ball = Box(50, 50, 55, 55, .9, 32, 99)
    first = tracker.update(frame, [person, ball], 0.)
    tracker.reset()
    second = tracker.update(frame, [person, ball], .08)
    assert first[0].track_id != second[0].track_id
    assert second[1] == ball
