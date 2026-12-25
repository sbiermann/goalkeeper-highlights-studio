from goalkeeper_highlights.corner_detection import DefensiveCornerDetector
from goalkeeper_highlights.classification import review_timestamps, apply_visual_decision
from goalkeeper_highlights.models import Box, Candidate


def test_corner_proposal_without_keeper_contact():
    detector = DefensiveCornerDetector({
        "defending_corner_regions": [[0, 0, .1, .2]],
        "defended_goal_region": [[.4, .4, .6, .8]][0],
    }, 1000, 1000, 60)
    keeper = Box(480, 480, 520, 600, .99, 0, 1)
    def ball(x, y):
        return Box(x-2, y-2, x+2, y+2, .95, 32)
    for t in (1., 1.4, 1.8, 2.2):
        assert detector.update(t, keeper, [ball(50, 100)], .9) == []
    result = detector.update(2.5, keeper, [ball(180, 220)], .9)
    assert len(result) == 1
    candidate = result[0]
    assert not candidate.accepted
    assert candidate.contact_frames == 0
    apply_visual_decision(candidate, {
        "category": "corner_kick", "defending_corner": True,
        "goalkeeper_contact": False, "evidence": "visible_corner",
        "evidence_frames": [1, 2], "confidence": .95,
    }, {"allow_defending_corners": True})
    assert candidate.accepted
    assert candidate.category == "corner_kick"


def test_uncalibrated_corner_detector_abstains():
    detector = DefensiveCornerDetector({}, 1000, 1000, 60)
    keeper = Box(480, 480, 520, 600, .99, 0, 1)
    assert detector.update(1., keeper, [Box(10, 10, 14, 14, .9, 32)], .9) == []


def test_review_samples_contact_and_action_boundaries():
    candidate = Candidate(10., 50., 20., .2, 1, action_start=17., action_end=35.)
    timestamps = review_timestamps(candidate, 8)
    assert len(timestamps) == 8
    assert {10., 17., 20., 35., 50.}.issubset(timestamps)
    assert timestamps == sorted(set(timestamps))


def test_calibration_handles_opencv_line_shapes(monkeypatch):
    import numpy as np
    from goalkeeper_highlights import corner_detection as module
    from goalkeeper_highlights.models import Box

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    keeper = Box(90, 40, 110, 70, .9, 0, 1)
    for shape in [(2, 4), (2, 1, 4)]:
        lines = np.array([[10, 50, 60, 50], [10, 50, 10, 90]]).reshape(shape)
        monkeypatch.setattr(module.cv2, "HoughLinesP", lambda *a, **kw: lines)
        detector = module.DefensiveCornerDetector({}, 200, 100, 30)
        detector.calibrate(1., frame, keeper)
        detector.calibrate(2., frame, keeper)
        assert detector.auto_regions
    monkeypatch.setattr(module.cv2, "HoughLinesP", lambda *a, **kw: np.array([1]))
    detector.calibrate(3., frame, keeper)
    assert not detector.auto_regions
