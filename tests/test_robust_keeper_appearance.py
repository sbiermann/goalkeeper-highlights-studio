import numpy as np
from goalkeeper_highlights.keeper_appearance import _appearance_histogram, _hist_similarity
from goalkeeper_highlights.keeper_identity import KeeperIdentity
from goalkeeper_highlights.models import Box


def test_chromatic_descriptor_tolerates_brightness():
    box = Box(0, 0, 40, 80, .9, 0, 1)
    bright = np.full((80, 40, 3), (0, 0, 240), dtype=np.uint8)
    dark = np.full_like(bright, (0, 0, 100))
    assert _hist_similarity(_appearance_histogram(bright, box),
                            _appearance_histogram(dark, box)) > .9


def test_missing_descriptor_is_not_identity_evidence():
    assert _hist_similarity(None, None) == 0.


def test_long_loss_requires_repeated_confirmation(monkeypatch):
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    box = Box(20, 10, 60, 90, .9, 0, 1)
    identity = KeeperIdentity(frame, box, {}, 200, 100)
    monkeypatch.setattr(identity, "_score_all", lambda *_: [
        (.95, box, {"reference_colour": .95, "continuity": .2})])
    for i in range(5):
        assert identity.match(frame, [box], 10 + i*.08) is None
    assert identity.match(frame, [box], 10.4) is not None
