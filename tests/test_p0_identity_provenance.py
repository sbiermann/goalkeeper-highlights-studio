import numpy as np
from goalkeeper_highlights.models import Box
from goalkeeper_highlights.keeper_identity import KeeperIdentity
from goalkeeper_highlights.keeper_appearance import _appearance_histogram, _hist_similarity
from goalkeeper_highlights.store import AnalysisStore


def test_same_track_different_clothing_is_not_confirmed():
    box = Box(10, 10, 50, 90, .99, 0, 1)
    first = np.zeros((100, 100, 3), dtype=np.uint8)
    first[10:90, 10:50] = (0, 0, 255)
    second = first.copy()
    second[10:90, 10:50] = (255, 0, 0)
    identity = KeeperIdentity(first, box, {}, 100, 100)
    anchor = identity.anchor_hist.copy()
    assert identity.match(second, [box], .1) is None
    np.testing.assert_array_equal(anchor, identity.anchor_hist)


def test_shorts_are_independent_appearance_evidence():
    box = Box(10, 10, 50, 90, .99, 0, 1)
    first = np.zeros((100, 100, 3), dtype=np.uint8)
    first[10:90, 10:50] = (0, 0, 255)
    second = first.copy()
    second[50:68, 10:50] = (255, 0, 0)
    assert _hist_similarity(_appearance_histogram(first, box),
                            _appearance_histogram(second, box)) < .9


def test_unconfirmed_rows_do_not_enter_recovery(tmp_path):
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    try:
        store.append_frames([
            (1, 1., 2, 1, 1, 1, "confirmed", .9, "existing_track", 1),
            (2, 2., 2, 1, 1, 1, "provisional", .5, "pending", None),
        ])
        store.append_detections([
            (i, float(i), track, cls, .9, 10., 10., 20., 30.)
            for i in (1, 2) for track, cls in ((1, 0), (None, 32))
        ])
        assert [row["frame_index"] for row in store.recovery_observations()] == [1]
        assert store.keeper_box_at(2.) is None
        assert store.keeper_identity_timeline()[1]["keeper_identity_status"] == "provisional"
    finally:
        store.close()
