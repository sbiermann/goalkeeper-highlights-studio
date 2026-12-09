import numpy as np
from goalkeeper_highlights.keeper_profile import load_profile, save_profile, match_profile
from goalkeeper_highlights.keeper_appearance import _appearance_histogram
from goalkeeper_highlights.models import Box


def test_profile_roundtrip_and_corruption(tmp_path):
    path = tmp_path / "anchor.json"
    hist = np.full((66, 1), 1 / 66, dtype=np.float32)
    save_profile(path, hist)
    np.testing.assert_array_equal(load_profile(path), hist)
    path.write_text("invalid", encoding="utf-8")
    assert load_profile(path) is None


def test_three_part_profile_and_ambiguous_match():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    box = Box(2, 2, 40, 98, 1.0, 0, 1)
    other = Box(50, 2, 90, 98, 1.0, 0, 2)
    frame[:, :40] = (0, 0, 255)
    frame[:, 50:90] = (255, 0, 0)
    hist = _appearance_histogram(frame, box, include_socks=True)
    assert hist.shape == (66, 1)
    assert match_profile(frame, [box, other], hist) is box
    frame[:, 50:90] = (0, 0, 255)
    assert match_profile(frame, [box, other], hist) is None


def test_single_garment_mismatch_cannot_be_compensated():
    from goalkeeper_highlights.keeper_appearance import clothing_scores
    from goalkeeper_highlights.keeper_identity import KeeperIdentity
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    box = Box(10, 10, 50, 110, 1., 0, 1)
    frame[10:110, 10:50] = (0, 0, 255)
    anchor = _appearance_histogram(frame, box, include_socks=True)
    identity = KeeperIdentity(frame, box, {}, 120, 120, reference_profile=anchor)
    for start, end in [(25, 58), (60, 82), (88, 104)]:
        changed = frame.copy()
        changed[start:end, 10:50] = (255, 0, 0)
        scores = clothing_scores(anchor, _appearance_histogram(changed, box, include_socks=True))
        assert min(scores) < .55
        assert match_profile(changed, [box], anchor) is None
        assert identity.match(changed, [box], 1.) is None


def test_unknown_visibility_cannot_confirm_new_track():
    from goalkeeper_highlights.keeper_identity import KeeperIdentity
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    box = Box(10, 10, 50, 110, 1., 0, 1)
    anchor = _appearance_histogram(frame, box, include_socks=True)
    identity = KeeperIdentity(frame, box, {}, 120, 120, reference_profile=anchor)
    clipped = Box(0, 10, 40, 110, 1., 0, 2)
    assert identity.match(frame, [clipped], .1) is None
