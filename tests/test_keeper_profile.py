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
    box = Box(0, 0, 40, 100, 1.0, 0, 1)
    other = Box(50, 0, 90, 100, 1.0, 0, 2)
    frame[:, :40] = (0, 0, 255)
    frame[:, 50:90] = (255, 0, 0)
    hist = _appearance_histogram(frame, box, include_socks=True)
    assert hist.shape == (66, 1)
    assert match_profile(frame, [box, other], hist) is box
    frame[:, 50:90] = (0, 0, 255)
    assert match_profile(frame, [box, other], hist) is None
