import numpy as np
import pytest

from goalkeeper_highlights.pitch import calibration_layout, calibration_panel


@pytest.mark.parametrize("sw,sh", [(1280, 680), (1600, 860), (1920, 1040), (2560, 1400)])
def test_fit_workspace(sw, sh):
    w, h, row = calibration_layout(1920, 1080, (0, 0, sw, sh))
    assert w + 32 <= sw and h + 3 * row + 64 <= sh
    assert abs(w - h * 16 / 9) < 2
    if sh >= 1040:
        assert w > 1500 and h > 840


def test_footer_keeps_video_clear_and_stable():
    frame = np.full((540, 960, 3), 123, np.uint8)
    for n, error in [(0, ""), (14, "Punkt falsch"), (19, "")]:
        panel = calibration_panel(frame, 30, "camera" * 50, n, "", error, True)
        assert panel.shape == (630, 960, 3)
        assert np.array_equal(panel[:540], frame)
        for line in np.split(panel[540:], 3):
            assert line.max() > 150
            assert np.all(line[:, -8:] == [32, 25, 19])
