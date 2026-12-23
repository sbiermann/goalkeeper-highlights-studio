import json

import cv2
import numpy as np
import pytest

from goalkeeper_highlights.pitch import COLORS, Pitch, mark


def profile():
    return {
        "model": "wide-v1",
        "points": [
            [0.09, 0.70],
            [0.48, 0.76],
            [0.86, 0.70],
            [0.09, 0.26],
            [0.48, 0.16],
            [0.86, 0.26],
            [0.10, 0.49],
            [0.50, 0.50],
            [0.90, 0.49],
            None,
            None,
            [0.22, 0.58],
            [0.50, 0.62],
            [0.78, 0.58],
            None,
            None,
            [0.48, 0.54],
            None,
            None,
        ],
    }


def test_curves_and_ground_depth():
    p = Pitch.load(json.loads(json.dumps(profile())), 1000, 1000)
    assert p.posts == pytest.approx((90, 860))
    assert p.width == pytest.approx(770)
    assert p.inside(p.goal, (480, 180))
    assert not p.inside(p.goal, (105, 180))
    assert p.woodwork_distance((480, 160)) == pytest.approx(0)
    assert p.woodwork_distance((480, 760)) > 300
    assert p.depth((480, 760)) == pytest.approx(0)
    assert p.depth((500, 620)) == pytest.approx(1 / 3)
    assert p.depth((500, 500)) == pytest.approx(1.0)
    assert p.inside(p.area, (480, 745))
    assert not p.inside(p.area, (480, 775))
    assert p.inside(p.small, (500, 650))
    assert not p.inside(p.small, (500, 600))
    assert not p.corners


def test_side_rays_and_border_clipping():
    data = profile()
    data["points"][14:16] = [[0.20, 0.64], [0.80, 0.64]]
    p = Pitch.load(data, 1000, 1000)
    assert not p.inside(p.small, (80, 650))
    assert p.inside(p.small, (220, 650))
    assert p.inside(p.area, (10, 600))
    assert p.inside(p.area, (990, 600))
    assert p.small[:, 0].min() > 0 and p.small[:, 0].max() < 1000


def test_overlay_colors_and_transparency():
    frame = np.full((720, 1280, 3), 90, np.uint8)
    p = Pitch.load(profile(), 1280, 720)
    p.draw(frame)
    for color in COLORS:
        assert np.any(np.all(frame == color, axis=2))
    assert np.all(frame[20, 20] == 90)
    assert 90 < frame[250, 600, 2] < 255


@pytest.mark.parametrize(
    "index,point",
    [
        (1, [0.02, 0.5]),
        (4, [0.48, 0.8]),
        (7, [0.5, 0.9]),
        (12, [0.5, 0.42]),
        (9, [0.5, 0.6]),
        (16, [0.5, 0.66]),
    ],
)
def test_bad_marks(index, point):
    data = profile()
    data["points"][index] = point
    with pytest.raises(ValueError):
        Pitch.load(data, 1000, 1000)


def test_second_source_copy_and_skip(monkeypatch):
    monkeypatch.setattr("goalkeeper_highlights.pitch.work_area", lambda: (0, 0, 1032, 768))
    frame = np.zeros((600, 1000, 3), np.uint8)
    for name in ("namedWindow", "moveWindow", "setMouseCallback", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    keys = iter([ord("k"), ord("z"), ord("s"), 13])
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    assert mark(frame, "camera", profile()) == profile()


def test_wrong_six_yard_line_keeps_overlays_and_allows_retry(monkeypatch):
    monkeypatch.setattr("goalkeeper_highlights.pitch.work_area", lambda: (0, 0, 1032, 768))
    frame = np.zeros((600, 1000, 3), np.uint8)
    for name in ("namedWindow", "moveWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1)
    ui = {}
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, cb: ui.update(click=cb))
    monkeypatch.setattr(cv2, "imshow", lambda _, image: ui.update(image=image))
    points = profile()["points"]

    def send(point):
        ui["click"](
            cv2.EVENT_LBUTTONDOWN,
            round(point[0] * 1000),
            round(point[1] * 600),
            0,
            None,
        )

    def actions():
        ui["click"](cv2.EVENT_LBUTTONDOWN, 500, 615, 0, None)  # Footer is outside the pitch.
        for point in points[:11]:
            if point is None:
                yield ord("s")
            else:
                send(point)
        send(points[0])
        yield 13
        assert tuple(ui["image"][420, 98]) == (0, 0, 255)
        send(points[11])
        send(points[12])
        send([0.78, 0.78])
        yield 13
        image = ui["image"]
        assert image[180, 500].any() and image[340, 500].any()
        assert tuple(image[468, 788]) == (0, 0, 255)
        send(points[13])
        yield ord("s")
        yield ord("s")
        send([0.50, 0.70])
        yield 13
        assert ui["image"][400, 500, 1] > image[400, 500, 1]
        send(points[16])
        yield ord("s")
        yield ord("s")
        yield 13

    keys = actions()
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    assert mark(frame, "camera", None) == profile()
