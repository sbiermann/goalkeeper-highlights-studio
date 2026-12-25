from test_v16_0_45_football import P, motion

from goalkeeper_highlights import highlight_score as hs
from goalkeeper_highlights.football_math import Frame


def run(points, keeper=(500, 320), others=(), bad=()):
    m = motion(points)
    m["ambiguous_times"] = list(bad)
    samples = [Frame(row["time"], keeper, 100, list(others)) for row in m["path"]]
    return hs.score(samples, P, {"motion": m})


def test_one_touch_outside_without_possession():
    scores, events = run([(450, 320), (475, 320), (500, 320), (500, 295), (500, 270)])
    assert scores[0.08][2] == 95
    assert events[0]["kind"] == "direct_touch_candidate"
    assert hs.edit(scores, [], [], 0, 10)[0]["categories"] == []


def test_straight_pass_and_contested_or_ambiguous_contact():
    assert not run([(x, 320) for x in range(450, 551, 25)])[1]
    points = [(450, 320), (475, 320), (500, 320), (500, 295), (500, 270)]
    assert not run(points, others=[(500, 320)])[1]
    assert not run(points, bad=[0.08])[1]


def test_flying_ball_and_stationary_net():
    scores, _ = run([(500, 780)] * 25, None)
    assert max(r[4] for r in scores.values()) < 35
    scores, _ = run([(500, y) for y in range(500, 821, 20)], None)
    assert scores[0.64][1] >= 85
    away, _ = run([(500, y) for y in range(820, 499, -20)], None)
    assert away[0.64][1] < scores[0.64][1]


def test_uncovered_search_and_isolated_sources():
    scores = {i: [i, 0, 0, 0, 65] for i in range(100)}
    windows = list(hs.search_windows(scores, [(7, 21), (32, 34)], 0, 100))
    assert all(0 <= a < b <= 100 and b - a <= 24 for a, b in windows)
    assert all(b <= 7 or a >= 21 for a, b in windows)
    assert sum(b - a for a, b in windows) == 84


def test_keeper_control_without_area_and_no_class_requirement():
    samples = [Frame(t, (500, 320), 100, []) for t in range(4)]
    scores, _ = hs.score(
        samples,
        P,
        {
            "motion": {
                "path": [],
                "ambiguous_times": [],
                "actions": [
                    {"kind": "keeper_control", "incoming": True, "start": 1, "end": 2, "foot_observations": 0}
                ],
            }
        },
    )
    assert scores[1][2:] == [100, 0, 100]


def test_temporal_hysteresis():
    scores = {t: [t, 0, 0, 0, 0] for t in range(30)}
    for t, v in [(6, 35), (7, 60), (9, 80), (18, 70)]:
        hs.boost(scores, t, 1, v)
    clips = hs.edit(scores, [], [], 0, 30)
    assert [(g["start"], g["end"]) for g in clips] == [(6, 9), (18, 18)]
    assert clips[0]["clip_start"] == 1 and clips[0]["clip_end"] <= clips[1]["clip_start"]


def test_side_delivery_with_crowd_without_corner_mark():
    from dataclasses import replace

    assert not replace(P, corners=[]).corners
    players = [(x, 600) for x in range(300, 800, 80)]
    path = motion([(870 - i * 30, 420 + i * 10) for i in range(10)])
    scores, events = hs.score(
        [Frame(r["time"], None, 0, players) for r in path["path"]], replace(P, corners=[]), {"motion": path}
    )
    assert events and max(r[3] for r in scores.values()) >= 90


def test_extra_search_and_video_without_candidates(tmp_path, monkeypatch):
    import shutil

    import cv2
    import numpy as np
    import pytest
    from test_v16_0_45_football import POINTS

    from goalkeeper_highlights import pitch, vlm_ball_search
    from goalkeeper_highlights.math_review import math_review
    from goalkeeper_highlights.sources import prepare_source_timeline
    from goalkeeper_highlights.store import AnalysisStore

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg")
    video = tmp_path / "test.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for _ in range(25):
        out.write(np.zeros((360, 640, 3), np.uint8))
    out.release()
    prepare_source_timeline(video, tmp_path, "ffmpeg", "ffprobe")
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    store.save_video(
        path=video, duration=1.0, fps=25, width=640, height=360, frame_count=25, decoder="opencv"
    )
    store.set_state("preclassification_candidates", [])
    store.set_state("detection_complete", True)
    store.append_frames([(i, i / 25, 1, 1, 0, 1) for i in range(25)])
    store.append_detections([(i, i / 25, 1, 0, 0.9, 280.0, 220.0, 340.0, 300.0) for i in range(25)])
    store.append_detections(
        [(i, i / 25, 2, 32, 0.9, 160.0 + i * 5, 200.0, 166.0 + i * 5, 206.0) for i in range(25)]
    )
    store.close()
    monkeypatch.setattr(pitch, "mark", lambda *a: POINTS)
    monkeypatch.setattr(vlm_ball_search.TiledBallDetector, "__call__", lambda self, frame: [])
    report = math_review(
        tmp_path, source=video, calibrate=True, score_review=True, review_clips=True, diagnostic_video=True
    )
    src = report["football"]["sources"][0]
    assert report["status"] == "completed", src.get("extra_searches")
    assert len(src["score_timeline"]) == 25
    assert src["extra_searches"][0]["search"]["decoded"] == 25
    for key in ("clip", "diagnostic_video"):
        cap = cv2.VideoCapture(src["proposals"][0][key])
        assert cap.read()[0]
        cap.release()
