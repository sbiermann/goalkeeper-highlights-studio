import json
from pathlib import Path

import numpy as np
import pytest

from goalkeeper_highlights import football_math as fm
from goalkeeper_highlights.math_review import math_review
from goalkeeper_highlights.pitch import Pitch
from goalkeeper_highlights.qwen_ball_evidence import BallObservation
from goalkeeper_highlights.store import AnalysisStore

POINTS = [
    [0.25, 0.85],
    [0.75, 0.85],
    [0.75, 0.15],
    [0.25, 0.15],
    [0.05, 0.85],
    [0.95, 0.85],
    [0.85, 0.45],
    [0.15, 0.45],
    [0.18, 0.85],
    [0.82, 0.85],
    [0.75, 0.70],
    [0.25, 0.70],
    [0.50, 0.6],
    [0.01, 0.8],
    None,
]
P = Pitch.load(POINTS, 1000, 1000)


def ball(i, x, y, others=()):
    return BallObservation(i / 25, (x - 4, y - 4, x + 4, y + 4), 0.8, None, other_people=others)


def motion(points):
    return {
        "path": [
            {"time": i / 25, "center": p, "phase": "tracking", "camera_shift": (0, 0), "segment": 0}
            for i, p in enumerate(points)
        ],
        "ambiguous_times": [],
        "actions": [],
    }


def test_shot_and_cross_without_touch():
    shots = fm.trajectories(motion([(500, 600 + i * 16) for i in range(18)]), P, {})
    assert any(e["kind"] == "possible_goal_line_crossing" for e in shots)
    assert all(e["evidence"]["requires_visual_confirmation"] for e in shots)
    wide = fm.trajectories(motion([(795, 600 + i * 16) for i in range(18)]), P, {})
    assert any(e["kind"] == "shot_wide_candidate" for e in wide)
    cross = fm.trajectories(motion([(30 + 10 * i, 550) for i in range(20)]), P, {})
    assert any(e["kind"] == "cross_into_box" for e in cross)


def test_run_can_exist_without_ball():
    samples = [fm.Frame(i / 10, (500, 840 - i * 14), 110, [(490, 690)]) for i in range(12)]
    assert any(e["kind"] == "one_on_one_candidate" for e in fm.keeper_runs(samples, P))
    assert not fm.keeper_runs(samples[:4] + samples[9:], P)


def test_build_up_keeps_release_and_drop_distinct():
    for foot in (False, True):
        points = [(500, 750)] * 12 + [(510, 790 if foot else 750), (580, 750)]
        frames = {i / 25: fm.Frame(i / 25, (500, 800), 100, []) for i in range(len(points))}
        events = fm.build_up(motion(points), frames, P)
        assert events[0]["kind"] == ("punt_candidate" if foot else "throw_candidate")
    points = [(500 + 4 * i, 800) for i in range(25)]
    frames = {i / 25: fm.Frame(i / 25, p, 100, []) for i, p in enumerate(points)}
    assert fm.build_up(motion(points), frames, P)[0]["kind"] == "dribble_candidate"


@pytest.mark.parametrize(
    "x,y,players,kind",
    [
        (10, 800, [(10, 800), (400, 600), (500, 600), (600, 600)], "opponent_corner_candidate"),
        (500, 600, [(500, 600)], "penalty_candidate"),
        (500, 360, [(500, 360), (510, 510), (520, 510), (530, 510)], "dangerous_free_kick_candidate"),
    ],
)
def test_restarts_require_setup_and_follow_through(x, y, players, kind):
    values = [ball(i, x, y) for i in range(20)]
    lookup = {i / 25: fm.Frame(i / 25, (500, 840), 100, players) for i in range(30)}
    assert not fm.restarts(values, lookup, P)
    values.extend(ball(20 + i, x + 9 * (i + 1), y + 5 * (i + 1)) for i in range(6))
    assert fm.restarts(values, lookup, P)[0]["kind"] == kind
    assert not fm.restarts(values, {}, P)


def test_repeated_background_not_applied_to_moving_crossing():
    values = [ball(i, 500, 700) for i in (0, 100, 200)]
    values.extend(ball(300 + i, 470 + 10 * i, 700) for i in range(7))
    kept, audit = fm.filter_balls(values, P, {})
    assert audit["counts"]["recurring_background"] == 3
    assert len(kept) == 7


def test_person_lock_and_size_filter():
    values = [ball(i, 100 + i * 3, 500, ((90 + i * 3, 465, 110 + i * 3, 565),)) for i in range(15)]
    values.append(BallObservation(2.0, (400, 450, 500, 550), 0.9, None))
    kept, audit = fm.filter_balls(values, P, {})
    assert not kept
    assert audit["counts"] == {"person_locked": 15, "implausible_size": 1}


def test_merge_only_related_cores_and_preserve_fallback():
    events = [
        fm.event("D", "corner", 1.0, 2.0),
        fm.event("B", "cross", 2.5, 3.0),
        fm.event("A", "save", 3.1, 4.0),
        fm.event("C", "pass", 8.0, 9.0),
    ]
    snapshot = [
        {
            "accepted": True,
            "start": 12.0,
            "end": 18.0,
            "trigger_time": 13.0,
            "action_start": 12.0,
            "action_end": 17.0,
        }
    ]
    clips = fm.plan(events, snapshot, 0.0, 15.0)
    assert len(clips) == 3 and clips[0]["categories"] == ["D", "B", "A"]
    assert clips[0]["clip_start"] == 0 and clips[-1]["clip_end"] == 15
    assert clips[-1]["heuristic"] == [1]
    with pytest.raises(ValueError):
        fm.plan(events, [], 2.0, 15.0)


def test_calibration_validation_and_overlay():
    frame = np.zeros((1000, 1000, 3), np.uint8)
    P.draw(frame)
    assert frame.any()
    with pytest.raises(ValueError):
        Pitch.load([POINTS[1], POINTS[0], *POINTS[2:]], 1000, 1000)
    with pytest.raises(ValueError):
        Pitch.load(POINTS[:12] + [[0.99, 0.01], None, None], 1000, 1000)


def test_whole_source_with_empty_candidate_snapshot(tmp_path):
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    store.save_video(
        path=Path("v.mp4"),
        duration=2.0,
        fps=25,
        width=1000,
        height=1000,
        frame_count=50,
        decoder="opencv",
    )
    store.set_state("preclassification_candidates", [])
    store.set_state("detection_complete", True)
    store.append_frames([(i, i / 25, 1, 1, 0, 1) for i in range(50)])
    store.append_detections(
        [(i, i / 25, 1, 0, 0.8, 460.0, 740.0 - i * 6, 540.0, 840.0 - i * 6) for i in range(50)]
    )
    store.close()
    manifest = {
        "total_duration_seconds": 2.0,
        "files": [
            {"path": "v.mp4", "name": "v.mp4", "global_start_seconds": 0.0, "global_end_seconds": 2.0}
        ],
    }
    (tmp_path / "source_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="calibrate"):
        math_review(tmp_path, four_categories=True)
    (tmp_path / "pitch_calibration.json").write_text(
        json.dumps({"manifest": manifest, "profiles": {"v.mp4": POINTS}})
    )
    report = math_review(tmp_path, four_categories=True)
    assert report["football"]["counts"]["B"] >= 1
    assert report["football"]["sources"][0]["frames"] == 50
    assert report["football"]["comparison"] == []


def test_review_pipeline_produces_playable_clip_and_overlay(tmp_path, monkeypatch):
    import shutil

    import cv2

    from goalkeeper_highlights import pitch, vlm_ball_search
    from goalkeeper_highlights.models import Candidate
    from goalkeeper_highlights.sources import prepare_source_timeline

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg not installed")
    video = tmp_path / "field.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    assert out.isOpened()
    for _ in range(24):
        out.write(np.zeros((360, 640, 3), np.uint8))
    out.release()
    prepare_source_timeline(video, tmp_path, "ffmpeg", "ffprobe")
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    store.save_video(
        path=video, duration=0.96, fps=25, width=640, height=360, frame_count=24, decoder="opencv"
    )
    store.set_state("preclassification_candidates", [Candidate(0.0, 0.96, 0.5, 0.1, 1).as_dict()])
    store.set_state("detection_complete", True)
    store.append_frames([(i, i / 25, 0, 0, 0, None) for i in range(24)])
    store.close()
    monkeypatch.setattr(pitch, "mark", lambda *a: POINTS)
    monkeypatch.setattr(vlm_ball_search.TiledBallDetector, "__call__", lambda self, frame: [])
    report = math_review(
        tmp_path, source=video, calibrate=True, review_clips=True, diagnostic_video=True
    )
    assert report["status"] == "completed", report
    for p in (
        report["scenes"][0]["diagnostic_video"],
        report["football"]["sources"][0]["proposals"][0]["clip"],
    ):
        cap = cv2.VideoCapture(p)
        assert cap.read()[0]
        cap.release()
