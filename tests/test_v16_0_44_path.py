import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from goalkeeper_highlights.math_native import Camera
from goalkeeper_highlights.math_path import optimize, phases
from goalkeeper_highlights.math_review import MotionRules, global_motion, math_review
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.qwen_ball_evidence import BallObservation
from goalkeeper_highlights.sources import SourceItem, SourceManifest
from goalkeeper_highlights.store import AnalysisStore


def sample(i, x, y=145, score=0.7):
    return BallObservation(i / 25, (x - 3, y - 3, x + 3, y + 3), score, (100, 100, 140, 200))


def test_global_path_distractors_and_camera():
    real = [sample(i, 20 + 4 * i) for i in range(25)]
    other = [sample(i, 300, score=0.99) for i in range(25)]
    paths, diag = optimize(real + other, {id(x) for x in real}, {})
    assert len(paths) == 1 and len(paths[0]) == 25
    assert diag["penalties"]["static"] == 25
    assert diag["selected_original_frames"] == 25
    paths, _ = optimize(real, set(), {i / 25: (4 * i, 0) for i in range(25)})
    assert not paths


def test_camera_recovers_known_shift():
    camera = Camera()
    frame = np.random.default_rng(42).integers(0, 255, (240, 360, 3), dtype=np.uint8)
    camera.observe(0.0, 0.0, frame)
    camera.observe(0.04, 0.04, np.roll(frame, 3, axis=1))
    assert camera.samples[-1][2] == pytest.approx(3, abs=0.3)


def test_locked_shoe_does_not_create_control():
    values = [sample(i, 115 + i, 190) for i in range(20)]
    for i, x in enumerate(values):
        x.keeper = (100 + i, 100, 140 + i, 200)
    paths, diag = optimize(values, set(), {})
    assert not paths and diag["penalties"]["shoe"] == 20


def test_short_occlusion_keeps_observed_points_only():
    values = [sample(i, 100 + i) for i in [*range(12), *range(18, 30)]]
    paths, _ = optimize(values, set(), {})
    assert len(paths) == 1
    assert [x.timestamp for x in paths[0]] == [x.timestamp for x in values]
    assert any(step[0] == "occluded" for chain in phases(paths) for step in chain)
    separated, _ = optimize(values + [sample(i, 100 + i) for i in range(60, 80)], set(), {})
    assert len(separated) == 2


def test_original_retained_without_claiming_reconfirmation():
    base = {"actions": [{"kind": "keeper_control", "near_start": 1.0, "near_end": 1.5}]}
    result = global_motion([], [], {}, base, MotionRules())
    assert result["status"] == "original_only" and not result["actions"]
    assert result["preserved_original_actions"] == base["actions"]


def test_native_replay_video_and_invalidation(tmp_path, monkeypatch):
    from goalkeeper_highlights import sources, vlm_ball_search

    video = tmp_path / "source.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    assert out.isOpened()
    frame = np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    for i in range(20):
        out.write(frame)
    out.release()
    manifest = SourceManifest(
        "file", str(video), 0.8, [SourceItem(video.name, str(video), 0.8, 0.0, 0.8)]
    )
    (tmp_path / "source_manifest.json").write_text(json.dumps(manifest.as_dict()))
    monkeypatch.setattr(sources, "prepare_source_timeline", lambda *a, **kw: manifest)
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    store.set_state("preclassification_candidates", [Candidate(0.0, 0.8, 0.4, 0.1, 1).as_dict()])
    store.set_state("detection_complete", True)
    store.append_frames([(i, i / 25, 1, 1, 0, 1) for i in range(20)])
    store.close()
    calls = []

    def detect(self, frame):
        x = len(calls) % 20 * 3 + 80
        calls.append(x)
        return [((x, 150, x + 6, 156), 0.8)]

    monkeypatch.setattr(vlm_ball_search.TiledBallDetector, "__call__", detect)
    model = tmp_path / "model.pt"
    model.write_bytes(b"first")

    def run(refresh=False):
        return math_review(
            tmp_path, source=video, ball_model=str(model), diagnostic_video=True, refresh_cache=refresh
        )["scenes"][0]

    first = run()
    assert first["native_search"]["status"] == "completed", first["native_search"]
    second = run()
    assert len(calls) == 20 and second["native_search"]["cache_hit"]
    assert first["global_native"] == second["global_native"]
    cap = cv2.VideoCapture(second["diagnostic_video"])
    assert sum(cap.read()[0] for _ in range(21)) == 20
    cap.release()
    model.write_bytes(b"second")
    assert not run()["native_search"]["cache_hit"]
    assert not run(True)["native_search"]["cache_hit"]
    assert len(calls) == 60
    Path(first["native_search"]["cache_file"]).unlink()


def test_video_requires_source(tmp_path):
    with pytest.raises(ValueError, match="source"):
        math_review(tmp_path, diagnostic_video=True)


def test_tied_trajectories_do_not_confirm_contact():
    values = [
        sample(i, x + d)
        for i, x in enumerate([30, 42, 54, 66, 78, 87, 94, 100, 105, 107, 108, 109, 108, 107, 106])
        for d in (0, 300)
    ]
    result = global_motion(values, values, {}, {"actions": []}, MotionRules())
    assert result["ambiguous_times"]
    assert not result["actions"]
