"""Regression for repeated public tracking calls, with real ByteTrack callbacks."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
import ultralytics
from ultralytics.engine.model import Model
from ultralytics.engine.results import Results
from ultralytics.trackers import register_tracker
from ultralytics.trackers.byte_tracker import BYTETracker

from goalkeeper_highlights.detection import _TrackRunner, boxes_from_result, _precision_kwargs
from goalkeeper_highlights.config import load_config


class SyntheticTrackingModel:
    """Supply deterministic detector results to the real Model.track and ByteTrack."""
    track = Model.track

    def __init__(self):
        cfg_path = Path(ultralytics.__file__).parent / "cfg/trackers/bytetrack.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.tracker = BYTETracker(SimpleNamespace(**cfg))
        self.predictor = SimpleNamespace(
            trackers=[self.tracker], args=SimpleNamespace(mode="track", task="detect"),
            dataset=SimpleNamespace(mode="image", bs=1), vid_path=[None])
        self.callbacks = defaultdict(list)
        register_tracker(self, persist=True)
        self.calls = 0

    def add_callback(self, event, callback):
        self.callbacks[event].append(callback)

    def predict(self, source, stream=False, **kwargs):
        self.calls += 1
        # The inference stub is the only substituted pipeline step.
        result = Results(source, path="frame.jpg", names={0: "person", 32: "ball"}, boxes=torch.tensor([
            [10, 10, 30, 70, .92, 0],
            [60, 10, 80, 70, .88, 0],
            [42, 42, 48, 48, .85, 32],
        ]))
        self.predictor.results = [result]
        for name in ("on_predict_start", "on_predict_batch_start", "on_predict_postprocess_end"):
            for callback in self.callbacks[name]:
                callback(self.predictor)
        return self.predictor.results


@pytest.mark.parametrize("mode", ["legacy", "optimized"])
def test_track_runner_matches_public_api_for_300_frames_and_source_reset(mode):
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    yolo = load_config(None)["yolo"]
    direct = SyntheticTrackingModel()
    runner = _TrackRunner(SyntheticTrackingModel(), yolo=yolo, device="cpu", fp16_enabled=False, mode=mode)
    baseline = [boxes_from_result(direct.track(source=frame, persist=True, **runner.kwargs)[0])
                for _ in range(300)]
    model = runner.model
    update_func = model.tracker.update.__func__
    registered_counts = {k: len(v) for k, v in model.callbacks.items() if v}
    # Warmup through same API and reset when first source begins.
    runner.run(frame, source_changed=False)
    for i, expected in enumerate(baseline):
        result, breakdown = runner.run(frame, source_changed=(i == 0))
        boxes = boxes_from_result(result)
        assert len(boxes) == len(expected) == 3
        assert len(runner.raw_balls) == 1
        assert runner.raw_balls[0].track_id is None
        assert [box.class_id for box in boxes] == [box.class_id for box in expected]
        assert all(box.track_id is not None for box in boxes)
        assert model.tracker.frame_id == i+1
        assert model.tracker.update.__func__ is update_func
        assert {k: len(v) for k, v in model.callbacks.items() if v} == registered_counts
        assert breakdown.callback_ms == 0.
    runner.run(frame, source_changed=True)
    assert model.tracker.frame_id == 1
    assert model.calls == 302
    assert runner.mode == "legacy"


def test_precision_api_for_new_and_old_ultralytics(monkeypatch):
    from ultralytics import cfg
    monkeypatch.setattr(cfg, "DEFAULT_CFG_DICT", {"quantize": None})
    assert _precision_kwargs(True) == {"quantize": 16}
    assert _precision_kwargs(False, explicit_fp32=True) == {"quantize": 32}
    monkeypatch.setattr(cfg, "DEFAULT_CFG_DICT", {"half": False})
    assert _precision_kwargs(True) == {"half": True}
    assert _precision_kwargs(False, explicit_fp32=True) == {"half": False}
    assert _precision_kwargs(False) == {}


def test_default_config_files_are_identical():
    root = Path(__file__).resolve().parents[1]
    assert (root / "config/default.yaml").read_bytes() == (root / "src/goalkeeper_highlights/default.yaml").read_bytes()
