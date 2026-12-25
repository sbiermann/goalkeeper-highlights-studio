"""Regression coverage for the P0 load, manual selection and cache contract."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest
import torch

from goalkeeper_highlights import classification, pipeline
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.keeper_profile import load_retrack_profile, save_profile
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.store import AnalysisStore


def fake_transformers(monkeypatch, *, fail_all: bool, fail_bf16: bool = False, fail_quantized: bool = True):
    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            calls.append(kwargs)
            if fail_all or (fail_quantized and "quantization_config" in kwargs) or (fail_bf16 and kwargs.get("torch_dtype") == torch.bfloat16):
                raise RuntimeError("simulated optional kernel failure")
            return cls()

        def eval(self):
            return self

        def parameters(self):
            return iter([SimpleNamespace(device="cuda:0")])

    class Processor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=Processor, Qwen2_5_VLForConditionalGeneration=Model,
        BitsAndBytesConfig=lambda **kwargs: kwargs))
    monkeypatch.setattr(classification, "_package_version", lambda name: "5.27.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    return calls


def test_qwen_quantized_failure_falls_back_to_native_fp16(monkeypatch):
    calls = fake_transformers(monkeypatch, fail_all=False, fail_bf16=True)
    _, _, device, report = classification.load_qwen({"model": "test", "use_4bit": True})
    assert device == "cuda:0"
    assert report["effective_mode"] == "cuda_fp16"
    assert [a["status"] for a in report["attempts"]] == ["failed", "failed", "loaded"]
    assert [a["mode"] for a in report["attempts"]] == ["cuda_bf16", "cuda_4bit", "cuda_fp16"]
    assert "RuntimeError: simulated optional kernel failure" in report["attempts"][0]["traceback"]
    assert "quantization_config" in calls[1] and "quantization_config" not in calls[2]
    assert all(c["attn_implementation"] == "eager" and c["use_kernels"] is False for c in calls)
    assert all(c["device_map"] == {"": 0} for c in calls)


def test_qwen_load_failure_is_not_heuristic_success(monkeypatch):
    fake_transformers(monkeypatch, fail_all=True)
    config = load_config(None)
    config["qwen"]["enabled"] = True
    c = Candidate(0., 5., 2., .1, 1, event_score=.5)
    with pytest.raises(classification.QwenLoadError) as error:
        classification.classify(None, [c], config)
    report = error.value.report
    assert report["status"] == "failed"
    assert [a["mode"] for a in report["attempts"]] == ["cuda_bf16", "cuda_4bit", "cuda_fp16"]
    assert all(a["traceback"] and a["status"] == "failed" for a in report["attempts"])
    assert not c.qwen_first_pass_called


@pytest.mark.parametrize("retrack,force,expected", [(False, False, False), (False, True, False),
                                                       (True, False, True), (True, True, False)])
def test_only_explicit_retracking_reuses_profile(tmp_path: Path, retrack, force, expected):
    path = tmp_path / "profile.json"
    hist = np.full((66, 1), 1 / 66, dtype=np.float32)
    save_profile(path, hist)
    result = load_retrack_profile(path, retrack=retrack, force_reselection=force)
    assert (result is not None) == expected
    if expected:
        np.testing.assert_array_equal(result, hist)


def test_pipeline_preserves_detection_and_error_report_on_qwen_failure(tmp_path, monkeypatch):
    output = tmp_path / "analysis_output"
    config = load_config(None)
    config["qwen"]["enabled"] = True
    config["profiling"]["enabled"] = False
    manifest = SimpleNamespace(total_duration_seconds=100., source_type="directory", files=[
        SimpleNamespace(global_start_seconds=0., global_end_seconds=100.)])
    monkeypatch.setattr(pipeline, "require_tool", lambda *args: None)
    monkeypatch.setattr(pipeline, "prepare_source_timeline", lambda *args: manifest)
    candidate = Candidate(10., 20., 15., .1, 1, event_score=.5)
    monkeypatch.setattr(pipeline, "detect", lambda *args, **kwargs: [candidate])
    fake_transformers(monkeypatch, fail_all=True)
    with pytest.raises(RuntimeError, match="--reclassify-only --qwen"):
        pipeline.run(tmp_path, output, config, overwrite=False)
    assert not (output / "clips").exists()
    report = json.loads((output / "analysis/qwen_load.json").read_text())
    assert report["status"] == "failed"
    assert all(a["traceback"] for a in report["attempts"])
    store = AnalysisStore(output / "analysis.sqlite3")
    try:
        assert store.get_state("detection_complete") is True
        assert store.get_state("preclassification_candidates")[0]["trigger_time"] == 15.
        assert store.get_state("qwen_load") == report
    finally:
        store.close()


@pytest.mark.parametrize("fail_bf16,expected,modes", [
    (False, "cuda_bf16", ["cuda_bf16"]),
    (True, "cuda_4bit", ["cuda_bf16", "cuda_4bit"]),
])
def test_auto_prefers_bf16_then_quantized(monkeypatch, fail_bf16, expected, modes):
    fake_transformers(monkeypatch, fail_all=False, fail_bf16=fail_bf16, fail_quantized=False)
    _, _, _, report = classification.load_qwen({"model": "test", "precision": "auto", "use_4bit": True})
    assert report["effective_mode"] == expected
    assert [a["mode"] for a in report["attempts"]] == modes
