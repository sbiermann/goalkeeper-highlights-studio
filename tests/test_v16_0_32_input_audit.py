import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from goalkeeper_highlights import classification, qwen_input_audit as audit
from goalkeeper_highlights.cli import parser
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.qwen_processor_audit import export_processor_images
from goalkeeper_highlights.sources import SourceItem, SourceManifest
from goalkeeper_highlights.store import AnalysisStore


def test_actual_qwen_patch_inversion(tmp_path):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    processor = Qwen2VLImageProcessor(do_resize=False)
    images = [np.random.default_rng(i).integers(0, 256, shape, dtype=np.uint8)
              for i, shape in enumerate([(56, 84, 3), (84, 56, 3)])]
    tensors = processor(images=[Image.fromarray(i) for i in images], return_tensors="pt")
    result = export_processor_images(processor, tensors, tmp_path)
    assert result["status"] == "ok", result
    assert len(result["frames"]) == 2
    for image, row in zip(images, result["frames"], strict=True):
        assert row["size"] == [image.shape[1], image.shape[0]]
        for path in row["previews"]:
            np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / path)), image)
    assert result["frames"][0]["pixel_values_sha256"] != result["frames"][1]["pixel_values_sha256"]
    assert export_processor_images(SimpleNamespace(), tensors, tmp_path)["status"] == "unavailable"


def test_dense_samples_near_contact_and_source_boundary():
    c = Candidate(5, 20, 10, .1, 1, review_start=5, review_end=20, review_source_end=20)
    times = audit.focused_timestamps(c, 8)
    assert len(times) == 8 and times == sorted(set(times))
    assert min(times) < 10 < max(times)
    assert max(abs(t-10) for t in times) <= .91
    c.review_source_end = c.review_end = 10.1
    assert all(t < 10.1 for t in audit.focused_timestamps(c, 8))


def test_audit_prompt_and_cli():
    assert "Example" not in audit.neutral_prompt(8)
    assert "FRAME" in audit.neutral_prompt(8)
    assert "do not use JSON" in audit.neutral_prompt(8, free=True)
    parsed = parser().parse_args(["analyze", "source", "--output", "existing",
                                 "--reclassify-only", "--qwen-input-audit", "--qwen-audit-indices", "2", "5"])
    assert parsed.qwen_input_audit and parsed.qwen_audit_indices == [2, 5]


def test_read_only_store_does_not_create_database(tmp_path):
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        AnalysisStore(tmp_path / "does_not_exist.db", read_only=True)
    assert not (tmp_path / "does_not_exist.db").exists()


def test_audit_runs_variants_on_same_source_frames_without_writing_analysis(tmp_path, monkeypatch):
    cfg = load_config(None)
    output = tmp_path / "existing"
    output.mkdir()
    source = tmp_path / "match"
    manifest = SourceManifest("directory", str(source), 20., [
        SourceItem("one.mp4", str(source / "one.mp4"), 10., 0., 10.),
        SourceItem("two.mp4", str(source / "two.mp4"), 10., 10., 20.)])
    (output / "source_manifest.json").write_text(json.dumps(manifest.as_dict()))
    database = output / "analysis.sqlite3"
    original = Candidate(11, 16, 13, .1, 1, action_start=12, action_end=14, candidate_id="sample")
    with_store = AnalysisStore(database)
    with_store.set_state("detection_complete", True)
    with_store.set_state("preclassification_candidates", [original.as_dict()])
    with_store.replace_candidates([original])
    with_store.close()
    before = database.read_bytes()
    (output / "goalkeeper_highlights.mp4").write_bytes(b"untouched")

    class Capture:
        def __init__(self, path):
            assert path.endswith("two.mp4")
            self.pos = 0.
        def set(self, code, value): self.pos = value
        def get(self, code):
            return self.pos if code == classification.cv2.CAP_PROP_POS_MSEC else self.pos/40+1
        def read(self):
            return True, np.full((112, 168, 3), 70, dtype=np.uint8)
        def release(self): pass

    monkeypatch.setattr(classification.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(audit, "prepare_source_timeline", lambda *a: manifest)
    monkeypatch.setattr(AnalysisStore, "keeper_box_at", lambda *a: (60., 35., 80., 70.))
    monkeypatch.setattr(AnalysisStore, "ball_box_at", lambda *a, **k: (65., 40., 70., 45.))
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    processor = Qwen2VLImageProcessor(min_pixels=28*28, max_pixels=112*168)
    loads, calls = [], []
    def load(cfg):
        loads.append(cfg["precision"])
        return SimpleNamespace(image_processor=processor), None, "cpu", {"effective_mode": "mock"}
    monkeypatch.setattr(audit, "load_qwen", load)
    class Generator:
        def __init__(self, *a): pass
        def generate(self, images, *, prompt, constrain, input_audit):
            import hashlib
            digest = hashlib.sha256(b"".join(i.tobytes() for i in images)).hexdigest()
            processed = processor(images=images, return_tensors="pt")
            calls.append((prompt, constrain, digest))
            metadata = {"frame_sha256": digest, "processor_audit": input_audit(processed),
                        "structured_output": "json_schema" if constrain else "disabled",
                        "loop_stopped": False, "token_limit_reached": False}
            raw = json.dumps({"evidence":"visible_contact", "category":"catch", "evidence_frames":[1],
                              "confidence":.9, "quality_score":.8, "description":"Touch"})
            return raw, metadata
    monkeypatch.setattr(audit, "ReviewGenerator", Generator)
    result = audit.audit_qwen(source, output, cfg, indices=[1])
    assert result["status"] == "completed", result
    assert loads == ["bf16"] and len(calls) == 7
    trials = result["results"][0]["variants"]
    assert trials["neutral_marked_json"]["same_input_images_as_reference"]
    assert trials["neutral_marked_prompt_only"]["same_processor_pixels_as_reference"]
    assert trials["neutral_marked_free"]["status"] == "needs_human_review"
    assert trials["neutral_marked_free"]["same_processor_pixels_as_reference"]
    assert not trials["neutral_plain_json"]["same_input_images_as_reference"]
    assert not trials["neutral_detail_json"]["same_input_images_as_reference"]
    assert result["results"][0]["crop_metrics"][0]["ball_fraction_in_crop"] == 1.
    assert result["results"][0]["frame_coverage"]["focused"]["before_trigger"] > 0
    assert database.read_bytes() == before
    assert (output / "goalkeeper_highlights.mp4").read_bytes() == b"untouched"
    with ZipFile(result["archive"]) as archive:
        assert "report.json" in archive.namelist()
        assert any(p.endswith("_original.png") for p in archive.namelist())
        assert any("processor/" in p for p in archive.namelist())
        assert not any(p.endswith(".mp4") for p in archive.namelist())


def test_generator_uses_same_images_and_can_disable_constraint(monkeypatch):
    from goalkeeper_highlights import qwen_review

    monkeypatch.setattr(qwen_review, "build_schema_tokenizer_data", lambda tokenizer: object())
    monkeypatch.setattr(qwen_review, "schema_prefix", lambda *args: lambda *a: [1, 2])
    seen, passed, hooks = [], [], []
    class Processor:
        tokenizer = SimpleNamespace(decode=lambda *a, **k: "answer")
        def apply_chat_template(self, messages, **kwargs):
            seen.append(messages[0]["content"][-1]["text"])
            return "text"
        def __call__(self, **kwargs):
            return {"input_ids": torch.tensor([[1, 2]]),
                    "pixel_values": torch.tensor([[3.]]), "image_grid_thw": torch.tensor([[1, 1, 1]])}
        def batch_decode(self, *args, **kwargs): return ["answer"]
    class Model:
        def generate(self, **kwargs):
            passed.append("prefix_allowed_tokens_fn" in kwargs)
            return torch.tensor([[1, 2, 4]])
    generator = qwen_review.ReviewGenerator(Processor(), Model(), "cpu", {"record_frame_hashes": True})
    images = [Image.new("RGB", (4, 4), "blue")]
    _, first = generator.generate(images, prompt="neutral", constrain=True,
                                  input_audit=lambda value: hooks.append(value["pixel_values"].item()))
    _, second = generator.generate(images, prompt="neutral", constrain=False)
    assert seen == ["neutral", "neutral"]
    assert passed == [True, False]
    assert first["frame_sha256"] == second["frame_sha256"]
    assert hooks == [3.]
    assert second["structured_output"] == "disabled"
