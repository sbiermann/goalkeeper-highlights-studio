from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest
import torch

from goalkeeper_highlights import classification, qwen_compare
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.qwen_review import (
    GenerationLoopStopper, build_schema_tokenizer_data, generated_loop, retry_reason,
    review_prompt, review_schema, schema_prefix,
)
from goalkeeper_highlights.store import AnalysisStore


def response(**overrides):
    data = {"evidence": "visible_contact", "category": "save", "evidence_frames": [1, 2],
            "confidence": .9, "quality_score": .8, "description": "Ball touches gloves."}
    return json.dumps({**data, **overrides})


def decode(raw, **generation):
    return classification.decode_review_response(raw, 8, generation)


def test_single_enum_derives_booleans_only_after_validation():
    result = decode(response())
    assert result["goalkeeper_contact"] is True
    assert result["defending_corner"] is False
    assert not result["validation_errors"]
    result = decode(response(evidence="visible_corner", category="corner_kick"))
    assert result["defending_corner"] is True
    assert result["goalkeeper_contact"] is None
    result = decode(response(evidence="visible_no_contact", category="none"))
    assert result["goalkeeper_contact"] is False


@pytest.mark.parametrize("overrides,error", [
    ({"evidence": {"visible_no_contact": True, "unknown": True}}, "invalid_evidence"),
    ({"evidence_frames": [1708, 1702]}, "invalid_frame_references"),
    ({"evidence_frames": [1980, 284]}, "invalid_frame_references"),
    ({"evidence_frames": [True]}, "invalid_frame_references"),
    ({"evidence_frames": [1, 1]}, "invalid_frame_references"),
    ({"evidence_frames": []}, "missing_frame_references"),
    ({"category": "corner_kick"}, "category_contradiction"),
    ({"goalkeeper_contact": False}, "invalid_schema"),
    ({"confidence": 1.5}, "invalid_confidence"),
    ({"quality_score": float("nan")}, "invalid_quality_score"),
    ({"description": None}, "invalid_description"),
])
def test_bad_schema_never_becomes_positive_or_negative_evidence(overrides, error):
    data = decode(response(**overrides))
    assert data["evidence"] == "unknown"
    assert data["goalkeeper_contact"] is None
    assert error in data["validation_errors"]


def test_bad_json_duplicate_keys_and_loop():
    assert decode("!" * 200)["validation_errors"] == ["invalid_json"]
    assert decode(response(), loop_stopped=True)["validation_errors"] == ["generation_loop"]
    assert decode(response().replace('"category":', '"category":"none","category":'))["validation_errors"] == ["invalid_json"]
    assert decode("prefix " + response())["validation_errors"] == ["invalid_json"]


def test_generation_loop_only_checks_generated_suffix():
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "!" * len(ids) if ids and ids[0] == 9 else "valid")
    stopper = GenerationLoopStopper(tokenizer, 32)
    assert not stopper(torch.tensor([[9] * 32 + [1, 2, 3]]), None).item()
    assert stopper(torch.tensor([[1] * 32 + [9] * 16]), None).item()
    assert generated_loop([1, 2] * 7, "repeated")
    assert not generated_loop(list(range(20)), "valid JSON")


def test_retry_prompt_addresses_actual_failure_and_frame_count():
    data = decode(response(evidence_frames=[1708, 1702]))
    reason = retry_reason(data)
    assert reason == "frame_references"
    prompt = review_prompt(4, reason)
    assert "FRAME 1 to FRAME 4" in prompt
    assert "previous image references were invalid" in prompt
    assert "1708" not in prompt
    assert "exactly six keys" in review_prompt(4, "invalid_json")


def test_conflicting_valid_passes_with_different_confidence_are_unknown():
    first = decode(response(confidence=.95))
    retry = decode(response(evidence="visible_no_contact", category="none", confidence=.6))
    result, chosen = classification.choose_review(first, retry)
    assert chosen and result["evidence"] == "unknown"
    assert result["validation_errors"] == ["conflicting_passes"]
    invalid = decode("!!!!!!!!")
    result, chosen = classification.choose_review(first, invalid)
    assert result == first and not chosen
    result, chosen = classification.choose_review(invalid, retry)
    assert result == retry and chosen


def test_actual_schema_and_token_enforcer_with_transformers_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast

    vocab = {char: i for i, char in enumerate(sorted(set("".join(chr(i) for i in range(32, 127)) + "Ġ")))}
    vocab.update({"<eos>": len(vocab), "<unk>": len(vocab)+1})
    base = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    base.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    base.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, eos_token="<eos>", unk_token="<unk>")
    prefix = schema_prefix(build_schema_tokenizer_data(tokenizer), 8)
    ids = tokenizer.encode("prompt", add_special_tokens=False)
    raw = response()
    first = prefix(0, torch.tensor(ids))
    assert tokenizer.encode("!", add_special_tokens=False)[0] not in first
    for token in tokenizer.encode(raw, add_special_tokens=False):
        assert token in prefix(0, torch.tensor(ids))
        ids.append(token)
    assert tokenizer.eos_token_id in prefix(0, torch.tensor(ids))
    assert review_schema(3)["properties"]["evidence_frames"]["items"]["enum"] == [1, 2, 3]


@pytest.mark.parametrize("precision,dtype", [("4bit", torch.float16), ("fp16", torch.float16), ("bf16", torch.bfloat16)])
def test_exact_precision_selects_dtype_and_does_not_fallback(monkeypatch, precision, dtype):
    calls = []
    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            calls.append(kwargs)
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
    monkeypatch.setattr(classification, "_package_version", lambda name: "5.27.1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")
    _, _, _, report = classification.load_qwen({"model": "test", "precision": precision})
    assert report["effective_mode"] == "cuda_" + precision
    assert len(calls) == 1
    assert calls[0]["torch_dtype"] == dtype
    assert ("quantization_config" in calls[0]) == (precision == "4bit")


def test_explicit_cuda_mode_without_cuda_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(classification.QwenLoadError) as error:
        classification.load_qwen({"model": "test", "precision": "bf16"})
    assert len(error.value.report["attempts"]) == 1
    assert error.value.report["attempts"][0]["mode"] == "cuda_bf16"


def test_precision_comparison_replays_same_snapshot_without_mutating_results(tmp_path, monkeypatch):
    output = tmp_path / "out"
    output.mkdir()
    manifest = SimpleNamespace(as_dict=lambda: {"source": "example"}, total_duration_seconds=100., files=[])
    (output / "source_manifest.json").write_text(json.dumps(manifest.as_dict()))
    store = AnalysisStore(output / "analysis.sqlite3")
    snapshot = [Candidate(0., 10., 5., .2, 1, candidate_id="test").as_dict()]
    store.set_state("preclassification_candidates", snapshot)
    store.set_state("detection_complete", True)
    store.close()
    original = output / "goalkeeper_highlights.mp4"
    original.write_bytes(b"untouched")
    monkeypatch.setattr(qwen_compare, "prepare_source_timeline", lambda *args: manifest)
    calls = []
    def classify(video, candidates, cfg, **kwargs):
        assert candidates[0].accepted
        mode = cfg["qwen"]["precision"]
        calls.append(mode)
        candidates[0].accepted = False
        candidates[0].score_breakdown["visual_first_generation"] = {"frame_sha256": "same"}
        return {"qwen_status": "completed", "qwen_valid_reviews": 1}

    monkeypatch.setattr(qwen_compare, "classify", classify)
    report = qwen_compare.compare_qwen(tmp_path, output, load_config(None))
    assert calls == ["4bit", "fp16", "bf16"]
    assert report["first_pass_frame_comparison"]["all_three_identical"] == 1
    assert original.read_bytes() == b"untouched"
    assert (output / "analysis/qwen_precision_comparison.json").is_file()
    store = AnalysisStore(output / "analysis.sqlite3")
    try:
        assert store.get_state("preclassification_candidates") == snapshot
    finally:
        store.close()


def test_classification_retries_actual_error_and_preserves_auditable_raw_passes(monkeypatch):
    cfg = load_config(None)
    cfg["qwen"]["enabled"] = True
    c = Candidate(0., 10., 5., .8, 1, event_score=.5, accepted=True)
    calls = []

    class FakeGenerator:
        def __init__(self, *args):
            pass

        def generate(self, images, reason=None):
            calls.append(reason)
            raw = response(evidence_frames=[1980, 284]) if reason is None else response(
                evidence="visible_no_contact", category="none")
            return raw, {"structured_output": "json_schema", "loop_stopped": False}

    monkeypatch.setattr(classification, "load_qwen", lambda config: (
        None, None, "cpu", {"effective_mode": "cpu_fp32"}))
    monkeypatch.setattr(classification, "ReviewGenerator", FakeGenerator)
    monkeypatch.setattr(classification, "extract_frames", lambda *args: [object()] * 8)
    stats = classification.classify(None, [c], cfg)
    assert calls == [None, "frame_references"]
    assert c.score_breakdown["visual_first_evidence"]["validation_errors"] == ["invalid_frame_references"]
    assert "1980" in c.score_breakdown["visual_first_raw"]
    assert c.score_breakdown["visual_retry_evidence"]["evidence"] == "visible_no_contact"
    assert c.score_breakdown["visual_validation_errors"] == []
    assert not c.accepted
    assert stats["qwen_passes"] == 2 and stats["qwen_invalid_passes"] == 1
    assert stats["qwen_valid_reviews"] == stats["qwen_decisive_reviews"] == stats["qwen_decisions_changed"] == 1
