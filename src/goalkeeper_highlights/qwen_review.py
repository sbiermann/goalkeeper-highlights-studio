"""Constrained, bounded Qwen generation; no semantic decisions happen here."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Any, Callable

import torch

EVIDENCE_VALUES = ("visible_contact", "visible_corner", "visible_no_contact", "unknown")
CONTACT_CATEGORIES = ("save", "catch", "punch", "clearance", "pass", "goal_kick", "throw", "dribble")
CATEGORIES = (*CONTACT_CATEGORIES, "corner_kick", "none", "unknown")
FIELDS = ("evidence", "category", "evidence_frames", "confidence", "quality_score", "description")


def review_schema(frame_count: int) -> dict[str, Any]:
    """The actual frame count is part of the output contract."""
    return {
        "type": "object",
        "properties": {
            "evidence": {"type": "string", "enum": list(EVIDENCE_VALUES)},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "evidence_frames": {"type": "array", "items": {"type": "integer", "enum": list(range(1, frame_count + 1))},
                                "maxItems": frame_count, "uniqueItems": True},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "quality_score": {"type": "number", "minimum": 0, "maximum": 1},
            "description": {"type": "string", "maxLength": 160},
        },
        "required": list(FIELDS), "additionalProperties": False,
    }


def retry_reason(data: dict[str, Any]) -> str:
    errors = set(data.get("validation_errors", []))
    if "generation_loop" in errors:
        return "generation_loop"
    if "invalid_json" in errors or "invalid_schema" in errors:
        return "invalid_json"
    if errors & {"invalid_frame_references", "missing_frame_references"}:
        return "frame_references"
    if errors:
        return "invalid_evidence"
    if data.get("evidence") == "unknown":
        return "uncertain_evidence"
    return "verify_evidence"


def review_prompt(frame_count: int, reason: str | None = None) -> str:
    corrections = {
        "generation_loop": "The previous response repeated tokens. Write one short JSON object and stop.",
        "invalid_json": "The previous output did not match the JSON contract. Output one object with exactly six keys.",
        "frame_references": "The previous image references were invalid. Use only FRAME numbers shown here, never timestamps.",
        "invalid_evidence": "The previous fields contradicted the contract. Choose exactly ONE evidence string and its matching category.",
        "uncertain_evidence": "Inspect the new frames independently. If contact or restart is not directly visible, choose unknown.",
        "verify_evidence": "Independently verify the visible evidence in these frames; do not assume the previous result was correct.",
    }
    prefix = corrections.get(reason, "") + "\n" if reason else ""
    return prefix + (
        f"Review {frame_count} chronological football images labeled FRAME 1 to FRAME {frame_count}. "
        "Yellow box = tracked goalkeeper hypothesis; green circle = detected ball hypothesis; right panel = detail of the same frame. "
        "Tracking can be wrong. Proximity, posture, or a ball passing nearby is NOT contact. "
        "Choose ONE evidence value: visible_contact (directly visible goalkeeper-ball contact), "
        "visible_corner (visible corner restart toward this keeper's goal), "
        "visible_no_contact (clear evidence the keeper did not touch the ball), or unknown (not enough evidence). "
        "No contact does not imply the play is irrelevant; dangerous shots, goals and active missed saves are reviewed separately. "
        "For visible_contact choose category save, catch, punch, clearance, pass, goal_kick, throw, or dribble. "
        "For visible_corner choose corner_kick; for visible_no_contact choose none; for unknown choose unknown. "
        f"evidence_frames is an array of distinct integers 1 through {frame_count}, NOT times or video frame offsets; "
        "cite the frames that show the evidence, or [] for unknown. "
        "Confidence and quality_score are numbers from 0 to 1. Description is a short visible observation. "
        "Return exactly one JSON object with the following shape, not Markdown, not booleans or nested objects for evidence. "
        'Example of an uncertain observation: {"evidence":"unknown","category":"unknown","evidence_frames":[],'
        '"confidence":0.0,"quality_score":0.0,"description":"Contact not visible."}'
    )


def generated_loop(tokens: list[int], tail: str) -> bool:
    # Ignore the input prompt and ordinary repeated JSON separators.
    if re.search(r"([^\w\s])\1{15,}", tail):
        return True
    for width in range(1, min(8, len(tokens) // 5) + 1):
        repeat = max(5, (12 + width - 1) // width)
        if len(tokens) >= width * repeat and tokens[-width * repeat:] == tokens[-width:] * repeat:
            return True
    return False


class GenerationLoopStopper:
    """Hugging Face stopping criterion for the single generated sequence."""

    def __init__(self, tokenizer: Any, prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.triggered = False

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> torch.Tensor:
        tokens = input_ids[0, self.prompt_length:].tolist()
        tail = self.tokenizer.decode(tokens[-64:], skip_special_tokens=True)
        self.triggered = generated_loop(tokens, tail)
        return torch.tensor([self.triggered], dtype=torch.bool, device=input_ids.device)


def build_schema_tokenizer_data(tokenizer: Any) -> Any:
    """Adapt the public LMFE core to either Transformers 4 or 5 tokenizers.

    The upstream Transformers integration imports a tokenizer class from a
    module removed in Transformers 5.27; avoid that adapter entirely.
    """
    from lmformatenforcer import TokenEnforcerTokenizerData

    vocab = sorted(set(tokenizer.get_vocab().values()))
    special = set(tokenizer.all_special_ids)
    regular_ids = [token_id for token_id in vocab if token_id not in special]
    anchor = tokenizer.encode("0", add_special_tokens=False)
    if not anchor or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer lacks a usable anchor or EOS token")

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False).rstrip("\ufffd")

    anchor_text = decode(anchor)
    if not anchor_text:
        raise ValueError("Tokenizer anchor is empty")
    regular_tokens = []
    for offset in range(0, len(regular_ids), 2048):
        batch = regular_ids[offset:offset+2048]
        singles = tokenizer.batch_decode([[n] for n in batch], clean_up_tokenization_spaces=False)
        with_anchor = tokenizer.batch_decode([anchor + [n] for n in batch], clean_up_tokenization_spaces=False)
        for token_id, alone, joined in zip(batch, singles, with_anchor):
            if not joined.startswith(anchor_text):
                continue
            piece = joined[len(anchor_text):]
            if piece:
                regular_tokens.append((token_id, piece, len(piece) > len(alone)))
    return TokenEnforcerTokenizerData(regular_tokens, decode, tokenizer.eos_token_id,
                                       use_bitmask=False, vocab_size=max(vocab) + 1)


def schema_prefix(tokenizer_data: Any, frame_count: int, schema: dict[str, Any] | None = None) -> Any:
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer

    enforcer = TokenEnforcer(tokenizer_data, JsonSchemaParser(review_schema(frame_count) if schema is None else schema))

    def prefix(batch_id: int, input_ids: Any) -> list[int]:
        return enforcer.get_allowed_tokens(input_ids.tolist()).allowed_tokens

    return prefix


class ConstraintError(RuntimeError):
    """Only errors from the JSON grammar may fall back to prompt-only output."""


def budgeted_images(images: list[Any], budget: int, patch: int, merge: int) -> list[Any]:
    """Prepare a deterministic, aspect-preserving model grid near the token budget.

    The native images remain untouched. Qwen's spatial merge requires both
    dimensions to be multiples of patch*merge. Never rely on processor kwargs
    alone: some Transformers releases ignore nested resize settings.
    """
    from PIL import Image

    if not 16 <= budget <= 1024 or min(patch, merge) <= 0:
        raise ValueError("Invalid audit image-token budget or patch geometry")
    factor = patch * merge
    prepared = []
    for image in images:
        w, h = image.size
        # Round the ideal aspect-preserving grid down, then fill the longer
        # axis without exceeding budget. Very thin crops remain at least 1 cell.
        gw = min(budget, max(1, int(math.sqrt(budget * w / h))))
        gh = min(budget // gw, max(1, round(gw * h / w)))
        gw = min(budget // gh, max(gw, round(gh * w / h)))
        size = (gw * factor, gh * factor)
        if gw * gh < .80 * budget:
            # For small integer grids, choose the aspect-closest sufficiently
            # dense alternative instead of silently underusing the budget.
            options = [(x, budget // x) for x in range(1, budget + 1)
                       if x * (budget // x) >= .80 * budget]
            gw, gh = min(options, key=lambda pair: abs(math.log((pair[0]/pair[1])/(w/h))))
            size = (gw * factor, gh * factor)
        prepared.append(image.resize(size, Image.Resampling.BICUBIC))
    return prepared


def process_budgeted_images(processor: Any, text: str, images: list[Any], budget: int) -> tuple[Any, list[list[int]]]:
    image_processor = processor.image_processor
    patch, merge = int(image_processor.patch_size), int(image_processor.merge_size)
    prepared = budgeted_images(images, budget, patch, merge)
    expected = [[1, im.height // patch, im.width // patch] for im in prepared]
    # The explicitly sized pixels are the input, not a min/max hint. Also set
    # the instance default for versions that ignore images_kwargs. Restore it
    # even if preprocessing fails, so ordinary production calls are unchanged.
    missing = object()
    original = getattr(image_processor, "do_resize", missing)
    try:
        image_processor.do_resize = False
        inputs = processor(text=[text], images=prepared, padding=True, return_tensors="pt",
                           images_kwargs={"do_resize": False})
    finally:
        if original is missing:
            del image_processor.do_resize
        else:
            image_processor.do_resize = original
    grid = inputs["image_grid_thw"].tolist()
    if grid != expected:
        raise ValueError(f"Processor ignored prepared visual grid: expected {expected}, got {grid}")
    return inputs, [list(im.size) for im in prepared]


class ReviewGenerator:
    """Caches tokenizer vocabulary, but creates a fresh JSON parser per request."""

    def __init__(self, processor: Any, model: Any, device: Any, cfg: dict[str, Any]) -> None:
        self.processor, self.model, self.device, self.cfg = processor, model, device, cfg
        self.tokenizer_data = None
        self.constraint_error = None
        self.structured_requested = bool(cfg.get("structured_output", True))
        if self.structured_requested:
            try:
                self.tokenizer_data = build_schema_tokenizer_data(processor.tokenizer)
            except Exception as exc:
                self.constraint_error = f"{type(exc).__name__}: {exc}"
                logging.getLogger(__name__).warning("Qwen JSON constraint unavailable: %s", self.constraint_error)

    def generate(self, images: list[Any], reason: str | None = None, *,
                 prompt: str | None = None, constrain: bool | None = None,
                 input_audit: Callable[[dict[str, Any]], Any] | None = None,
                 image_token_budget: int | None = None,
                 schema: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        from transformers import StoppingCriteriaList

        content = []
        for index, image in enumerate(images, 1):
            content.extend([{"type": "text", "text": f"FRAME {index}:"}, {"type": "image", "image": image}])
        content.append({"type": "text", "text": review_prompt(len(images), reason) if prompt is None else prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prepared_sizes = None
        if image_token_budget is not None:
            inputs, prepared_sizes = process_budgeted_images(self.processor, text, images, image_token_budget)
        else:
            inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        audit = input_audit(inputs) if input_audit is not None else None
        inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]
        stopper = GenerationLoopStopper(self.processor.tokenizer, prompt_length)
        limit = max(64, min(512, int(self.cfg.get("max_new_tokens", 220))))
        kwargs: dict[str, Any] = {"max_new_tokens": limit, "do_sample": False,
                                  "stopping_criteria": StoppingCriteriaList([stopper])}
        structured = self.structured_requested if constrain is None else constrain
        constraint = "disabled" if not structured else "unavailable"
        error = self.constraint_error if structured else None
        if structured and self.tokenizer_data is not None:
            try:
                prefix = (schema_prefix(self.tokenizer_data, len(images)) if schema is None
                          else schema_prefix(self.tokenizer_data, len(images), schema))

                def guarded_prefix(batch_id: int, input_ids: Any) -> list[int]:
                    try:
                        allowed = prefix(batch_id, input_ids)
                        if not allowed:
                            raise ValueError("JSON grammar returned no legal tokens")
                        return allowed
                    except Exception as exc:
                        raise ConstraintError(str(exc)) from exc

                kwargs["prefix_allowed_tokens_fn"] = guarded_prefix
                constraint = "json_schema"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                logging.getLogger(__name__).warning("Qwen JSON constraint unavailable: %s", error)
        with torch.inference_mode():
            try:
                generated = self.model.generate(**inputs, **kwargs)
            except ConstraintError as exc:
                error = f"{type(exc).__name__}: {exc}"
                logging.getLogger(__name__).warning("Qwen JSON constraint failed; retrying prompt-only: %s", error)
                constraint = "fallback_prompt"
                kwargs.pop("prefix_allowed_tokens_fn", None)
                stopper.triggered = False
                generated = self.model.generate(**inputs, **kwargs)
        suffix = generated[:, prompt_length:]
        raw = self.processor.batch_decode(suffix, skip_special_tokens=True)[0]
        loop = stopper.triggered or generated_loop(suffix[0].tolist(), raw)
        metadata = {"structured_output": constraint, "constraint_error": error,
                    "generated_tokens": int(suffix.shape[1]), "loop_stopped": loop,
                    "token_limit_reached": int(suffix.shape[1]) >= limit,
                    "retry_reason": reason, "frame_count": len(images),
                    "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None}
        if input_audit is not None:
            metadata["processor_audit"] = audit
        if image_token_budget is not None:
            metadata["requested_image_tokens"] = image_token_budget
            metadata["prepared_image_sizes"] = prepared_sizes
        if self.cfg.get("record_frame_hashes", False):
            digest = hashlib.sha256()
            for image in images:
                digest.update(str((image.mode, image.size)).encode())
                digest.update(image.tobytes())
            metadata["frame_sha256"] = digest.hexdigest()
        return raw, metadata


def parse_review_object(raw: str) -> dict[str, Any]:
    """Accept only a single JSON object, not an arbitrary embedded substring."""
    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = value
        return result

    # Permit a single fenced object in the unconstrained compatibility path.
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S)
    if fenced:
        text = fenced.group(1)
    data = json.loads(text, object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError("review must be a JSON object")
    return data
