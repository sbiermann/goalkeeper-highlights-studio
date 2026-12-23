from __future__ import annotations

import gc
import logging
import platform
import traceback
from importlib.metadata import PackageNotFoundError, version
import math
import json
import re
import time
from typing import Any
from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import torch
from PIL import Image

from .models import Candidate
from .qwen_review import (CATEGORIES, CONTACT_CATEGORIES, FIELDS, ReviewGenerator,
                          parse_review_object, retry_reason)


def review_timestamps(candidate: Candidate, count: int) -> list[float]:
    """Sample contact densely and reserve context for distinct action phases."""
    count = max(3, count)
    start = candidate.review_start if candidate.review_start is not None else candidate.start
    end = candidate.review_end if candidate.review_end is not None else candidate.end
    center = min(end, max(start, candidate.trigger_time))
    clamp = lambda t: min(end, max(start, float(t)))
    action_start = clamp(candidate.action_start if candidate.action_start is not None else center)
    action_end = clamp(candidate.action_end if candidate.action_end is not None else center)
    values = {start, end, center}
    # Reserve both action boundaries before spending the budget on contact detail.
    priorities = [action_start, action_end, center-.35, center+.35,
                  center-1.0, center+1.0, (action_start+center)/2,
                  (action_end+center)/2]
    for t in priorities:
        if len(values) >= count:
            break
        values.add(clamp(t))
    while len(values) < count:
        ordered = sorted(values)
        gaps = [(right-left, left, right) for left,right in zip(ordered, ordered[1:])]
        if not gaps:
            break
        gap,left,right = max(gaps)
        if gap < .01:
            break
        values.add((left+right)/2)
    return sorted(values)


def extract_frames(video, candidate: Candidate, count: int, keeper_lookup=None, ball_lookup=None, debug_dir=None, *, timestamps: list[float] | None = None,
                   capture_metadata: list[dict[str, Any]] | None = None) -> list[Image.Image]:
    frames: list[Image.Image] = []
    audit = []
    current_path = None
    cap = None
    try:
        for timestamp in (review_timestamps(candidate, count) if timestamps is None else timestamps):
            if hasattr(video, "locate"):
                item, local_timestamp = video.locate(float(timestamp))
                path = item.path
            else:
                path = str(video)
                local_timestamp = float(timestamp)
            if path != current_path:
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(str(path))
                current_path = path
            cap.set(cv2.CAP_PROP_POS_MSEC, local_timestamp * 1000)
            ok, frame = cap.read()
            if ok:
                original = frame.copy() if debug_dir is not None else None
                crop_bounds = None
                ball = ball_lookup(float(timestamp)) if ball_lookup else None
                if ball is not None:
                    bx1, by1, bx2, by2 = map(int, ball)
                    cv2.circle(frame, ((bx1+bx2)//2,(by1+by2)//2), max(8,(bx2-bx1)//2+4), (0,255,0), 2)
                box = keeper_lookup(float(timestamp)) if keeper_lookup else None
                h, w = frame.shape[:2]
                detail = np.zeros((h, w//2, 3), dtype=frame.dtype)
                if box is not None:
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = map(int, box)
                    x1, x2 = max(0, x1), min(w, x2)
                    y1, y2 = max(0, y1), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        pad = max(x2-x1, y2-y1)
                        crop_bounds = (max(0,x1-pad), max(0,y1-pad), min(w,x2+pad), min(h,y2+pad))
                        cx1, cy1, cx2, cy2 = crop_bounds
                        crop = frame[cy1:cy2, cx1:cx2].copy()
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)
                        # Combine overview and detail into one bounded image.
                        scale = min((w//2)/crop.shape[1], h/crop.shape[0])
                        resized = cv2.resize(crop, (max(1,round(crop.shape[1]*scale)), max(1,round(crop.shape[0]*scale))))
                        detail = np.zeros((h,w//2,3), dtype=frame.dtype)
                        dy, dx = (h-resized.shape[0])//2, (w//2-resized.shape[1])//2
                        detail[dy:dy+resized.shape[0],dx:dx+resized.shape[1]] = resized
                if box is None:
                    cv2.putText(detail, 'Keeper unknown', (12, 45), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2)
                frame = np.concatenate((frame, detail), axis=1)
                label = f"FRAME {len(frames)+1}"
                font_scale = max(1.0, h / 420.)
                thickness = max(2, round(font_scale * 2))
                (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.rectangle(frame, (0, 0), (label_width + 24, label_height + baseline + 24), (0, 0, 0), -1)
                cv2.putText(frame, label, (12, label_height + 12), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(image)
                if debug_dir is not None:
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    stem = f"{len(frames):02d}_{timestamp:.3f}"
                    image.save(debug_dir / f"{stem}_input.png")
                    Image.fromarray(cv2.cvtColor(original, cv2.COLOR_BGR2RGB)).save(debug_dir / f"{stem}_original.png")
                if debug_dir is not None or capture_metadata is not None:
                    audit.append({"frame": len(frames), "timestamp": timestamp, "source": str(path),
                                  "local_timestamp": local_timestamp, "decoder_position_ms": cap.get(cv2.CAP_PROP_POS_MSEC),
                                  "decoder_frame_index": cap.get(cv2.CAP_PROP_POS_FRAMES) - 1,
                                  "trigger_offset": timestamp - candidate.trigger_time,
                                  "keeper_box": list(map(float, box)) if box is not None else None,
                                  "ball_box": list(map(float, ball)) if ball is not None else None,
                                  "crop_bounds": crop_bounds, "input_size": list(image.size),
                                  "input": f"{stem}_input.png" if debug_dir is not None else None,
                                  "original": f"{stem}_original.png" if debug_dir is not None else None})
            elif debug_dir is not None or capture_metadata is not None:
                audit.append({"timestamp": timestamp, "source": str(path), "local_timestamp": local_timestamp, "read_failed": True})
    finally:
        if cap is not None:
            cap.release()
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        (debug_dir / "frames.json").write_text(json.dumps({"candidate_id": candidate.candidate_id,
            "trigger": candidate.trigger_time, "action_start": candidate.action_start, "action_end": candidate.action_end,
            "review_start": candidate.review_start, "review_end": candidate.review_end, "frames": audit}, indent=2), encoding="utf-8")
    if capture_metadata is not None:
        capture_metadata.extend(audit)
    return frames


def parse_json(text: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("Qwen returned no JSON object")
    return json.loads(match.group(0))


def _combine_quality(heuristic: float, qwen_confidence: float, contact: bool) -> float:
    semantic = qwen_confidence if contact else (1.0 - qwen_confidence)
    return max(0.0, min(1.0, 0.45 * heuristic + 0.55 * semantic))


def needs_visual_review(candidate: Candidate, config: dict) -> bool:
    """Route uncertain evidence, never recording identifiers, to visual review."""
    cfg = config.get("qwen", {}).get("routing", {})
    if candidate.category == "defending_corner_proposal" and not candidate.continuation_absorbed:
        return True
    if candidate.continuation_absorbed:
        return False
    if cfg.get('review_borderline_rejections', True) and not candidate.accepted and candidate.rejection_reason in {'insufficient_recovery_interaction_score', 'event_score_below_category_threshold', 'insufficient_interaction_dynamics'}:
        return (candidate.identity_confidence >= .6 and candidate.ball_confidence >= .25 and candidate.contact_frames >= 2 and (candidate.score_breakdown.get('localization_evidence_frames', 0) >= 2 or max(candidate.departure_speed, candidate.direction_change, candidate.possession_duration, candidate.keeper_motion) >= .15))
    if not cfg.get("review_uncertain_events", False):
        return False
    if candidate.recovery_candidate:
        return candidate.event_score >= float(cfg.get("review_recovery_min_score", 0.25))
    return (
        candidate.category == "sweep_or_one_on_one"
        and candidate.possession_duration < 0.5
        and candidate.departure_speed < 0.15
        and candidate.direction_change < 0.15
    )


def parse_visual_evidence(data: dict) -> tuple[bool, bool]:
    # JSON strings such as "false" must never count as positive evidence.
    contact = data.get("goalkeeper_contact") is True
    corner = (
        data.get("category") == "corner_kick"
        and data.get("defending_corner") is True
    )
    return contact, corner


def calculate_routing(candidate: Candidate, config: dict) -> None:
    cfg = config.get("qwen", {}).get("routing", {})
    if needs_visual_review(candidate, config):
        candidate.routing_category = "MEDIUM"
        candidate.routing_score = candidate.event_score
        candidate.routing_reason = "uncertain_event_visual_review"
        return
    if not cfg.get("enabled", True):
        candidate.routing_category = "MEDIUM"
        candidate.routing_score = candidate.event_score
        return

    # Use available features from EventEngine
    # event_score is already a weighted combination of proximity, approach, departure, motion, etc.
    score = candidate.event_score
    
    # Heuristic adjustments
    reasons = []
    
    # Possession bonus for potential catches/distribution
    if candidate.possession_duration > 0.8:
        score += 0.05
        reasons.append("possession")
    
    # Dynamic signal
    if candidate.approach_speed > 0.6 or candidate.direction_change > 0.4:
        score += 0.08
        reasons.append("dynamics")
        
    # Spatial penalty: if too far from goal (if coordinates were available and used here)
    # But event_score already includes proximity.
    
    # Recovery candidates should generally be MEDIUM unless very weak
    if candidate.recovery_candidate and cfg.get("recovery_force_medium", True):
        if score > cfg.get("low_threshold", 0.15):
             candidate.routing_category = "MEDIUM"
             candidate.routing_score = score
             candidate.routing_reason = "recovery_force_medium"
             return

    candidate.routing_score = max(0.0, min(1.0, score))
    
    if candidate.routing_score >= cfg.get("high_threshold", 0.85) and candidate.accepted and tracking_corroborates(candidate):
        candidate.routing_category = "HIGH"
    elif candidate.routing_score <= cfg.get("low_threshold", 0.15):
        candidate.routing_category = "LOW"
    else:
        candidate.routing_category = "MEDIUM"
    
    if candidate.routing_category == "MEDIUM" and candidate.routing_score >= cfg.get("high_threshold", 0.85):
        reasons.append("high_requires_tracking_evidence" if candidate.accepted else "high_requires_accepted_candidate")
    candidate.routing_reason = ",".join(reasons)


def should_retry_qwen(*, confidence: float, contact: bool, parse_failed: bool, candidate: Candidate, config: dict) -> bool:
    routing = config.get("qwen", {}).get("routing", {})
    if not routing.get("retry_enabled", True) or candidate.qwen_retry_count > 0:
        return False
    if parse_failed:
        return True
    low = float(routing.get("retry_min_confidence", 0.40))
    high = float(routing.get("retry_max_confidence", 0.70))
    if low <= confidence <= high:
        return True
    if candidate.recovery_candidate and not contact and confidence >= float(routing.get("recovery_retry_min_confidence", 0.30)):
        return True
    if candidate.contact_frames <= 1 and candidate.keeper_motion >= float(routing.get("short_action_motion_threshold", 0.30)):
        return True
    return False


class QwenLoadError(RuntimeError):
    """Visual review was requested but no compatible model could be loaded."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        last = report["attempts"][-1]
        super().__init__(f"Qwen model load failed ({last['mode']}): {last['error_type']}: {last['error']}")


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def load_qwen(cfg: dict[str, Any]) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Use native attention; retry without bitsandbytes if quantized loading fails."""
    cuda = torch.cuda.is_available()
    report: dict[str, Any] = {
        "model": cfg["model"], "platform": platform.platform(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "transformers": _package_version("transformers"),
        "accelerate": _package_version("accelerate"),
        "bitsandbytes": _package_version("bitsandbytes"),
        "kernels": _package_version("kernels"),
        "attempts": [],
    }
    requested = str(cfg.get("precision", "auto"))
    if requested not in {"auto", "4bit", "fp16", "bf16"}:
        raise ValueError(f"Unknown Qwen precision: {requested}")
    report["requested_precision"] = requested
    if requested != "auto":
        modes = ["cuda_" + requested]
    else:
        modes = (["cuda_bf16", "cuda_4bit", "cuda_fp16"] if cfg.get("use_4bit", True) else ["cuda_bf16", "cuda_fp16"]) if cuda else ["cpu_fp32"]
    for mode in modes:
        attempt: dict[str, Any] = {"mode": mode, "attention": "eager"}
        report["attempts"].append(attempt)
        model = processor = None
        started = time.perf_counter()
        try:
            if mode.startswith("cuda_") and not cuda:
                raise RuntimeError(f"Requested {mode} requires CUDA")
            if mode == "cuda_bf16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA device does not support BF16")
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            dtype = torch.bfloat16 if mode == "cuda_bf16" else torch.float16 if cuda else torch.float32
            kwargs: dict[str, Any] = {
                "device_map": {"": 0} if cuda else {"": "cpu"},
                "low_cpu_mem_usage": True,
                "torch_dtype": dtype,
                "attn_implementation": "eager",
            }
            # Transformers 5 exposes the optional Hub-kernel switch. Older
            # supported releases need not understand this keyword.
            if report["transformers"].split(".")[0].isdigit() and int(report["transformers"].split(".")[0]) >= 5:
                kwargs["use_kernels"] = False
                attempt["use_kernels"] = False
            if mode == "cuda_4bit":
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            processor = AutoProcessor.from_pretrained(cfg["model"], min_pixels=256 * 28 * 28,
                max_pixels=int(cfg.get("max_image_tokens", 384)) * 28 * 28)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg["model"], **kwargs)
            model.eval()
            device = next(model.parameters()).device
            attempt.update(status="loaded", seconds=time.perf_counter() - started)
            report.update(status="loaded", effective_mode=mode, device=str(device))
            return processor, model, device, report
        except Exception as exc:
            attempt.update(status="failed", seconds=time.perf_counter() - started,
                           error_type=type(exc).__name__, error=str(exc),
                           traceback=traceback.format_exc())
            logging.getLogger(__name__).warning("Qwen load %s failed: %s: %s", mode, type(exc).__name__, exc)
        # Release failed model/exception references before allocating again.
        model = processor = None
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    report["status"] = "failed"
    raise QwenLoadError(report)


def classify(video, candidates: list[Candidate], config: dict, keeper_lookup=None, progress_callback=None, ball_lookup=None, debug_dir=None) -> dict[str, Any]:
    cfg = config["qwen"]
    if not cfg["enabled"]:
        heuristic_started = time.perf_counter()
        for candidate in candidates:
            calculate_routing(candidate, config)
            if not candidate.category or candidate.category == "unclassified":
                candidate.category = "heuristic"
            if not candidate.description:
                candidate.description = "Mehrfach bestätigte Ballnähe zum re-identifizierten Torwart."
            candidate.quality_score = max(candidate.quality_score, candidate.heuristic_score)
        return {"heuristic_seconds": time.perf_counter() - heuristic_started, "qwen_first_pass_seconds": 0.0, "qwen_second_pass_seconds": 0.0, "qwen_status": "disabled"}

    keep_all = bool(cfg.get("keep_all_candidates", False))

    routing_cfg = cfg.get("routing", {})
    routing_enabled = bool(routing_cfg.get("enabled", True))

    stats: dict[str, Any] = {"heuristic_seconds": 0.0, "qwen_first_pass_seconds": 0.0, "qwen_second_pass_seconds": 0.0, "qwen_status": "not_needed", "qwen_review_errors": 0, "qwen_reviews_completed": 0}
    model_loaded = False
    processor = None
    model = None
    device = None
    generator = None

    seen_responses = set()
    cleanup_interval = max(1, int(cfg.get('cleanup_interval', 8)))
    reviewed = 0
    stats.update(qwen_cleanup_calls=0, qwen_cleanup_seconds=0.0, qwen_frame_extraction_seconds=0.0,
                 qwen_valid_reviews=0, qwen_decisive_reviews=0, qwen_invalid_reviews=0,
                 qwen_decisions_changed=0, qwen_generation_loops=0, qwen_generation_modes={},
                 qwen_passes=0, qwen_invalid_passes=0, qwen_validation_error_counts={}, qwen_token_limit_hits=0)
    for index, candidate in enumerate(candidates, 1):
        if candidate.continuation_absorbed:
            continue
        if not candidate.accepted and not keep_all and not needs_visual_review(candidate, config):
            continue
        
        # Calculate routing
        routing_started = time.perf_counter()
        calculate_routing(candidate, config)
        stats["heuristic_seconds"] = float(stats["heuristic_seconds"]) + (time.perf_counter() - routing_started)
        
        if routing_enabled:
            if candidate.routing_category == "HIGH":
                candidate.accepted = True
                if not candidate.category or candidate.category == "unclassified":
                    candidate.category = "heuristic_high"
                if not candidate.description:
                    candidate.description = "Starke Torwartaktion direkt heuristisch akzeptiert."
                candidate.quality_score = max(candidate.quality_score, candidate.routing_score)
                if bool(config.get("runtime", {}).get("verbose_console", False)):
                    print(f"Candidate {index} HIGH: Directly accepted (score={candidate.routing_score:.2f})")
                continue
            elif candidate.routing_category == "LOW":
                candidate.accepted = False
                candidate.rejection_reason = "heuristic_low_score"
                if bool(config.get("runtime", {}).get("verbose_console", False)):
                    print(f"Candidate {index} LOW: Directly rejected (score={candidate.routing_score:.2f})")
                continue
            # MEDIUM continues to Qwen

        if not model_loaded:
            if progress_callback:
                progress_callback(index, len(candidates), "lade Qwen-Modell")
            processor, model, device, load_report = load_qwen(cfg)
            stats.update(qwen_status="loaded", qwen_load=load_report,
                         qwen_effective_mode=load_report["effective_mode"])
            generator = ReviewGenerator(processor, model, device, cfg)
            model_loaded = True

        if bool(config.get("runtime", {}).get("verbose_console", False)):
            print(f"Qwen {index}/{len(candidates)} at {candidate.trigger_time:.1f}s (category={candidate.routing_category})")
        if progress_callback:
            progress_callback(index, len(candidates), "visual review")
        try:
            candidate.qwen_first_pass_called = True
            first_pass_started = time.perf_counter()
            reviewed += 1
            extraction_started = time.perf_counter()
            images = extract_frames(video, candidate, min(int(cfg["frames_per_candidate"]), int(cfg.get("max_review_frames", 8))), keeper_lookup, ball_lookup, Path(debug_dir)/f"{index:03d}"/"first" if debug_dir else None)
            stats['qwen_frame_extraction_seconds'] += time.perf_counter() - extraction_started
            candidate.score_breakdown['visual_first_frame_count'] = len(images)
            if len(images) < 3:
                raise RuntimeError("Zu wenige Frames aus dem Kandidatenclip gelesen")
            raw, generation = generator.generate(images)
            data = decode_review_response(raw, len(images), generation)
            record_review_pass(candidate, "first", raw, data, generation, stats)
            contact, corner = parse_visual_evidence(data)
            qwen_confidence = data["confidence"]
            candidate.qwen_first_pass_seconds = time.perf_counter() - first_pass_started
            stats["qwen_first_pass_seconds"] += candidate.qwen_first_pass_seconds
            del images
            first_pass_contact = contact

            # Check if retry is needed
            retry_cfg = cfg.get("routing", {})
            uncertain = should_retry_qwen(
                confidence=qwen_confidence, contact=contact, parse_failed=bool(data.get('validation_errors')), candidate=candidate, config=config
            )

            if uncertain or (data.get("evidence") == "unknown" and retry_cfg.get("retry_enabled", True) and candidate.qwen_retry_count == 0 and (candidate.recovery_candidate or candidate.accepted)):
                if progress_callback:
                    progress_callback(index, len(candidates), "zweite Prüfung")
                candidate.qwen_retry_count += 1
                candidate.qwen_second_pass_called = True
                second_pass_started = time.perf_counter()
                candidate.qwen_retry_confidence = qwen_confidence
                if bool(config.get("runtime", {}).get("verbose_console", False)):
                    print(f"  Uncertain result (conf={qwen_confidence:.2f}), retrying with more context...")
                
                # Expand context for retry
                review_start = candidate.review_start if candidate.review_start is not None else candidate.start
                review_end = candidate.review_end if candidate.review_end is not None else candidate.end
                lower = candidate.review_source_start if candidate.review_source_start is not None else 0.
                upper = candidate.review_source_end if candidate.review_source_end is not None else getattr(video, "total_duration_seconds", float("inf"))
                retry_candidate = replace(candidate,
                    review_start=max(lower, review_start - float(retry_cfg.get("retry_context_before", 2.0))),
                    review_end=min(upper, review_end + float(retry_cfg.get("retry_context_after", 2.0))))
                
                try:
                    extraction_started = time.perf_counter()
                    retry_images = extract_frames(video, retry_candidate, min(int(retry_cfg.get("retry_frames", 12)), int(cfg.get("max_review_frames", 8))), keeper_lookup, ball_lookup, Path(debug_dir)/f"{index:03d}"/"retry" if debug_dir else None)
                    stats['qwen_frame_extraction_seconds'] += time.perf_counter() - extraction_started
                    candidate.score_breakdown['visual_retry_frame_count'] = len(retry_images)
                    if len(retry_images) >= 3:
                        reason = retry_reason(data)
                        retry_raw, retry_generation = generator.generate(retry_images, reason)
                        retry_data = decode_review_response(retry_raw, len(retry_images), retry_generation)
                        record_review_pass(candidate, "retry", retry_raw, retry_data, retry_generation, stats)
                        candidate.score_breakdown["visual_retry_validation_errors"] = retry_data["validation_errors"]
                        data, selected_retry = choose_review(data, retry_data)
                        if selected_retry:
                            raw = retry_raw
                        contact, corner = parse_visual_evidence(data)
                        qwen_confidence = data["confidence"]
                        candidate.qwen_second_pass_rescued = (not first_pass_contact) and contact
                except Exception as retry_exc:
                    stats["qwen_review_errors"] += 1
                    candidate.score_breakdown["qwen_retry_error"] = traceback.format_exc()
                    logging.getLogger(__name__).warning("Qwen retry failed: %s", retry_exc, exc_info=True)
                finally:
                    candidate.qwen_second_pass_seconds = time.perf_counter() - second_pass_started
                    stats["qwen_second_pass_seconds"] = float(stats["qwen_second_pass_seconds"]) + candidate.qwen_second_pass_seconds
                    # Restore original boundaries for the candidate object, 
                    # but the classification decision is based on the retry.
                    pass  # Retry uses a separate review window; export boundaries are untouched.

            candidate.qwen_raw = raw
            signature = (str(data.get("evidence")), str(data.get("description")), str(data.get("evidence_frames")), qwen_confidence)
            repeated = signature in seen_responses
            seen_responses.add(signature)
            candidate.score_breakdown["visual_repeated_response"] = float(repeated)
            candidate.score_breakdown["visual_validation_errors"] = data.get("validation_errors", [])
            candidate.score_breakdown["visual_selected_evidence"] = data.copy()
            before = (candidate.accepted, candidate.category)
            apply_visual_decision(candidate, data, cfg, repeated=repeated)
            stats["qwen_reviews_completed"] += 1
            if data["validation_errors"]:
                stats["qwen_invalid_reviews"] += 1
            else:
                stats["qwen_valid_reviews"] += 1
                if data["evidence"] != "unknown":
                    stats["qwen_decisive_reviews"] += 1
            stats["qwen_decisions_changed"] += (candidate.accepted, candidate.category) != before
            if progress_callback:
                progress_callback(index, len(candidates), f"review complete ({candidate.qwen_first_pass_seconds:.1f}s)")

        except Exception as exc:
            stats["qwen_review_errors"] += 1
            candidate.score_breakdown["qwen_review_error"] = traceback.format_exc()
            logging.getLogger(__name__).warning("Qwen review failed: %s", exc, exc_info=True)
            if candidate.qwen_first_pass_called and candidate.qwen_first_pass_seconds == 0.0:
                candidate.qwen_first_pass_seconds = time.perf_counter() - first_pass_started
                stats["qwen_first_pass_seconds"] = float(stats["qwen_first_pass_seconds"]) + candidate.qwen_first_pass_seconds
            candidate.description = f"Qwen-Fehler; heuristische Entscheidung bleibt erhalten: {exc}"
            candidate.quality_score = candidate.heuristic_score
            candidate.qwen_raw = str(exc)
        finally:
            # Release references before periodically returning unused allocator blocks.
            images = retry_images = None
            if reviewed % cleanup_interval == 0:
                cleanup_started = time.perf_counter()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                stats["qwen_cleanup_calls"] += 1
                stats["qwen_cleanup_seconds"] += time.perf_counter() - cleanup_started
    if model_loaded:
        generator = model = processor = None
        cleanup_started = time.perf_counter()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stats["qwen_cleanup_calls"] += 1
        stats["qwen_cleanup_seconds"] += time.perf_counter() - cleanup_started
    if model_loaded:
        stats["qwen_status"] = ("review_errors" if stats["qwen_review_errors"] else
                                "no_decisive_evidence" if not stats["qwen_decisive_reviews"] else "completed")
    return stats


def refine_compact_windows(candidates: list[Candidate], clips_cfg: dict) -> None:
    """Remove excess context without cutting the observed action or merged phases."""
    cfg = clips_cfg.get("compact_action_windows", {})
    if not cfg.get("enabled", False):
        return
    for c in candidates:
        c.score_breakdown["compact_window_applied"] = 0.0
        if not c.accepted or c.continuation_absorbed or c.merged_from or c.phase_merge_reason:
            c.score_breakdown["compact_window_reason"] = "not_isolated_or_accepted"
            continue
        if c.recovery_candidate or c.category not in {"catch_or_control", "save_or_deflection", "catch", "save", "diving_save", "punch_clearance", "cross_claim_or_high_catch"}:
            c.score_breakdown["compact_window_reason"] = "unsupported_category"
            continue
        if c.possession_duration >= float(cfg.get("max_possession_seconds", 2.0)):
            c.score_breakdown["compact_window_reason"] = "possession"
            continue
        if not (c.start <= c.action_start <= c.trigger_time <= c.action_end <= c.end):
            continue
        span = c.action_end - c.action_start
        if span <= 0 or span > float(cfg.get("max_action_seconds", 16.0)):
            continue
        if any(c.score_breakdown.get(key, 0) for key in (
            "controlled_release_detected",
            "distribution_unreleased_control_tail_applied",
        )):
            continue
        if c.score_breakdown.get("recovery_continuation_valid", 0) and (c.departure_speed >= 0.35 or c.possession_duration >= 0.5):
            c.score_breakdown["compact_window_reason"] = "corroborated_continuation"
            continue
        c.score_breakdown["compact_window_reason"] = "no_excess_context"
        pre = float(cfg.get("pre_seconds", 3.0))
        post = float(cfg.get("post_seconds", 3.0))
        if cfg.get("adaptive_context_enabled", True):
            pre += min(2.0, max(0.0, c.approach_speed - .35))
            post += min(2.0, max(0.0, c.possession_duration))
        c.score_breakdown["compact_pre_seconds"] = pre
        c.score_breakdown["compact_post_seconds"] = post
        start = max(c.start, c.action_start - pre)
        end = min(c.end, c.action_end + post)
        if end - start >= float(clips_cfg.get("minimum_clip_seconds", 6.0)) and end - start < c.end - c.start:
            c.start, c.end = start, end
            c.clip_boundary_reason = "compact_observed_action"
            c.score_breakdown["compact_window_applied"] = 1.0
            c.score_breakdown["compact_window_reason"] = "trimmed"


def tracking_corroborates(candidate: Candidate) -> bool:
    return (
        candidate.identity_confidence >= .6
        and candidate.ball_confidence >= .25
        and candidate.contact_frames >= 2
        and candidate.min_normalized_distance <= .55
        and (candidate.departure_speed >= .15 or candidate.direction_change >= .15
             or candidate.possession_duration >= .5)
    )


def apply_visual_decision(candidate: Candidate, data: dict, cfg: dict, *, repeated: bool = False) -> None:
    """Only consistent, corroborated visual evidence can change a decision."""
    data = normalize_visual_evidence(data, int(data.get("review_frame_count", cfg.get("max_review_frames", 8))))
    evidence = data["evidence"]
    frames = data["evidence_frames"]
    confidence = data["confidence"]
    reason = "visual_uncertain_preserve"
    corroborated = tracking_corroborates(candidate)
    protected = candidate.rejection_reason in {"implausible_static_long_contact", "irrelevant_outside_box_restart", "unverified_distant_diving_save"}
    if not repeated and evidence != "unknown" and confidence >= float(cfg.get("minimum_confidence", .55)):
        if evidence == "visible_contact" and corroborated and not protected:
            candidate.accepted = True
            candidate.rejection_reason = ""
            reason = "visual_contact_corroborated"
        elif evidence == "visible_corner" and cfg.get("allow_defending_corners", False):
            if candidate.score_breakdown.get("defensive_corner_geometry") == 1.0 and candidate.identity_confidence >= .6 and len(set(frames)) >= 2 and not protected:
                candidate.accepted = True
                candidate.category = "corner_kick"
                candidate.rejection_reason = ""
                reason = "visual_corner_corroborated"
            else:
                reason = "visual_corner_unverified"
        elif evidence == "visible_no_contact" and not corroborated and len(set(frames)) >= 2:
            candidate.accepted = False
            candidate.rejection_reason = "visual_no_contact_weak_tracking"
            reason = candidate.rejection_reason
    candidate.score_breakdown["visual_decision_reason"] = reason


def normalize_visual_evidence(data: dict, frame_count: int) -> dict:
    result = dict(data)
    errors = list(result.get("validation_errors", []))
    allowed = {"visible_contact", "visible_corner", "visible_no_contact", "unknown"}
    evidence = result.get("evidence")
    if isinstance(evidence, dict):
        positive = [key for key in allowed if evidence.get(key) is True]
        evidence = positive[0] if len(positive) == 1 else None
    if not isinstance(evidence, str) or evidence not in allowed:
        errors.append("invalid_evidence")
    frames = result.get("evidence_frames")
    if not isinstance(frames, list) or any(type(n) is not int or not 1 <= n <= frame_count for n in frames):
        errors.append("invalid_frame_references")
        frames = []
    elif evidence != "unknown" and not frames:
        errors.append("missing_frame_references")
    contact, corner = result.get("goalkeeper_contact"), result.get("defending_corner")
    if any(v is not None and type(v) is not bool for v in (contact, corner)):
        errors.append("invalid_boolean")
    category = result.get("category")
    if evidence == "visible_contact" and (contact is not True or category in {"none", "unknown", "corner_kick"} or corner is True):
        errors.append("contact_contradiction")
    if evidence == "visible_no_contact" and (contact is not False or corner is True or category not in {None, "none", "unknown"}):
        errors.append("no_contact_contradiction")
    if evidence == "visible_corner" and (corner is not True or category != "corner_kick"):
        errors.append("corner_contradiction")
    for key in ("confidence", "quality_score"):
        value = result.get(key, result.get("confidence", 0.))
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            errors.append("invalid_" + key)
            value = 0.
        result[key] = float(value)
    if errors or evidence == "unknown":
        evidence, frames = "unknown", []
        result["goalkeeper_contact"] = None
        result["defending_corner"] = None
    result.update(evidence=evidence, evidence_frames=sorted(set(frames)), validation_errors=list(dict.fromkeys(errors)), review_frame_count=frame_count)
    return result


def decode_visual_response(raw: str, frame_count: int) -> dict:
    try:
        return normalize_visual_evidence(parse_json(raw), frame_count)
    except (ValueError, TypeError):
        return normalize_visual_evidence({"evidence": "unknown", "evidence_frames": [], "validation_errors": ["invalid_json"]}, frame_count)

def decode_review_response(raw: str, frame_count: int, generation: dict[str, Any]) -> dict[str, Any]:
    """Strict six-field contract. Derive legacy booleans only from valid evidence."""
    def unknown(*errors: str) -> dict[str, Any]:
        return normalize_visual_evidence({"evidence": "unknown", "evidence_frames": [],
                                          "validation_errors": list(errors)}, frame_count)

    if generation.get("loop_stopped"):
        return unknown("generation_loop")
    try:
        data = parse_review_object(raw)
    except (ValueError, TypeError):
        return unknown("invalid_json")
    if set(data) != set(FIELDS):
        return unknown("invalid_schema")
    evidence, category = data["evidence"], data["category"]
    if not isinstance(evidence, str) or evidence not in {"visible_contact", "visible_corner", "visible_no_contact", "unknown"}:
        return unknown("invalid_evidence")
    if not isinstance(category, str) or category not in CATEGORIES:
        return unknown("invalid_category")
    expected = {"visible_contact": CONTACT_CATEGORIES, "visible_corner": ("corner_kick",),
                "visible_no_contact": ("none",), "unknown": ("unknown",)}
    if category not in expected[evidence]:
        return unknown("category_contradiction")
    if not isinstance(data["description"], str) or len(data["description"]) > 160:
        return unknown("invalid_description")
    frames = data["evidence_frames"]
    if isinstance(frames, list) and all(type(n) is int for n in frames):
        if len(frames) != len(set(frames)) or (evidence == "unknown" and frames):
            return unknown("invalid_frame_references")
    data["goalkeeper_contact"] = {"visible_contact": True, "visible_no_contact": False}.get(evidence)
    data["defending_corner"] = True if evidence == "visible_corner" else False if evidence != "unknown" else None
    return normalize_visual_evidence(data, frame_count)


def record_review_pass(candidate: Candidate, name: str, raw: str, data: dict[str, Any],
                       generation: dict[str, Any], stats: dict[str, Any]) -> None:
    candidate.score_breakdown[f"visual_{name}_raw"] = raw
    candidate.score_breakdown[f"visual_{name}_evidence"] = data.copy()
    candidate.score_breakdown[f"visual_{name}_generation"] = generation
    stats["qwen_generation_loops"] += bool(generation.get("loop_stopped"))
    stats["qwen_token_limit_hits"] += bool(generation.get("token_limit_reached"))
    stats["qwen_passes"] += 1
    stats["qwen_invalid_passes"] += bool(data["validation_errors"])
    for error in data["validation_errors"]:
        counts = stats["qwen_validation_error_counts"]
        counts[error] = counts.get(error, 0) + 1
    modes = stats["qwen_generation_modes"]
    mode = generation["structured_output"]
    modes[mode] = modes.get(mode, 0) + 1


def choose_review(first: dict[str, Any], retry: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Any conflict between two non-unknown valid observations stays uncertain."""
    first_known = not first["validation_errors"] and first["evidence"] != "unknown"
    retry_known = not retry["validation_errors"] and retry["evidence"] != "unknown"
    if first_known and retry_known and first["evidence"] != retry["evidence"]:
        result = normalize_visual_evidence({"evidence": "unknown", "evidence_frames": [],
                                            "validation_errors": ["conflicting_passes"]},
                                           retry["review_frame_count"])
        return result, True
    if retry_known and (not first_known or retry["confidence"] >= first["confidence"]):
        return retry, True
    if not first_known and not retry_known and first["validation_errors"] and not retry["validation_errors"]:
        return retry, True
    return first, False
