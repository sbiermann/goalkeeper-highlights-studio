"""Independent, source-wide visual discovery of goalkeeper-relevant play.

A contact hypothesis is not a prerequisite. Two separately sampled visual
reviews must agree on the type and time of a relevant event. This is visual
corroboration, not a guarantee of ground truth.
"""
from __future__ import annotations

from collections import Counter
import gc
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont
import torch

from .action_windows import source_bounds
from .models import Candidate
from .qwen_review import parse_review_object
from .vlm_backend import PROFILES, TransformersBackend, input_digest

EVENTS = {
    "goal_conceded": "A shot visibly crosses the defended goal line between the posts into the net, or the ball is visibly in that net after the shot; not just a celebration.",
    "corner_kick": "An opponent visibly executes a corner restart toward the selected goalkeeper's goal, from the actual corner area; not mere preparation or a goal kick.",
    "shot_off_target": "An opponent's visible shot toward the defended goal goes wide or over it; not an ordinary pass or clearance.",
    "dangerous_cross": "An opponent delivers a visible threatening cross into the defended goalmouth/penalty area; not a distant or harmless pass.",
    "sweep_or_one_on_one": "The selected keeper actively rushes out or closes the angle against an attacker with the ball; not standing, walking or routine repositioning.",
    "failed_save_attempt": "The selected keeper makes a visible active attempt to intercept a goal-bound ball but misses it; a ready stance alone is insufficient.",
    "defending_free_kick": "An opponent visibly executes a direct or delivered threatening free kick toward the defended goal, with visible restart context.",
}
PRIORITY = {category: len(EVENTS)-i for i, category in enumerate(EVENTS)}


def scan_windows(manifest, duration: float, cfg: dict) -> list[tuple[Any, float, float]]:
    """Coverage includes empty candidate areas and every source's final tail."""
    window = float(cfg.get("window_seconds", 8.))
    stride = float(cfg.get("stride_seconds", 6.))
    if not (math.isfinite(window) and math.isfinite(stride) and 0 < stride < window):
        raise ValueError("game_context requires 0 < stride_seconds < window_seconds")
    result = []
    for source in manifest.files:
        lo, hi = float(source.global_start_seconds), min(duration, float(source.global_end_seconds))
        start = lo
        while start < hi:
            end = min(start+window, hi)
            result.append((source, start, end))
            if end >= hi:
                break
            start += stride
    return result


def sample_window(source, start: float, end: float, count: int, keeper_lookup) -> tuple[list[Image.Image], dict]:
    """Decode distinct real source frames; use full field, never ball/keeper crop."""
    cap = cv2.VideoCapture(str(source.path))
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(native_fps) or native_fps <= 0:
            raise ValueError("Invalid source FPS")
        lo = float(source.global_start_seconds)
        first = max(0, math.ceil((start-lo)*native_fps-1e-7))
        last = math.ceil((end-lo)*native_fps-1e-7)-1
        count = min(count, last-first+1)
        count -= count % 2  # Qwen native temporal patch size
        if count < 4:
            raise ValueError("Too few distinct source frames")
        stride = max(1, (last-first)//(count-1))
        # Center the uniform sequence in the window, including short tails.
        first += (last-first-stride*(count-1))//2
        images, rows = [], []
        for n in range(count):
            index = first+n*stride
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Could not seek source frame {index}")
            ok, frame = cap.read()
            actual = float(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
            if not ok or not math.isfinite(actual) or abs(actual-index) > .01:
                raise ValueError(f"Source frame {index} missing or misaligned")
            stamp = lo+index/native_fps
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # Mark only the selected logical keeper, not a guessed ball. Put
            # the frame label outside the native field to avoid covering play.
            margin = max(32, round(image.width*.065))
            canvas = Image.new("RGB", (image.width, image.height+margin), "black")
            canvas.paste(image, (0, margin))
            draw = ImageDraw.Draw(canvas)
            try:
                font = ImageFont.load_default(size=max(18, round(image.width*.045)))
            except TypeError:
                font = ImageFont.load_default()
            draw.text((4, 2), f"FRAME {n+1}", fill="white", font=font)
            box = keeper_lookup(stamp) if keeper_lookup else None
            if box is not None:
                x1,y1,x2,y2 = map(float, box)
                if (all(map(math.isfinite, (x1,y1,x2,y2))) and
                        0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
                    draw.rectangle((x1, y1+margin, x2, y2+margin), outline="#ffd400",
                                   width=max(2, round(image.width/300)))
                    box = [x1,y1,x2,y2]
                else:
                    box = None
            rows.append({"frame": n+1, "source_frame": index, "timestamp": stamp, "keeper_box": box})
            images.append(canvas)
        return images, {"source": str(source.path), "start": start, "end": end,
                        "fps": native_fps/stride, "rows": rows, "input_sha256": input_digest(images)}
    finally:
        cap.release()


def context_prompt(categories: tuple[str, ...], count: int) -> str:
    definitions = "\n".join(f"{key}: {EVENTS[key]}" for key in categories)
    return (
        f"Review {count} chronological full-field football images/video frames, labeled FRAME 1 to {count}. "
        "Yellow box identifies the selected goalkeeper hypothesis when visible; the tracker can be wrong. "
        "Only events concerning that goalkeeper and the goal they defend are relevant. "
        "Do not infer which goal is defended just from the camera side. Use visible keeper position and field context. "
        "Ball contact by the keeper is NOT required. Do not invent a ball crossing, restart, shot, or a reaction. "
        "If the necessary visual evidence or defended direction is unclear, use unknown, not none. "
        "Use none ONLY for clearly ordinary play with no dangerous situation, no keeper ball action "
        "and no active keeper intervention. If any keeper ball action outside these event categories is visible, "
        "use unknown rather than none. "
        "Identify up to three distinct observed events, including overlapping types if appropriate.\n"
        f"{definitions}\n"
        "Return exactly one JSON object with status (events, none, unknown) and events (array). "
        "For events use objects with exactly category, target, first_frame, event_frame, last_frame, confidence, description. "
        "target must be defended_goal. first_frame and last_frame bound the visible evidence and event_frame "
        "is the decisive moment (kick, shot outcome, cross arrival or active keeper attempt). "
        "Use distinct chronological FRAME labels as integers, never seconds or zero-based indices. "
        "Require evidence in at least two different frames, and cite only the actual observed episode. "
        "confidence is 0 to 1; description states concrete observed evidence and is at most 180 characters. "
        'For none/unknown return an empty array, e.g. {"status":"unknown","events":[]}.'
    )


def decode_context(raw: str, sequence: dict, categories: tuple[str, ...], generation: dict,
                   minimum_confidence: float) -> dict:
    """Strict frame-index and semantic contract; unknown != normal play."""
    def unknown(reason):
        return {"status": "unknown", "events": [], "reason": reason}
    if generation.get("loop_stopped") or generation.get("token_limit_reached"):
        return unknown("incomplete_generation")
    try:
        data = parse_review_object(raw)
    except (ValueError, TypeError):
        return unknown("invalid_json")
    if set(data) != {"status", "events"} or data["status"] not in ("events", "none", "unknown"):
        return unknown("invalid_schema")
    events = data["events"]
    if not isinstance(events, list) or len(events) > 3 or bool(events) != (data["status"] == "events"):
        return unknown("invalid_events")
    rows = sequence["rows"]
    if not any(row.get("keeper_box") is not None for row in rows):
        return unknown("defended_goal_unidentified")
    mapped = []
    for event in events:
        if not isinstance(event, dict) or set(event) != {
            "category","target","first_frame","event_frame","last_frame","confidence","description"
        }:
            return unknown("invalid_event_schema")
        if not isinstance(event["category"], str) or event["category"] not in categories or event["target"] != "defended_goal":
            return unknown("irrelevant_or_unverified_target")
        a,b,c = (event[k] for k in ("first_frame","event_frame","last_frame"))
        if any(type(n) is not int for n in (a,b,c)) or not 1 <= a <= b <= c <= len(rows) or a == c:
            return unknown("invalid_frame_references")
        confidence = event["confidence"]
        if (type(confidence) not in (int,float) or not math.isfinite(confidence) or
                not 0 <= confidence <= 1 or not isinstance(event["description"],str) or
                not 0 < len(event["description"].strip()) <= 180):
            return unknown("invalid_event_values")
        if confidence < minimum_confidence:
            return unknown("low_confidence")
        mapped.append({**event, "start": rows[a-1]["timestamp"], "trigger": rows[b-1]["timestamp"],
                       "end": rows[c-1]["timestamp"]})
    return {"status": data["status"], "events": mapped, "reason": ""}


def matching_event(proposal: dict, verified: list[dict], tolerance: float) -> dict | None:
    matches = [event for event in verified if event["category"] == proposal["category"]
               and abs(event["trigger"]-proposal["trigger"]) <= tolerance
               and event["start"] <= proposal["end"] and proposal["start"] <= event["end"]]
    return min(matches, key=lambda e: abs(e["trigger"]-proposal["trigger"])) if matches else None


def _review(backend, source, start, end, count, keeper_lookup, categories, mode, confidence):
    images, sequence = sample_window(source, start, end, count, keeper_lookup)
    raw, generation = backend.generate(images, sequence["fps"], mode, context_prompt(categories, len(images)))
    if mode == "video" and not generation.get("processor", {}).get("temporal_frame_count_verified"):
        decision = {"status": "unknown", "events": [], "reason": "native_video_not_verified"}
    else:
        decision = decode_context(raw, sequence, categories, generation, confidence)
    return {"sequence": sequence, "mode": mode, "raw": raw, "generation": generation, "decision": decision}


def make_candidate(proposal, verified, source, duration, cfg, candidate_id, review_id):
    start, end = min(proposal["start"], verified["start"]), max(proposal["end"], verified["end"])
    trigger = verified["trigger"]
    category = verified["category"]
    margins = cfg.get("context_seconds", {}).get(category, {})
    pre, post = float(margins.get("pre", 8.)), float(margins.get("post", 6.))
    return Candidate(
        start=max(float(source.global_start_seconds), start-pre),
        end=min(duration, float(source.global_end_seconds), end+post),
        trigger_time=trigger, action_start=start, action_end=end,
        min_normalized_distance=-1., keeper_track_id=None, accepted=True, category=category,
        confidence=min(proposal["confidence"], verified["confidence"]),
        description=verified["description"], candidate_id=candidate_id,
        routing_category="CONTEXT", routing_reason="independent_game_context",
        clip_boundary_reason="game_context_action_window", clip_end_reason="game_context_tail",
        lifecycle_reason="two_visual_game_context_reviews",
        score_breakdown={"game_context_confirmed": True, "game_context_review": review_id,
                         "game_context_contact_measured": False,
                         "game_context_events": [{"category": category, "start": start,
                                                   "trigger": trigger, "end": end,
                                                   "review": review_id}]},
    )


def eligible_for_negative(candidate: Candidate, minimum: float) -> bool:
    data = candidate.score_breakdown.get("visual_selected_evidence", {})
    return (candidate.accepted and not candidate.continuation_absorbed
            and data.get("evidence") == "visible_no_contact"
            and not data.get("validation_errors")
            and not candidate.score_breakdown.get("visual_repeated_response")
            and data.get("confidence", 0.) >= minimum
            and len(data.get("evidence_frames", [])) >= 2)


def discover_game_context(manifest, duration, cfg, keeper_lookup, report_path: Path, progress=None,
                          *, contact_candidates: list[Candidate] | None = None):
    """Scan all source windows, then independently verify positive proposals.

    Raw responses, frame mappings, failures and abstentions are persisted after
    each window. No inference depends on contact candidates or ball tracks.
    """
    categories = tuple(cfg.get("categories", EVENTS))
    if not categories or len(set(categories)) != len(categories) or any(c not in EVENTS for c in categories):
        raise ValueError("Invalid game_context categories")
    profile = PROFILES[cfg.get("model", "qwen3-8b")]
    count = int(cfg.get("frame_count", 16))
    verify_count = int(cfg.get("verification_frame_count", 24))
    minimum = float(cfg.get("minimum_confidence", .65))
    tolerance = float(cfg.get("event_time_tolerance_seconds", 1.5))
    if not (4 <= count < verify_count <= 32 and 0 <= minimum <= 1 and 0 < tolerance <= 3):
        raise ValueError("Invalid game_context review configuration")
    if profile.family not in {"qwen3", "qwen25", "qwen35"} or profile.experimental:
        raise ValueError("game_context requires a supported non-gated Qwen video profile")
    windows = scan_windows(manifest, duration, cfg)
    report = {"status": "running", "model": profile.checkpoint, "profile": profile.name,
              "config": cfg, "windows_total": len(windows), "windows": []}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    candidates = []
    negatives = [c for c in (contact_candidates or []) if eligible_for_negative(c, minimum)]
    def save():
        report["elapsed_seconds"] = time.perf_counter()-started
        temp = report_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(report_path)
    save()
    backend = None
    try:
        backend = TransformersBackend(profile)
        report["load"] = backend.load_metadata
        for index,(source,start,end) in enumerate(windows, 1):
            if progress:
                progress(index-1, len(windows),
                         f"Spielsituationen {start/60:.1f}/{duration/60:.1f} min | {len(candidates)} bestätigte Vorschläge")
            entry = {"id": index, "source": str(source.path), "start": start, "end": end,
                     "reviews": [], "confirmed": [], "unresolved": []}
            report["windows"].append(entry)
            try:
                first = _review(backend, source, start, end, count, keeper_lookup, categories, "frames", minimum)
                entry["reviews"].append(first)
                # Revisit uncertain or invalid observations with denser native video.
                if first["decision"]["status"] == "unknown":
                    first = _review(backend, source, start, end, verify_count, keeper_lookup, categories, "video", minimum)
                    entry["reviews"].append(first)
                entry["status"] = first["decision"]["status"]
                # A single negative context scan never overrides existing contact
                # evidence. Re-review normal play only for an accepted candidate
                # whose contact review explicitly found no contact.
                if (entry["status"] == "none" and any(
                        max(start, _core(c)[0]) <= min(end, _core(c)[1]) for c in negatives)):
                    other_mode = "video" if first["mode"] == "frames" else "frames"
                    second = _review(backend, source, start, end, verify_count if other_mode == "video" else count,
                                     keeper_lookup, categories, other_mode, minimum)
                    entry["reviews"].append(second)
                    fresh = {r["source_frame"] for r in second["sequence"]["rows"]} - {
                        r["source_frame"] for r in first["sequence"]["rows"]}
                    if fresh and second["decision"]["status"] == "none":
                        entry["status"] = "none_confirmed"
                        entry["negative_coverage"] = [
                            max(first["sequence"]["rows"][0]["timestamp"], second["sequence"]["rows"][0]["timestamp"]),
                            min(first["sequence"]["rows"][-1]["timestamp"], second["sequence"]["rows"][-1]["timestamp"])]
                    elif second["decision"]["status"] == "events":
                        # Independent negative is contradicted: treat the
                        # discovered events as new proposals, not a rejection.
                        first = second
                        entry["status"] = "events"
                    else:
                        entry["status"] = "unknown"
                for n, proposal in enumerate(first["decision"]["events"], 1):
                    try:
                        lo = max(float(source.global_start_seconds), proposal["start"]-2.)
                        hi = min(duration, float(source.global_end_seconds), proposal["end"]+2.)
                        mode = "video" if first["mode"] == "frames" else "frames"
                        if mode == "frames":
                            # Wider independent sampling after a video retry.
                            lo = max(float(source.global_start_seconds), lo-1.)
                            hi = min(duration, float(source.global_end_seconds), hi+1.)
                        review = _review(backend, source, lo, hi, verify_count, keeper_lookup, categories, mode, minimum)
                        entry["reviews"].append(review)
                        fresh = {r["source_frame"] for r in review["sequence"]["rows"]} - {
                            r["source_frame"] for r in first["sequence"]["rows"]}
                        verified = matching_event(proposal, review["decision"]["events"], tolerance) if fresh else None
                        if verified is not None and not any(
                                row["source_frame"] in fresh and verified["start"] <= row["timestamp"] <= verified["end"]
                                for row in review["sequence"]["rows"]):
                            verified = None
                        if verified is None:
                            entry["unresolved"].append({"proposal": proposal, "reason": "no_fresh_agreement"})
                            continue
                        cid = f"context-{index:05d}-{n}"
                        candidates.append(make_candidate(proposal, verified, source, duration, cfg, cid, index))
                        entry["confirmed"].append(cid)
                    except Exception as exc:
                        entry["unresolved"].append({"proposal": proposal, "reason": f"{type(exc).__name__}: {exc}"})
                if entry["unresolved"]:
                    entry["status"] = "partial" if entry["confirmed"] else "unknown"
            except Exception as exc:
                entry["status"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
                logging.getLogger(__name__).warning("Game-context window %s failed: %s", index, exc)
            finally:
                if index % 8 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                save()
        counts = Counter(e["status"] for e in report["windows"])
        report["window_status_counts"] = dict(counts)
        report["confirmed_proposals"] = len(candidates)
        # Reject only when the complete observed contact-action core is covered
        # by independently confirmed ordinary play. Unknown gaps or a positive
        # overlapping context event preserve the existing decision.
        rejected = []
        for candidate in negatives:
            a,b = _core(candidate)
            if any(max(a, _core(c)[0]) <= min(b, _core(c)[1]) for c in candidates):
                continue
            if any(w["status"] in {"unknown","error","partial","events"} and
                   max(a,w["start"]) <= min(b,w["end"]) for w in report["windows"]):
                continue
            intervals = sorted(w["negative_coverage"] for w in report["windows"] if w["status"] == "none_confirmed")
            covered = a
            for lo,hi in intervals:
                if lo <= covered <= hi:
                    covered = hi
                    if covered >= b:
                        candidate.accepted = False
                        candidate.rejection_reason = "visual_no_contact_and_no_relevant_play"
                        candidate.score_breakdown["game_context_negative_confirmed"] = True
                        candidate.lifecycle_events.append({"stage":"game_context", "reason":candidate.rejection_reason})
                        rejected.append(candidate.candidate_id)
                        break
        report["irrelevant_candidates_rejected"] = rejected
        report["status"] = "partial" if any(counts[k] for k in ("unknown","partial","error")) else "completed"
        if windows and counts["error"] == len(windows):
            raise RuntimeError("All game-context windows failed")
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(f"Game-context analysis failed; see {report_path}") from exc
    finally:
        if backend is not None:
            backend.close()
        backend = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save()
    if progress:
        progress(len(windows), len(windows), "Spielsituationen geprüft")
    return candidates, {f"game_context_{k}": report[k] for k in
                        ("status","profile","windows_total","window_status_counts","confirmed_proposals","elapsed_seconds",
                         "irrelevant_candidates_rejected")}


def _core(candidate):
    return min(candidate.trigger_time, candidate.action_start if candidate.action_end else candidate.trigger_time), max(
        candidate.trigger_time, candidate.action_end or candidate.trigger_time)


def merge_game_context(candidates: list[Candidate], context: list[Candidate], manifest, duration: float, cfg: dict) -> None:
    """Fuse only related action cores, not merely overlapping padded clips.

    Keep all absorbed candidates in the report, and preserve the wider event
    context. Different sources or distinct restarts/goals cannot be fused.
    """
    if not context:
        return
    representatives: list[Candidate] = []
    tolerance = float(cfg.get("event_time_tolerance_seconds", 1.5))
    gap = float(cfg.get("related_action_gap_seconds", 1.0))
    def related(a, b):
        if source_bounds(a, manifest, duration) != source_bounds(b, manifest, duration):
            return False
        a0,a1 = _core(a)
        b0,b1 = _core(b)
        if max(a1,b1)-min(a0,b0) > 30.:
            return False
        if a.category == b.category and a.category in EVENTS:
            return abs(a.trigger_time-b.trigger_time) <= tolerance and max(a0,b0) <= min(a1,b1)
        # Repeated goals/corners within a merged multi-event group must not
        # silently disappear as separate plays.
        if any(e["category"] == b.category and abs(e["trigger"]-b.trigger_time) > tolerance
               for e in a.score_breakdown.get("game_context_events", [])):
            return False
        return max(a0,b0) <= min(a1,b1)+gap
    def absorb(a, b):
        a0,a1 = _core(a)
        b0,b1 = _core(b)
        a.start, a.end = min(a.start,b.start), max(a.end,b.end)
        a.action_start, a.action_end = min(a0,b0), max(a1,b1)
        events = a.score_breakdown.setdefault("game_context_events", [])
        events.extend(b.score_breakdown.get("game_context_events", []))
        if not b.score_breakdown.get("game_context_confirmed"):
            a.score_breakdown.setdefault("game_context_linked_keeper_actions", []).append(
                {"category":b.category, "candidate_id":b.candidate_id, "trigger":b.trigger_time})
        a.parent_candidate_ids = list(dict.fromkeys([*a.parent_candidate_ids, b.candidate_id, *b.parent_candidate_ids]))
        a.merged_from = list(dict.fromkeys([*a.merged_from, b.candidate_id, *b.merged_from]))
        a.merged_reason = "related_game_context_action"
        a.clip_boundary_reason = "merged_game_context_action_window"
        if PRIORITY.get(b.category,0) > PRIORITY.get(a.category,0):
            a.category, a.trigger_time, a.description = b.category,b.trigger_time,b.description
        b.accepted = False
        b.continuation_absorbed = True
        b.absorbed_into_candidate_id = a.candidate_id
        b.continuation_absorb_reason = "related_game_context_action"
        b.rejection_reason = "merged_into_game_context"
        b.lifecycle_events.append({"stage": "game_context_merge", "reason": b.rejection_reason,
                                   "parent": a.candidate_id})
    for candidate in sorted(context, key=lambda c: c.trigger_time):
        match = next((a for a in representatives if related(a,candidate)), None)
        if match is None:
            representatives.append(candidate)
        else:
            absorb(match,candidate)
    for candidate in candidates:
        if candidate.accepted and not candidate.continuation_absorbed:
            match = next((a for a in representatives if related(a,candidate)), None)
            if match is not None:
                absorb(match,candidate)
    candidates.extend(context)
    candidates.sort(key=lambda c: c.trigger_time)
