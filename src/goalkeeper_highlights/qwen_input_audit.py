"""Isolated BF16 visual-evidence experiment on an existing detection snapshot."""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import time
from typing import Any, Callable
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image

from .action_windows import prepare_review_window
from .classification import (QwenLoadError, calculate_routing, decode_review_response,
                             extract_frames, load_qwen, needs_visual_review, review_timestamps)
from .models import Candidate
from .qwen_processor_audit import export_processor_images
from .qwen_review import ReviewGenerator, review_prompt
from .sources import prepare_source_timeline
from .store import AnalysisStore

# Each comparison changes a single input factor relative to neutral_marked_json,
# except detail, whose reference is neutral_plain_json.
VARIANTS = (
    ("baseline", "marked", "baseline", True, None),
    ("neutral_marked_json", "marked", "json", True, "baseline"),
    ("neutral_marked_prompt_only", "marked", "json", False, "neutral_marked_json"),
    ("neutral_marked_free", "marked", "free", False, "neutral_marked_prompt_only"),
    ("neutral_plain_json", "plain", "json", True, "neutral_marked_json"),
    ("neutral_detail_json", "detail", "json", True, "neutral_plain_json"),
    ("neutral_focused_json", "focused", "json", True, "neutral_marked_json"),
)


def neutral_prompt(count: int, free: bool = False) -> str:
    prompt = (
        f"Watch these {count} chronological football images (FRAME 1 through {count}) like a video sequence. "
        "Identify the goalkeeper and ball. Describe where the ball moves before, during and after the action, "
        "and what the goalkeeper does. A colored marker, if present, is only a tracking suggestion; "
        "some images may show an enlarged view of the same scene. "
        "Use visible motion across the sequence as well as individual frames. "
        "Distinguish a goalkeeper touch, a corner kick toward the keeper's goal, "
        "a clearly observed absence of touch, and genuinely insufficient visual evidence. "
        "Do not invent a ball or a touch when the images do not support it. Refer to actual FRAME numbers. "
    )
    if free:
        return prompt + "Answer in a few short natural-language sentences; do not use JSON."
    return prompt + (
        "Return a single JSON object with exactly six keys: "
        "evidence (visible_contact, visible_corner, visible_no_contact, or unknown), "
        "category (save, catch, punch, clearance, pass, goal_kick, throw, dribble for contact; "
        "corner_kick for corner; none for no contact; unknown for insufficient evidence), "
        f"evidence_frames (distinct integers from 1 to {count}, empty only for unknown), "
        "confidence and quality_score (numbers 0 to 1), and description (up to 160 characters). "
        "No example values are supplied; choose according to the images."
    )


def focused_timestamps(candidate: Candidate, count: int) -> list[float]:
    """Concentrate samples around the trigger, with samples on either side."""
    start, end = float(candidate.review_start), float(candidate.review_end)
    center = candidate.trigger_time
    # Stay on the trigger's source, including when a review ends exactly
    # at a source transition.
    end = min(end, math.nextafter(float(candidate.review_source_end), -math.inf))
    if end <= start:
        return []
    offsets = (0., -.12, .12, -.28, .28, -.55, .55, -.9, .9)
    times = {min(end, max(start, center))}
    for offset in offsets[1:]:
        if len(times) >= count:
            break
        stamp = center + offset
        if start <= stamp <= end:
            times.add(stamp)
    while len(times) < count:
        ordered = sorted(times | {max(start, center-.9), min(end, center+.9)})
        gaps = [(b-a, a, b) for a,b in zip(ordered, ordered[1:])]
        if not gaps or max(gaps)[0] < .04:
            break
        _, a, b = max(gaps)
        times.add((a+b)/2)
    return sorted(times)


def _records(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / "frames.json").read_text(encoding="utf-8"))["frames"]


def _intersection_fraction(box: list[float] | None, bounds: list[int] | None) -> float | None:
    if box is None or bounds is None:
        return None
    x1, y1, x2, y2 = box
    area = (x2-x1)*(y2-y1)
    if x2 <= x1 or y2 <= y1:
        return None
    a,b,c,d = bounds
    return max(0., min(x2,c)-max(x1,a))*max(0., min(y2,d)-max(y1,b))/area


def render_plain_and_detail(directory: Path, images: list[Image.Image]) -> tuple[list[Image.Image], list[Image.Image], list[dict[str, Any]]]:
    """Rebuild identical overview/detail geometry from the saved unmarked originals.

    Keep the FRAME overlay on the composite (as for the baseline), but remove
    localization marks. A detail-only view uses the same native crop without
    black borders; if the keeper is unavailable, retain the original overview.
    """
    import cv2

    plain, details, metrics = [], [], []
    for row, marked in zip((r for r in _records(directory) if not r.get("read_failed")), images, strict=True):
        with Image.open(directory / row["original"]) as saved:
            original = saved.convert("RGB")
        w,h = original.size
        bounds = row["crop_bounds"]
        crop = original.crop(tuple(bounds)) if bounds else None
        composite = Image.new("RGB", marked.size)
        composite.paste(original, (0,0))
        scale = None
        detail_size = None
        if crop is not None:
            scale = min((w//2)/crop.width, h/crop.height)
            detail_size = (max(1, round(crop.width*scale)), max(1, round(crop.height*scale)))
            # Use exactly the same resize interpolation as extract_frames.
            resized = Image.fromarray(cv2.resize(np.asarray(crop), detail_size))
            composite.paste(resized, (w+(w//2-detail_size[0])//2, (h-detail_size[1])//2))
        elif row["keeper_box"] is None:
            composite.paste(marked.crop((w,0,marked.width,h)), (w,0))
        # Preserve only the production frame-number label.
        label = f"FRAME {row['frame']}"
        font_scale = max(1., h/420.)
        (lw,lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(2,round(font_scale*2)))
        label_bounds = (0,0,min(w,lw+25),min(h,lh+baseline+25))
        composite.paste(marked.crop(label_bounds), (0,0))
        plain.append(composite)
        details.append(crop if crop is not None else original)
        metrics.append({"frame": row["frame"], "keeper_box": row["keeper_box"], "ball_box": row["ball_box"],
                        "crop_bounds": bounds, "original_size": [w,h], "composite_size": list(marked.size), "native_detail_size": list(crop.size) if crop else None,
                        "detail_panel_size": detail_size, "detail_scale": scale,
                        "keeper_fraction_in_crop": _intersection_fraction(row["keeper_box"], bounds),
                        "ball_fraction_in_crop": _intersection_fraction(row["ball_box"], bounds),
                        "detail_fallback_to_overview": crop is None})
    return plain, details, metrics


def frame_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    readable = [r for r in rows if not r.get("read_failed")]
    decoded = {(r["source"], r["decoder_frame_index"]) for r in readable
               if r.get("decoder_frame_index", -1) >= 0}
    return {"requested": len(rows), "readable": len(readable), "distinct_decoder_frames": len(decoded),
            "sources": sorted({r["source"] for r in readable}),
            "before_trigger": sum(r["trigger_offset"] < 0 for r in readable),
            "at_trigger": sum(r["trigger_offset"] == 0 for r in readable),
            "after_trigger": sum(r["trigger_offset"] > 0 for r in readable)}


def processor_footprints(metrics: list[dict[str, Any]], generation: dict[str, Any],
                         detail_only: bool) -> list[dict[str, Any]]:
    """Project cached box extents into the reconstructed model view (not detections)."""
    if generation["processor_audit"]["status"] != "ok":
        return []
    results = []
    for metric, frame in zip(metrics, generation["processor_audit"]["frames"], strict=True):
        pw, ph = frame["size"]
        iw, ih = metric["native_detail_size"] if detail_only and metric["native_detail_size"] else (
            metric["original_size"] if detail_only else metric["composite_size"])
        sx, sy = pw/iw, ph/ih
        item = {"frame": metric["frame"], "processor_size": [pw,ph]}
        for name in ("keeper", "ball"):
            box = metric[f"{name}_box"]
            crop = metric["crop_bounds"]
            if box is None:
                item[name] = None
                continue
            x1,y1,x2,y2 = box
            width,height = max(0.,x2-x1),max(0.,y2-y1)
            overview = [round(width*sx,2), round(height*sy,2)]
            detail = None
            if crop is not None:
                a,b,c,d = crop
                dx,dy = max(0.,min(x2,c)-max(x1,a)),max(0.,min(y2,d)-max(y1,b))
                packed_w, packed_h = metric["native_detail_size"] if detail_only else metric["detail_panel_size"]
                detail = [round(dx*packed_w/(c-a)*sx,2), round(dy*packed_h/(d-b)*sy,2)]
            item[name] = {"overview_box_size_px": None if detail_only and crop else overview,
                          "detail_box_size_px": detail}
        results.append(item)
    return results


def compare_trials(trials: dict[str, Any]) -> None:
    for trial in trials.values():
        reference = trials.get(trial["reference"])
        if not reference or "generation" not in trial or "generation" not in reference:
            continue
        a, b = trial["generation"], reference["generation"]
        trial["same_input_images_as_reference"] = a["frame_sha256"] == b["frame_sha256"]
        def hashes(generation: dict[str, Any]) -> list[str] | None:
            audit = generation["processor_audit"]
            if audit["status"] == "ok":
                return [r["pixel_values_sha256"] for r in audit["frames"]]
            return None
        first, second = hashes(a), hashes(b)
        trial["same_processor_pixels_as_reference"] = first == second if first is not None and second is not None else None
        if trial["images"] == reference["images"] and (
            not trial["same_input_images_as_reference"] or trial["same_processor_pixels_as_reference"] is False
        ):
            trial["status"] = "reference_input_mismatch"
        if "evidence" in trial and "evidence" in reference:
            trial["evidence_changed"] = trial["evidence"]["evidence"] != reference["evidence"]["evidence"]


def select_candidates(snapshot: list[dict[str, Any]], config: dict[str, Any],
                      indices: list[int] | None) -> list[tuple[int, Candidate, str | None]]:
    if indices is not None:
        if not indices or len(set(indices)) != len(indices) or any(i < 1 or i > len(snapshot) for i in indices):
            raise ValueError("Audit indices must be distinct 1-based preclassification candidate numbers")
        return [(i, Candidate(**snapshot[i-1]), None) for i in indices]
    eligible = []
    for i, payload in enumerate(snapshot, 1):
        c = Candidate(**payload)
        if c.continuation_absorbed or not (c.accepted or config["qwen"].get("keep_all_candidates") or needs_visual_review(c, config)):
            continue
        calculate_routing(c, config)
        if not config["qwen"].get("routing", {}).get("enabled", True) or c.routing_category == "MEDIUM":
            eligible.append((i, c, None))
    eligible.sort(key=lambda entry: entry[1].trigger_time)
    # Small default spread across the timeline, no recording-specific choices.
    if len(eligible) <= 3:
        return eligible
    return [eligible[i] for i in (0, len(eligible)//2, len(eligible)-1)]


def labeled_candidates(labels: Path, duration: float) -> list[tuple[int, Candidate, str | None]]:
    entries = json.loads(labels.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON list of labeled actions")
    selected = []
    for i, entry in enumerate(entries, 1):
        start, contact, end = (float(entry[k]) for k in ("start", "contact", "end"))
        expected = entry["expected"]
        if not all(map(math.isfinite, (start, contact, end))) or not 0 <= start <= contact <= end <= duration or start == end:
            raise ValueError(f"Invalid action window {i}")
        if expected not in ("visible_contact", "visible_corner", "visible_no_contact"):
            raise ValueError(f"Invalid expected evidence {i}")
        selected.append((i, Candidate(start, end, contact, 0., None, action_start=start, action_end=end,
                                      candidate_id=f"manual-{i:03d}"), expected))
    return selected


def audit_qwen(source: Path, output: Path, config: dict[str, Any], *, indices: list[int] | None = None,
               labels: Path | None = None, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe",
               progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    database = output / "analysis.sqlite3"
    manifest_path = output / "source_manifest.json"
    if not database.is_file() or not manifest_path.is_file():
        raise ValueError("Qwen input audit requires an existing full analysis")
    if labels is not None and indices is not None:
        raise ValueError("Select candidate indices OR human-labeled actions")
    with TemporaryDirectory() as temp:
        manifest = prepare_source_timeline(source, Path(temp), ffmpeg, ffprobe)
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest.as_dict():
        raise ValueError("Source timeline differs from cached analysis")
    cfg = dict(config["qwen"], precision=config["qwen"].get("precision", "bf16"), record_frame_hashes=True,
               structured_output=True)
    if cfg["precision"] == "auto":
        cfg["precision"] = "bf16"
    count = max(3, min(int(cfg.get("frames_per_candidate", 8)), int(cfg.get("max_review_frames", 8)), 8))
    store = AnalysisStore(database, read_only=True)
    try:
        snapshot = store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete", False) or snapshot is None:
            raise ValueError("Qwen input audit requires the complete preclassification snapshot")
        selected = labeled_candidates(labels, manifest.total_duration_seconds) if labels else select_candidates(snapshot, config, indices)
        if not selected:
            raise ValueError("No visual-review candidates found; specify --qwen-audit-indices or labels")
        for _, candidate, expected in selected:
            prepare_review_window(candidate, manifest, manifest.total_duration_seconds)
            if expected and (candidate.start < candidate.review_source_start or candidate.end > candidate.review_source_end):
                raise ValueError("A labeled action must not span source boundaries")
        parent = output / "debug" / "qwen_input_audit"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="run_", dir=parent))
        report: dict[str, Any] = {"status": "running", "selection": "labels" if labels else "snapshot",
                                  "selected": [i for i,_,_ in selected], "configured_frames": count,
                                  "note": "Tests are diagnostic only. Free text needs human review. Unlabeled outputs are not accuracy.",
                                  "results": [], "report": str(root / "report.json")}
        def save() -> None:
            (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        save()
        try:
            if progress:
                progress(0., "Qwen: Modell laden")
            processor, model, device, report["load"] = load_qwen(cfg)
            generator = ReviewGenerator(processor, model, device, cfg)
            ball_lookup = lambda stamp: store.ball_box_at(stamp, minimum_confidence=float(config["keeper"].get("minimum_ball_confidence", .15)))
            for ordinal, (index, candidate, expected) in enumerate(selected):
                folder = root / f"{index:03d}"
                started = time.perf_counter()
                result = {"index": index, "candidate": candidate.as_dict(), "expected": expected, "variants": {}}
                report["results"].append(result)
                try:
                    # Keep the ordinary sampling, but don't accidentally seek into the next
                    # file at an exact source boundary.
                    boundary = math.nextafter(candidate.review_source_end, -math.inf)
                    baseline_times = sorted({min(t, boundary) for t in review_timestamps(candidate, count)})
                    marked = extract_frames(manifest, candidate, count, store.keeper_box_at, ball_lookup,
                                            folder / "marked", timestamps=baseline_times)
                    focused = extract_frames(manifest, candidate, count, store.keeper_box_at, ball_lookup, folder / "focused",
                                             timestamps=focused_timestamps(candidate, count))
                    plain, detail, metrics = render_plain_and_detail(folder / "marked", marked)
                    result["crop_metrics"] = metrics
                    result["frame_coverage"] = {name: frame_coverage(_records(folder / name))
                                                for name in ("marked", "focused")}
                    result["extraction_seconds"] = time.perf_counter()-started
                    sets = {"marked": marked, "plain": plain, "detail": detail, "focused": focused}
                    for name in ("plain", "detail"):
                        (folder / name).mkdir()
                        for n, image in enumerate(sets[name], 1):
                            image.save(folder / name / f"{n:02d}_input.png")
                    for v, (name, image_set, prompt_type, constrain, reference) in enumerate(VARIANTS):
                        if progress:
                            progress((ordinal*len(VARIANTS)+v)/(len(selected)*len(VARIANTS)), f"Qwen Audit {index}: {name}")
                        images = sets[image_set]
                        trial = {"reference": reference, "images": image_set, "constrained_requested": constrain}
                        result["variants"][name] = trial
                        try:
                            if len(images) < 3:
                                raise ValueError("Too few readable frames")
                            prompt = review_prompt(len(images)) if prompt_type == "baseline" else neutral_prompt(len(images), prompt_type == "free")
                            trial["prompt"] = prompt
                            start = time.perf_counter()
                            preview_dir = folder / name / "processor"
                            raw, metadata = generator.generate(images, prompt=prompt, constrain=constrain,
                                input_audit=lambda inputs: export_processor_images(processor.image_processor, inputs, preview_dir))
                            trial.update(raw=raw, generation=metadata, seconds=time.perf_counter()-start,
                                         processor_directory=str(preview_dir.relative_to(root)))
                            if prompt_type == "free":
                                trial["status"] = "needs_human_review"
                            else:
                                evidence = decode_review_response(raw, len(images), metadata)
                                trial.update(status="reviewed", evidence=evidence,
                                             matches_expected=(evidence["evidence"] == expected and not evidence["validation_errors"]) if expected else None)
                            processor_audit = metadata["processor_audit"]
                            if processor_audit["status"] == "ok" and image_set != "focused":
                                trial["projected_box_sizes"] = processor_footprints(metrics, metadata, image_set == "detail")
                            if processor_audit["status"] != "ok":
                                trial["status"] = "processor_audit_failed"
                            elif constrain and metadata["structured_output"] != "json_schema":
                                trial["status"] = "constraint_unavailable"
                            elif metadata["loop_stopped"] or metadata["token_limit_reached"]:
                                trial["status"] = "generation_incomplete"
                            elif image_set == "focused":
                                coverage = result["frame_coverage"]["focused"]
                                if coverage["distinct_decoder_frames"] < 3 or not coverage["before_trigger"] or not coverage["after_trigger"]:
                                    trial["status"] = "insufficient_contact_sequence"
                        except Exception as exc:
                            trial.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                        save()
                    compare_trials(result["variants"])
                    save()
                except Exception as exc:
                    result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    save()
            report["summary"] = {
                name: {
                    "reviewed": sum(t.get("status") == "reviewed" for t in trials),
                    "unknown": sum(t.get("evidence", {}).get("evidence") == "unknown" for t in trials),
                    "decisive_valid": sum(t.get("status") == "reviewed" and t.get("evidence", {}).get("evidence") not in (None, "unknown") and not t["evidence"]["validation_errors"] for t in trials),
                    "human_label_matches": sum(t.get("status") == "reviewed" and t.get("matches_expected") is True for t in trials),
                    "human_label_total": sum(t.get("matches_expected") is not None for t in trials),
                }
                for name, *_ in VARIANTS
                for trials in [[r["variants"].get(name, {}) for r in report["results"]]]
            }
            report["status"] = "completed" if all(
                r.get("status") != "failed" and len(r["variants"]) == len(VARIANTS) and all(t["status"] in {"reviewed", "needs_human_review"} for t in r["variants"].values())
                for r in report["results"]) else "completed_with_errors"
        except QwenLoadError as exc:
            report.update(status="load_failed", load=exc.report, error=str(exc))
        save()
        # Separate lossless, video-free archive. Do not feed this into the
        # normal compact debug exporter (which may recompress image files).
        archive = root.with_suffix(".zip")
        with ZipFile(archive, "w", compression=ZIP_STORED) as zipped:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    zipped.write(file, file.relative_to(root))
        report["archive"] = str(archive)
        return report
    finally:
        store.close()
