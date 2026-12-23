from __future__ import annotations

import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from .models import Candidate
from .action_windows import prepare_review_window, enforce_export_window
from .action_localization import ActionEvidence, plan_action_clips
from .classification import QwenLoadError, classify, refine_compact_windows
from .detection import clamp_clip_windows_to_sources, detect
from .diagnostics import create_debug_package
from .game_context import discover_game_context, merge_game_context
from .profiling import PerformanceProfiler
from .reporting import write_reports
from .store import AnalysisStore
from .sources import prepare_source_timeline
from .video import concatenate_highlights, cut_virtual_clip, require_tool, resolve_encoder, set_verbose

ProgressCallback = Callable[[float, str], None]


def run(
    source: Path,
    output: Path,
    config: dict,
    overwrite: bool,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    progress_callback: ProgressCallback | None = None,
    analysis_duration_seconds: float | None = None,
) -> dict[str, object]:
    reclassify = bool(config.get("runtime", {}).get("reclassify_only", False))
    retrack = bool(config.get("runtime", {}).get("retrack_only", False))
    if retrack and reclassify:
        raise ValueError("Choose only one cache mode")
    if (reclassify or retrack) and overwrite:
        raise ValueError("--reclassify-only cannot be combined with --overwrite")
    if (reclassify or retrack) and not (output / "analysis.sqlite3").is_file():
        raise ValueError("No existing analysis database")
    previous_manifest = json.loads((output / "source_manifest.json").read_text(encoding="utf-8")) if (reclassify or retrack) else None
    verbose = bool(config.get("runtime", {}).get("verbose_console", False))
    set_verbose(verbose)
    require_tool(ffmpeg)
    require_tool(ffprobe)
    if overwrite and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not overwrite and not config["runtime"]["resume"]:
        raise RuntimeError(f"Output directory is not empty: {output}")

    runtime_cfg = config.get("runtime", {})
    benchmark_mode = bool(runtime_cfg.get("benchmark_mode", False))
    context_cfg = config.get("qwen", {}).get("game_context", {})
    context_enabled = bool(config.get("qwen", {}).get("enabled", False) and
                           context_cfg.get("enabled", True) and not benchmark_mode)
    refresh_cached_exports = False
    store = AnalysisStore(output / "analysis.sqlite3")
    profiling_cfg = config.get("profiling", {})
    profiler = PerformanceProfiler(
        output,
        enabled=bool(profiling_cfg.get("enabled", True)),
        sample_interval_seconds=float(profiling_cfg.get("sample_interval_seconds", 5.0)),
        store=store,
    )
    timings: dict[str, Any] = {}
    total_started = time.perf_counter()
    try:
        source_manifest = prepare_source_timeline(source, output, ffmpeg, ffprobe, overwrite, progress_callback)
        if (reclassify or retrack) and previous_manifest != source_manifest.as_dict():
            (output / "source_manifest.json").write_text(json.dumps(previous_manifest, indent=2), encoding="utf-8")
            raise ValueError("Source timeline differs from cached analysis")
        analysis_video = source_manifest
        duration = source_manifest.total_duration_seconds
        if analysis_duration_seconds is not None:
            duration = max(0.1, min(duration, float(analysis_duration_seconds)))
        if verbose:
            print(f"Source: {source}\nFiles: {len(source_manifest.files)}\nDuration: {duration/60:.1f} minutes")
        detection_started = time.perf_counter()
        candidates = store.load_candidates() if config["runtime"]["resume"] and store.get_state("detection_complete", False) else []
        if retrack:
            import sqlite3
            from contextlib import closing
            backup_path = output / "analysis.before-retrack.sqlite3"
            if not store.get_state("detection_complete", False):
                if not backup_path.is_file():
                    raise ValueError("Cached detection is incomplete and no replay backup exists")
                with closing(sqlite3.connect(backup_path)) as backup:
                    backup.backup(store.connection)
                if not store.get_state("detection_complete", False):
                    raise ValueError("Replay backup is incomplete")
            with closing(sqlite3.connect(backup_path)) as backup:
                store.connection.backup(backup)
            store.set_state("detection_complete", False)
            candidates = detect(analysis_video, duration, config, store=store, progress_callback=progress_callback, profiler=profiler)
            store.replace_candidates(candidates)
            store.set_state("preclassification_candidates", [c.as_dict() for c in candidates])
            store.set_state("detection_complete", True)
        elif reclassify:
            if not store.get_state("detection_complete", False):
                raise ValueError("Cached detection is incomplete")
            snapshot = store.get_state("preclassification_candidates")
            if snapshot is None:
                # Legacy caches are usable only if no visual classification was performed.
                candidates = store.load_candidates()
                if any(c.qwen_first_pass_called or c.qwen_raw for c in candidates):
                    raise ValueError("Legacy cache already classified; run full analysis once")
                snapshot = [c.as_dict() for c in candidates]
                store.set_state("preclassification_candidates", snapshot)
            candidates = [Candidate(**item) for item in snapshot]
        elif candidates:
            # Context candidates are postclassification results, not detection
            # candidates. Resume from the original input to avoid stale/duplicate
            # context decisions and stale clips if a new review changes boundaries.
            if context_enabled or (output / "analysis" / "game_context.json").is_file() or any(
                    c.score_breakdown.get("game_context_confirmed") or c.score_breakdown.get("game_context_negative_confirmed")
                    for c in candidates):
                snapshot = store.get_state("preclassification_candidates")
                if snapshot is None:
                    raise ValueError("No preclassification snapshot; run full analysis once")
                candidates = [Candidate(**item) for item in snapshot]
                refresh_cached_exports = True
            if verbose:
                print(f"Resume: using {len(candidates)} cached candidates.")
        else:
            detection_progress = None
            if progress_callback:
                detection_progress = lambda value, message: progress_callback(0.04 + 0.91 * max(0.0, min(1.0, value)), message)
            candidates = detect(analysis_video, duration, config, store=store, progress_callback=detection_progress, profiler=profiler)
            store.replace_candidates(candidates)
            store.set_state("preclassification_candidates", [c.as_dict() for c in candidates])
            store.set_state("detection_complete", True)
        timings["analysis_seconds"] = time.perf_counter() - detection_started
        timings["video_duration_seconds"] = duration
        timings["video_name"] = source.name
        timings["source_type"] = source_manifest.source_type
        timings["source_file_count"] = len(source_manifest.files)
        analysis_seconds = float(timings["analysis_seconds"])
        timings["realtime_factor"] = duration / analysis_seconds if analysis_seconds > 0 else 0.0

        if progress_callback:
            progress_callback(0.96, "Klassifiziere Kandidaten")
        
        classification_started = time.perf_counter()
        visual_debug = output / "debug" / "qwen_inputs"
        if visual_debug.exists():
            shutil.rmtree(visual_debug)
        for candidate in candidates:
            prepare_review_window(candidate, source_manifest, duration)
        qwen_report = output / "analysis" / "qwen_load.json"
        qwen_report.unlink(missing_ok=True)
        try:
            classification_stats = classify(
                analysis_video, candidates, config,
                keeper_lookup=store.keeper_box_at,
                ball_lookup=lambda timestamp: store.ball_box_at(timestamp, minimum_confidence=float(config['keeper'].get('minimum_ball_confidence', .15))),
                debug_dir=visual_debug if config.get("diagnostics", {}).get("enabled", True) else None,
                progress_callback=(lambda i, n, msg: progress_callback(0.96 + (0.01 if context_enabled else 0.02)*i/max(1,n), f"Qwen {i}/{n}: {msg}")) if progress_callback else None,
            )
        except QwenLoadError as exc:
            # Detection and its preclassification snapshot are already durable.
            # Do not publish heuristic-only clips as a successful Qwen run.
            qwen_report.parent.mkdir(parents=True, exist_ok=True)
            qwen_report.write_text(json.dumps(exc.report, indent=2, ensure_ascii=False), encoding="utf-8")
            timings.update(qwen_model_load_failed=1, qwen_status="failed", qwen_load=exc.report,
                           classification_seconds=time.perf_counter() - classification_started)
            store.set_state("qwen_load", exc.report)
            (qwen_report.parent / "performance.json").write_text(
                json.dumps(timings, indent=2, ensure_ascii=False), encoding="utf-8")
            raise RuntimeError(f"{exc}. Details: {qwen_report}. "
                               "Cached detection retained; retry with --reclassify-only --qwen.") from exc
        store.set_state("qwen_load", classification_stats.get("qwen_load", {"status": classification_stats.get("qwen_status", "unknown")}))
        if "qwen_load" in classification_stats:
            qwen_report.parent.mkdir(parents=True, exist_ok=True)
            qwen_report.write_text(json.dumps(classification_stats["qwen_load"], indent=2, ensure_ascii=False), encoding="utf-8")
        timings["classification_seconds"] = time.perf_counter() - classification_started
        timings.update(classification_stats)

        # The independent visual pass uses the complete source timeline rather
        # than existing candidates or a detector/keeper-contact trigger. The
        # contact model has already been released before loading this model.
        context_candidates = []
        context_report = output / "analysis" / "game_context.json"
        if context_enabled:
            context_candidates, context_stats = discover_game_context(
                analysis_video, duration, context_cfg, store.keeper_box_at, context_report,
                progress=(lambda i, n, msg: progress_callback(
                    0.97+0.01*i/max(1,n), f"Spielsituationen {i/max(1,n):.0%} | {msg.removeprefix('Spielsituationen ')}")) if progress_callback else None,
                contact_candidates=candidates,
            )
            timings.update(context_stats)
        else:
            context_report.unlink(missing_ok=True)
            timings["game_context_status"] = "disabled"

        planning_started = time.perf_counter()
        clips_cfg = config["clips"]
        refine_compact_windows(candidates, clips_cfg)
        localization_cfg = clips_cfg.get('action_localization', {})
        if localization_cfg.get('enabled', True):
            plan_action_clips(candidates, ActionEvidence(store.recovery_observations(), localization_cfg), source_manifest, duration, localization_cfg)
        # Context clips have their own action boundaries and longer category
        # margins. Merge only AFTER contact-specific localization/compaction.
        merge_game_context(candidates, context_candidates, source_manifest, duration, context_cfg)
        timings["game_context_merged_candidates"] = sum(
            c.continuation_absorb_reason == "related_game_context_action" for c in candidates)
        timings["game_context_highlights"] = sum(
            c.accepted and bool(c.score_breakdown.get("game_context_confirmed")) for c in candidates)
        clamp_clip_windows_to_sources(candidates, source_manifest, clips_cfg)
        for candidate in candidates:
            enforce_export_window(candidate, source_manifest, duration, bool(clips_cfg.get('allow_cross_source_clips', False)))
        store.replace_candidates(candidates)
        timings["action_windows_repaired"] = sum(bool(c.score_breakdown.get("action_window_repaired")) for c in candidates)
        timings["action_windows_source_limited"] = sum(bool(c.score_breakdown.get("action_window_source_limited")) for c in candidates)

        timings['clip_planning_seconds'] = time.perf_counter() - planning_started
        timings['recovery_cache_hits'] = store.recovery_cache_hits
        timings['recovery_cache_misses'] = store.recovery_cache_misses
        encoder = resolve_encoder(ffmpeg, clips_cfg) if str(clips_cfg.get("mode", "accurate")) != "fast" else "stream_copy"
        timings["encoder"] = encoder
        timings["clip_mode"] = str(clips_cfg.get("mode", "accurate"))
        parallel_jobs = max(1, int(clips_cfg.get("parallel_jobs", 1)))
        timings["parallel_jobs"] = parallel_jobs
        clips_dir = output / "clips"
        rejected_dir = output / "rejected"
        export_rejected = bool(config.get("runtime", {}).get("export_rejected", True)) and not benchmark_mode

        if reclassify or retrack or refresh_cached_exports:
            for directory in (clips_dir, rejected_dir):
                if directory.exists():
                    shutil.rmtree(directory)
            (output / "goalkeeper_highlights.mp4").unlink(missing_ok=True)
        jobs: list[tuple[Path, object]] = []
        accepted: list[Path] = []
        accepted_categories: list[str] = []
        for index, candidate in enumerate(candidates, 1):
            category = re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate.category)[:30]
            if candidate.accepted:
                clip = clips_dir / f"{index:03d}_{candidate.trigger_time:09.2f}_{category}.mp4"
                candidate.clip_path = str(clip)
                accepted.append(clip)
                accepted_categories.append(candidate.category)
                jobs.append((clip, candidate))
            elif export_rejected and not candidate.continuation_absorbed:
                clip = rejected_dir / f"{index:03d}_{candidate.trigger_time:09.2f}_{category}_score{candidate.event_score:.3f}.mp4"
                candidate.clip_path = str(clip)
                jobs.append((clip, candidate))
                reason = clip.with_suffix(".json")
                reason.parent.mkdir(parents=True, exist_ok=True)
                reason.write_text(json.dumps(candidate.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

        clip_started = time.perf_counter()
        def create(job: tuple[Path, object]) -> Path:
            clip, candidate = job
            if not clip.exists() or overwrite:
                cut_virtual_clip(ffmpeg, source_manifest, clip, candidate.start, candidate.end, clips_cfg, None if encoder == "stream_copy" else encoder)
            return clip

        if jobs and not benchmark_mode:
            with ThreadPoolExecutor(max_workers=parallel_jobs, thread_name_prefix="ffmpeg-clip") as executor:
                futures = [executor.submit(create, job) for job in jobs]
                completed_jobs = 0
                for future in as_completed(futures):
                    future.result()
                    completed_jobs += 1
                    if progress_callback:
                        progress_callback(0.98 + 0.009 * completed_jobs / max(1, len(futures)), f"Erstelle Clips {completed_jobs}/{len(futures)}")
        timings["clip_creation_seconds"] = time.perf_counter() - clip_started

        final = output / "goalkeeper_highlights.mp4"
        concat_started = time.perf_counter()
        if accepted and (not final.exists() or overwrite) and not benchmark_mode:
            if progress_callback:
                progress_callback(0.99, "Füge Highlights zusammen")
            concatenate_highlights(
                ffmpeg, accepted, accepted_categories, final, output, clips_cfg,
                config.get("highlights_complete", {}), None if encoder == "stream_copy" else encoder, ffprobe,
            )
        timings["concat_seconds"] = time.perf_counter() - concat_started
        timings["accepted"] = len(accepted)
        timings["postclassification_candidates"] = len(candidates)
        timings["rejected"] = len(candidates) - len(accepted)
        
        # Routing stats
        timings["routing_high"] = sum(1 for c in candidates if c.routing_category == "HIGH")
        timings["routing_medium"] = sum(1 for c in candidates if c.routing_category == "MEDIUM")
        timings["routing_low"] = sum(1 for c in candidates if c.routing_category == "LOW")
        timings["directly_accepted"] = sum(1 for c in candidates if c.routing_category == "HIGH" and c.accepted)
        timings["early_rejected"] = sum(1 for c in candidates if c.routing_category == "LOW" and not c.accepted)
        timings["qwen_first_pass"] = sum(1 for c in candidates if c.qwen_first_pass_called)
        timings["qwen_second_pass"] = sum(1 for c in candidates if c.qwen_second_pass_called)
        timings["qwen_saved"] = sum(1 for c in candidates if c.qwen_second_pass_rescued)
        timings["recovery_candidates"] = sum(1 for c in candidates if c.recovery_candidate)
        
        # Calculate saved calls
        total_candidates = len(candidates)
        if total_candidates > 0:
            saved_calls = timings["routing_high"] + timings["routing_low"]
            timings["qwen_calls_saved"] = saved_calls
        else:
            timings["qwen_calls_saved"] = 0

        timings["total_seconds"] = time.perf_counter() - total_started

        keeper_detection = store.get_state("keeper_detection", {})
        detection_stats = store.get_state("detection_stats", {})
        decoder_stats = store.get_state("decoder_stats", {})
        precision_stats = store.get_state("precision", {})
        if isinstance(decoder_stats, dict):
            timings["decoder_read_recoveries"] = int(decoder_stats.get("read_recoveries", 0))
        if isinstance(detection_stats, dict):
            timings["raw_candidates"] = int(detection_stats.get("raw_candidates", len(candidates)))
            timings["final_candidates"] = int(detection_stats.get("final_candidates", len(candidates)))
            timings["merged_candidates"] = int(detection_stats.get("merged_candidates", 0))
            interactive_wait_seconds = float(detection_stats.get("interactive_wait_seconds", 0.0) or 0.0)
            timings["interactive_wait_seconds"] = interactive_wait_seconds
            if interactive_wait_seconds > 0.0:
                timings["analysis_seconds"] = max(0.0, float(timings["analysis_seconds"]) - interactive_wait_seconds)
                analysis_seconds = float(timings["analysis_seconds"])
                timings["realtime_factor"] = duration / analysis_seconds if analysis_seconds > 0 else 0.0
            timings["keeper_selection_timed"] = bool(detection_stats.get("keeper_selection_timed", False))
        else:
            timings["raw_candidates"] = len(candidates)
            timings["final_candidates"] = len(candidates)
            timings["merged_candidates"] = 0
            timings["interactive_wait_seconds"] = 0.0
            timings["keeper_selection_timed"] = False
        if isinstance(keeper_detection, dict):
            timings["keeper_label"] = str(keeper_detection.get("keeper_label", "Keeper #1"))
            timings["keeper_confidence"] = float(keeper_detection.get("stabilized_confidence", keeper_detection.get("confidence", 0.0)))
            timings["keeper_reidentifications"] = int(keeper_detection.get("reidentification_count", 0))
            timings["keeper_selection_mode"] = str(keeper_detection.get("method", "unknown"))
            if "selection_timed" in keeper_detection:
                timings["keeper_selection_timed"] = bool(keeper_detection.get("selection_timed", False))
        if isinstance(precision_stats, dict):
            timings["requested_fp16"] = bool(precision_stats.get("requested_fp16", False))
            timings["effective_fp16"] = bool(precision_stats.get("effective_fp16", False))
            timings["fp16_fallback_reason"] = precision_stats.get("fp16_fallback_reason")
            timings["requested_precision"] = str(precision_stats.get("requested_precision", "FP32"))
            timings["effective_precision"] = str(precision_stats.get("effective_precision", "FP32"))
            timings["requested_backend"] = str(precision_stats.get("requested_backend", "pytorch"))
            timings["effective_backend"] = str(precision_stats.get("effective_backend", "pytorch"))
            timings["backend_fallback_reason"] = precision_stats.get("backend_fallback_reason")
            timings["model_format"] = str(precision_stats.get("model_format", "pytorch"))
            timings["engine_cached"] = bool(precision_stats.get("engine_cached", False))
            timings["engine_build_seconds"] = float(precision_stats.get("engine_build_seconds", 0.0) or 0.0)
            timings["backend_load_seconds"] = float(precision_stats.get("backend_load_seconds", 0.0) or 0.0)
            timings["backend_warmup_seconds"] = float(precision_stats.get("backend_warmup_seconds", 0.0) or 0.0)
            timings["cuda_available"] = bool(precision_stats.get("cuda_available", False))
            timings["device"] = str(precision_stats.get("device", ""))
            timings["gpu_name"] = str(precision_stats.get("gpu_name", ""))
            timings["tensorrt_version"] = str(precision_stats.get("tensorrt_version", ""))
            timings["onnxruntime_version"] = str(precision_stats.get("onnxruntime_version", ""))
            timings["onnx_execution_provider"] = str(precision_stats.get("onnx_execution_provider", ""))
            timings["python_version"] = str(precision_stats.get("python_version", ""))
        write_reports(output, candidates, timings, keeper_detection if isinstance(keeper_detection, dict) else {})
        if bool(config.get("diagnostics", {}).get("enabled", True)) and not benchmark_mode:
            debug_archive = create_debug_package(
                output, candidates, timings,
                keeper_detection if isinstance(keeper_detection, dict) else {},
                config, store,
            )
            timings["debug_package"] = str(debug_archive)
        if progress_callback:
            progress_callback(1.0, f"Fertig: {len(accepted)} Szenen")
        if verbose:
            print(
                f"Finished: {len(accepted)} accepted scenes. Output: {output}\n"
                f"FFmpeg: {timings['clip_creation_seconds']:.1f}s clips, {timings['concat_seconds']:.1f}s concat, "
                f"encoder={encoder}, mode={timings['clip_mode']}, jobs={parallel_jobs}"
            )
        return {"output": str(output), **timings}
    finally:
        profiler.finish({"video": str(source), "output": str(output), **timings})
        store.close()
