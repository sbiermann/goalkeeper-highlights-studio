from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

# OpenCV reads this during backend initialization. Set it before importing the pipeline.
os.environ["OPENCV_FFMPEG_READ_ATTEMPTS"] = os.environ.get("GOALKEEPER_OPENCV_READ_ATTEMPTS", "65536")

from .benchmark import run_benchmark
from .config import load_config
from .pipeline import run
from .video import rebuild_highlights_from_existing_clips, require_tool, set_verbose
from .sources import discover_video_files
from . import __version__


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--frame-stride", type=int)
    p.add_argument("--decoder", choices=["pyav", "opencv"])
    p.add_argument("--backend", choices=["pytorch", "tensorrt", "onnx"])
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Goalkeeper video analysis and reproducible benchmarks.")
    sub = p.add_subparsers(dest="command")

    analyze = sub.add_parser("analyze", help="Run the complete analysis pipeline")
    _common(analyze)
    analyze.add_argument("--overwrite", action="store_true")
    analyze.add_argument("--reassociate-persons", action="store_true", help="Rebuild person IDs from cached boxes during retracking")
    analyze.add_argument("--retrack-only", action="store_true", help="Replay cached detections without YOLO inference")
    analyze.add_argument("--reclassify-only", action="store_true", help="Reuse cached detection and regenerate clips")
    analyze.add_argument("--qwen", action=argparse.BooleanOptionalAction, default=None)
    analyze.add_argument("--qwen-precision", choices=["auto", "4bit", "fp16", "bf16"], help="Exact Qwen CUDA precision; auto retains the configured fallback")
    analyze.add_argument("--qwen-confirmed-actions", type=Path, help="JSON file of manually labeled action windows; isolated Qwen review")
    analyze.add_argument("--qwen-input-audit", action="store_true", help="Isolated visual input/prompt A/B on cached detection (BF16 by default)")
    analyze.add_argument("--qwen-reference-labels", type=Path, help="Confirmed labels for identical snapshot candidates in Qwen evidence audit")
    analyze.add_argument("--qwen-evidence-audit", action="store_true", help="Isolated P0 ball-track, ROI, resolution and two-stage evidence experiment")
    analyze.add_argument("--qwen-audit-indices", nargs="+", type=int, help="1-based preclassification candidate numbers for either Qwen audit; default: three distributed visual-review candidates")
    analyze.add_argument("--football-review", action="store_true", help="Read-only four-category football review of cached candidates or time ranges")
    analyze.add_argument("--football-range", nargs=2, type=float, action="append", metavar=("START","END"), help="Global seconds; repeat for multiple ranges")
    analyze.add_argument("--football-variants", nargs="+", choices=["all","baseline","video","dense-6","dense-12","highres","detail","evidence","combined","bf16"], help="Controlled read-only football review variants; default baseline, or use all")
    analyze.add_argument("--vlm-compare", action="store_true", help="Compare local vision-language checkpoints on identical cached-source frames and native video input")
    analyze.add_argument("--vlm-frame-count", type=int, choices=[8,12,16], help="Frames per uniform comparison sequence (default: 12)")
    analyze.add_argument("--vlm-ball-model", help="Optional local football-trained YOLO weights for native tiled diagnostic ball search")
    analyze.add_argument("--vlm-models", nargs="+", choices=["qwen25-3b","qwen3-4b","qwen3-8b","qwen35-9b","internvl35-8b","cosmos2-8b"], help="Subset of VLM comparison profiles; defaults to all six")
    analyze.add_argument("--qwen-compare", action="store_true", help="Compare 4-bit/FP16/BF16 on cached detection without exporting clips (requires --reclassify-only)")
    analyze.add_argument("--qwen-structured-output", action=argparse.BooleanOptionalAction, default=None,
                         help="Enable/disable constrained JSON generation")
    analyze.add_argument("--max-candidates", type=int)
    analyze.add_argument("--ffmpeg", default="ffmpeg")
    analyze.add_argument("--ffprobe", default="ffprobe")
    analyze.add_argument("--profiling", action=argparse.BooleanOptionalAction, default=None)
    analyze.add_argument("--profiling-interval", type=float)
    analyze.add_argument("--export-rejected", action=argparse.BooleanOptionalAction, default=None, help="Export rejected clips (default: enabled; use --no-export-rejected to disable)")
    analyze.add_argument("--clip-mode", choices=["accurate", "fast"], help="accurate re-encodes frame-exact clips; fast uses keyframe stream copy")
    analyze.add_argument("--encoder", help="Video encoder: auto, h264_nvenc, libx264, ...")
    analyze.add_argument("--parallel-jobs", type=int, help="Number of parallel FFmpeg clip jobs")
    analyze.add_argument("--verbose", action="store_true", help="Show detailed detector, profiler and FFmpeg output")
    analyze.add_argument("--only-last-source", action="store_true", help="When VIDEO is a directory, analyze only the naturally sorted final source file")
    analyze.add_argument("--duration", type=float, help="Analyze only the first N seconds (default: full source)")
    analyze.add_argument(
        "--rebuild-highlights-only",
        action="store_true",
        help="Rebuild only goalkeeper_highlights.mp4 from existing clips; skip detection, classification and clip extraction",
    )

    math_review = sub.add_parser("math-review", help="Compare mathematical ball/action evidence with cached heuristic and Qwen results")
    math_review.add_argument("video", type=Path, metavar="ANALYSIS_DIR")
    math_review.add_argument("--indices", nargs="+", type=int, help="1-based snapshot candidates; defaults to Qwen report selection or all candidates")
    math_review.add_argument("--qwen-report", type=Path, help="Existing football-review report.json; no model inference")
    math_review.add_argument("--four-categories", action="store_true", help="Scan every cached source for A/B/C/D using saved pitch calibration")
    math_review.add_argument("--calibrate", action="store_true", help="Mark zones per camera and run --four-categories (requires --source)")
    math_review.add_argument("--score-review", action="store_true", help="Score each source continuously and search uncovered activity with --source")
    math_review.add_argument("--action-review", action="store_true", help="Plan clips by action and separate uncertain evidence (implies --four-categories)")
    math_review.add_argument("--review-clips", action="store_true", help="Export separate proposed clips (requires --four-categories and --source)")
    math_review.add_argument("--diagnostic-video", action="store_true", help="Render selected trajectory overlays (requires --source)")
    math_review.add_argument("--refresh-cache", action="store_true", help="Repeat the selected native scans (requires --source)")
    math_review.add_argument("--full-timeline", action="store_true", help="Also search the entire cached timeline independently of existing candidates")
    math_review.add_argument("--source", type=Path, help="Optional original source for native tiled ball redetection; no retracking")
    math_review.add_argument("--ball-model", help="Local ball detector checkpoint for --source (default: yolo11s.pt)")

    debug = sub.add_parser("debug-export", help="Package existing diagnostics without analysis")
    debug.add_argument("video", type=Path)
    debug.add_argument("--output", type=Path, help="Existing analysis output directory")
    debug.add_argument("--compact", action=argparse.BooleanOptionalAction, default=True)

    benchmark = sub.add_parser("benchmark", help="Run short, reproducible performance benchmark without clip export")
    _common(benchmark)
    benchmark.add_argument("--duration", type=float, default=300.0)
    benchmark.add_argument("--start", type=float, default=0.0)
    benchmark.add_argument("--baseline", type=Path, help="Path to baseline benchmark.json for before/after diff")
    benchmark.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False, help="Enable YOLO FP16 for controlled A/B benchmark")
    benchmark.add_argument("--track-path", choices=["legacy", "optimized"], default="legacy", help="Tracking path (optimized is a compatibility alias for the public legacy path)")
    benchmark.add_argument("--decoder-mode", choices=["legacy", "prefetch"], default="prefetch", help="Select OpenCV decoder execution mode for A/B benchmark")
    benchmark.add_argument("--decoder-prefetch-queue-size", type=int, default=4, help="Bounded queue size for decoder prefetch mode")
    benchmark.add_argument("--imgsz", type=int, help="Override YOLO inference image size for benchmark run")
    benchmark.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable TF32 matmul path for benchmark run")
    benchmark.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable cuDNN benchmark for benchmark run")
    benchmark.add_argument("--ffmpeg", default="ffmpeg")
    benchmark.add_argument("--ffprobe", default="ffprobe")
    return p


def _legacy_args(argv: list[str]) -> list[str]:
    if argv and argv[0] not in {"analyze", "benchmark", "debug-export", "math-review", "-h", "--help"}:
        return ["analyze", *argv]
    return argv


class TerminalProgress:
    """Single-line, user-facing progress display without tqdm internals."""

    def __init__(self, width: int = 32) -> None:
        self.width = width
        self.started = time.monotonic()
        self.last_length = 0
        self.closed = False

    @staticmethod
    def _format_seconds(seconds: float | None) -> str:
        if seconds is None or seconds < 0 or seconds == float("inf"):
            return "--:--"
        seconds = int(round(seconds))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def update(self, value: float, message: str) -> None:
        if self.closed:
            return
        value = max(0.0, min(1.0, value))
        percent = int(round(value * 100))
        filled = int(round(self.width * value))
        bar = "█" * filled + "░" * (self.width - filled)

        phase = "Analyse"
        details: list[str] = []
        if message.startswith("Prüfe Quelldateien"):
            phase = "Quellen"
            match = re.search(r"(\d+)/(\d+)", message)
            if match:
                details.append(f"{match.group(1)}/{match.group(2)} Dateien")
        elif message.startswith("Virtuelle Timeline"):
            phase = "Timeline"
            details.append(message.split(":", 1)[-1].strip())
        elif message.startswith("Erstelle Clips"):
            phase = "Clips"
            match = re.search(r"(\d+)/(\d+)", message)
            if match:
                details.append(f"{match.group(1)}/{match.group(2)}")
        elif message.startswith("Füge Highlights"):
            phase = "Gesamtvideo"
        elif message.startswith("Debug-Export "):
            phase = "Debug-Export"
            details.append(message.split(" ", 1)[1])
        elif message.startswith("Qwen "):
            phase = "Qwen"
            details.append(message[5:])
        elif message.startswith("Spielsituationen "):
            phase = "Spielszenen"
            match = re.match(r"Spielsituationen (\d+)% \| (.*)", message)
            if match:
                percent = max(0, min(100, int(match.group(1))))
                filled = int(round(self.width * percent / 100))
                bar = "█" * filled + "░" * (self.width - filled)
                details.append(match.group(2))
        elif message.startswith("Klassifiziere"):
            phase = "Auswahl"
        elif message.startswith("Fertig"):
            phase = "Fertig"
        else:
            match = re.search(
                r"(?P<current>[0-9.]+)/(?P<total>[0-9.]+) min, "
                r"(?P<rate>[0-9.]+)x realtime, raw candidates: (?P<candidates>\d+)",
                message,
            )
            if match:
                current = float(match.group("current"))
                total = float(match.group("total"))
                rate = float(match.group("rate"))
                candidates = int(match.group("candidates"))
                remaining_seconds = ((total - current) * 60 / rate) if rate > 0 else None
                details.extend([
                    f"{current:.1f}/{total:.1f} min",
                    f"ETA {self._format_seconds(remaining_seconds)}",
                    f"Kandidaten {candidates}",
                    f"{rate:.2f}x",
                ])
            elif "Torwarterkennung" in message:
                phase = "Torwart"

        text = f"{phase:<11} {bar} {percent:3d}%"
        if details:
            text += " | " + " | ".join(details)
        padding = " " * max(0, self.last_length - len(text))
        print("\r" + text + padding, end="", flush=True)
        self.last_length = len(text)

    def close(self) -> None:
        if not self.closed:
            print()
            self.closed = True


def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _print_summary(summary: dict[str, object]) -> None:
    width = 64
    accepted = int(summary.get("accepted", 0))
    rejected = int(summary.get("rejected", 0))
    raw_candidates = int(summary.get("raw_candidates", accepted + rejected))
    merged_candidates = int(summary.get("merged_candidates", max(0, raw_candidates - accepted - rejected)))
    keeper_label = str(summary.get("keeper_label", "Keeper #1"))
    keeper_confidence = float(summary.get("keeper_confidence", 0.0))
    keeper_reids = int(summary.get("keeper_reidentifications", 0))
    realtime = float(summary.get("realtime_factor", 0.0))

    print("\n" + "=" * width)
    print("Analyse abgeschlossen")
    print("=" * width)

    print("\nVideo")
    print(f"  {summary.get('video_name', '–')}")
    source_count = int(summary.get("source_file_count", 1))
    if source_count > 1:
        print(f"  Quelldateien:        {source_count}")

    print("\nErgebnis")
    print(f"  Kandidaten:          {raw_candidates}")
    print(f"  Highlights:          {accepted}")
    print(f"  Verworfen:           {rejected}")
    print(f"  Zusammengeführt:     {merged_candidates}")
    if summary.get("action_windows_repaired"):
        print(f"  Aktionsfenster korrigiert: {summary['action_windows_repaired']}")
    if summary.get("action_windows_source_limited"):
        print(f"  Durch Quellgrenze begrenzt: {summary['action_windows_source_limited']}")


    print("\nTorwart")
    print(f"  Identität:           {keeper_label}")
    print(f"  Konfidenz:           {keeper_confidence * 100:.0f} %")
    print(f"  Re-Identifikationen: {keeper_reids}")
    print(f"  Auswahl:             {summary.get('keeper_selection_mode', '–')}")

    print("\nQwen")
    print(f"  Status:              {summary.get('qwen_status', 'unknown')}")
    if summary.get("qwen_effective_mode"):
        print(f"  Lade-Modus:          {summary['qwen_effective_mode']}")
    print(f"  Visuelle Prüfungen:  {summary.get('qwen_reviews_completed', 0)}")
    if "qwen_valid_reviews" in summary:
        print(f"  Gültig / eindeutig:  {summary['qwen_valid_reviews']} / {summary['qwen_decisive_reviews']}")
        print(f"  Ungültige Antworten: {summary['qwen_invalid_reviews']}")
        print(f"  Geänderte Entscheidungen: {summary['qwen_decisions_changed']}")
        print(f"  Erkannte Generierungsschleifen: {summary['qwen_generation_loops']}")
        modes = summary.get("qwen_generation_modes", {})
        print(f"  JSON-Modi:           {modes}")
    if summary.get("qwen_review_errors"):
        print(f"  Prüfungsfehler:      {summary['qwen_review_errors']} (siehe Diagnose)")


    if "game_context_status" in summary:
        print("\nTorwartrelevante Spielsituationen")
        print(f"  Status:              {summary['game_context_status']}")
        if summary["game_context_status"] != "disabled":
            print(f"  Suchfenster:         {summary.get('game_context_windows_total', 0)}")
            print(f"  Highlights:          {summary.get('game_context_highlights', 0)}")
            print(f"  Zusammengeführt:     {summary.get('game_context_merged_candidates', 0)}")
            print(f"  Irrelevant verworfen: {len(summary.get('game_context_irrelevant_candidates_rejected', []))}")
            print(f"  Fensterstatus:       {summary.get('game_context_window_status_counts', {})}")
            print(f"  Diagnose:            {Path(summary['output']) / 'analysis' / 'game_context.json'}")

    print("\nLeistung")
    print(f"  Analysezeit:         {_format_duration(float(summary['analysis_seconds']))}")
    print(f"  Geschwindigkeit:     {realtime:.2f}× Echtzeit")
    print(f"  Gesamtzeit:          {_format_duration(float(summary['total_seconds']))}")

    recoveries = int(summary.get("decoder_read_recoveries", 0))
    if recoveries:
        print("\nHinweise")
        print(f"  Decoder-Neustarts:   {recoveries}")
        print("  Die Analyse wurde nach Lesefehlern automatisch fortgesetzt.")

    print("\nFFmpeg")
    print(f"  Clip-Erstellung:     {_format_duration(float(summary['clip_creation_seconds']))}")
    print(f"  Zusammenfügen:       {_format_duration(float(summary['concat_seconds']))}")
    print(f"  Encoder:             {summary['encoder']}")
    print(f"  Clip-Modus:          {summary['clip_mode']}")
    print(f"  Parallele Jobs:      {summary['parallel_jobs']}")

    print("\nErstellt")
    print("  ✓ Einzelclips")
    print("  ✓ Rejected-Clips")
    print("  ✓ Gesamtvideo")
    print("  ✓ HTML-Report")
    print("  ✓ CSV/JSON-Auswertung")
    print("  ✓ Analyse-Datenbank")

    print("\nAusgabeverzeichnis")
    print(f"  {summary['output']}")
    print("=" * width)


def main() -> int:
    args = parser().parse_args(_legacy_args(sys.argv[1:]))
    if not args.command:
        parser().print_help()
        return 2
    video = args.video.expanduser().resolve()
    if args.command == "math-review":
        from .math_review import math_review
        progress = TerminalProgress()
        try:
            if args.ball_model and not args.source:
                raise ValueError("--ball-model requires --source")
            report = math_review(video, indices=args.indices, qwen_report=args.qwen_report,
                                 source=args.source, ball_model=args.ball_model or "yolo11s.pt", full_timeline=args.full_timeline,
                                 diagnostic_video=args.diagnostic_video, refresh_cache=args.refresh_cache,
                                 four_categories=args.four_categories, calibrate=args.calibrate,
                                 review_clips=args.review_clips, action_review=args.action_review, score_review=args.score_review,
                                 progress=progress.update)
        except Exception as exc:
            print(f"\nFEHLER: {exc}", file=sys.stderr)
            return 1
        finally:
            progress.close()
        for scene in report["scenes"]:
            result = scene["math"]
            baseline = scene["heuristic"]
            print(f"  {scene['candidate']:03d}: Heuristik={baseline['accepted']} ({baseline['category']}) | "
                  f"Mathematik={result['status']}, Aktionen={len(result['actions'])}, "
                  f"Ball+Keeper={result['usable_coverage']:.1%}")
            if "math_native" in scene:
                native = scene["math_native"]
                print(f"       Native Ball-Suche: {native['status']}, Aktionen={len(native['actions'])}, "
                      f"Ball+Keeper={native['usable_coverage']:.1%}, Scan={scene['native_search']['status']}")
            elif "native_search" in scene:
                print(f"       Native Ball-Suche fehlgeschlagen: {scene['native_search']['error']}")
            motion = scene.get("global_native",scene["global_cached"])
            print(f"       Globale Bahn: {motion['status']}, Aktionen={len(motion['actions'])}, "
                  f"Original separat={len(motion['preserved_original_actions'])}, "
                  f"Cache-Treffer={scene.get('native_search',{}).get('cache_hit',False)}")
            if "video_error" in scene:
                print(f"       Video: {scene['video_error']}",file=sys.stderr)
        if "football" in report:
            print("A/B/C/D – Vorschläge je Kategorie:",report["football"]["counts"])
        if args.score_review:
            sources = report["football"]["sources"]
            clips = [g for src in sources for g in src["proposals"]]
            print(f"Score-Review: {len(clips)} Clips, davon {sum(g['score_only'] for g in clips)} zusätzlich")
            previous = report["football"].get("previous_review", {})
            if previous.get("status") == "compared":
                missing = sum(g["status"] == "missing" for g in previous["lost"])
                print(f"Vergleich: {len(previous['added'])} neu, "
                      f"{len(previous['lost']) - missing} zurückgestellt, {missing} entfallen")
            else:
                print("Kein vergleichbarer früherer Score-Review vorhanden.")
        print(f"Mathematik-Report: {report['report']}")
        return int(report["status"]!="completed")
    if args.command == "debug-export":
        from .diagnostics import export_split_debug_archives
        output = args.output.expanduser().resolve() if args.output else (video if (video / "debug").is_dir() else video.with_name(video.stem + "_goalkeeper_highlights"))
        progress = TerminalProgress()
        try:
            archives = export_split_debug_archives(output, compact=args.compact, progress=lambda i,n: progress.update(i/max(1,n), f"Debug-Export {i}/{n}"))
        except Exception as exc:
            print(f"\nFEHLER: {exc}", file=sys.stderr)
            return 1
        finally:
            progress.close()
        for archive in archives:
            print(f"Debug-ZIP: {archive} ({archive.stat().st_size / 1_000_000:.1f} MB)")
        return 0
    if not video.exists():
        print(f"Source not found: {video}", file=sys.stderr)
        return 2
    cfg = load_config(args.config)
    if args.frame_stride is not None:
        cfg["yolo"]["frame_stride"] = max(1, args.frame_stride)
    if args.decoder:
        cfg.setdefault("decoder", {})["backend"] = args.decoder
    if args.backend:
        cfg.setdefault("yolo", {})["backend"] = str(args.backend).strip().lower()
    original_video = video
    if args.command == "analyze" and getattr(args, "only_last_source", False):
        if not video.is_dir():
            print("--only-last-source requires a directory source.", file=sys.stderr)
            return 2
        ordered_sources = discover_video_files(video)
        video = ordered_sources[-1]
        print(f"Nur letzte Quelldatei: {video.name}")

    if args.output:
        output = args.output.expanduser().resolve()
    elif args.command == "benchmark":
        output = video.with_name(video.stem + "_goalkeeper_benchmark")
    elif getattr(args, "only_last_source", False):
        output = original_video.with_name(original_video.stem + "_last_source_goalkeeper_highlights")
    else:
        output = video.with_name(video.stem + "_goalkeeper_highlights")
    try:
        if args.command == "benchmark":
            report = run_benchmark(
                video,
                output,
                cfg,
                duration_seconds=max(1.0, float(args.duration)),
                start_seconds=max(0.0, float(args.start)),
                baseline_path=args.baseline.expanduser().resolve() if args.baseline else None,
                fp16=bool(args.fp16),
                track_path=str(args.track_path),
                decoder_mode=str(args.decoder_mode),
                decoder_prefetch_queue_size=max(1, int(args.decoder_prefetch_queue_size)),
                backend=str(args.backend),
                image_size=int(args.imgsz) if args.imgsz else None,
                tf32=args.tf32,
                cudnn_benchmark=args.cudnn_benchmark,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
            )
            print(f"Benchmark written to: {output / 'benchmark'}")
            print(f"  Analysezeit: {report['analysis_seconds']:.2f}s")
            print(f"  FPS: {report['processed_fps']:.2f}")
            print(f"  Echtzeitfaktor: {report['realtime_factor']:.2f}x")
            print(f"  Candidates/Accepted/Rejected: {report['candidates']}/{report['accepted']}/{report['rejected']}")
            print(f"  Keeper: {report['keeper']}")
            diff = report.get("baseline_diff")
            if isinstance(diff, dict):
                print(f"  Diff zur Baseline: {diff.get('improvement_percent', 0.0):.2f}%")
        else:
            if (args.football_range or args.football_variants) and not args.football_review:
                raise ValueError("--football-range and --football-variants require --football-review")
            if args.football_review:
                if (not args.reclassify_only or args.overwrite or args.retrack_only or args.rebuild_highlights_only
                        or args.duration is not None or args.only_last_source or args.qwen is False
                        or args.qwen_compare or args.qwen_input_audit or args.qwen_evidence_audit or args.vlm_compare
                        or args.qwen_confirmed_actions or args.qwen_reference_labels or args.reassociate_persons
                        or args.qwen_precision is not None or args.qwen_structured_output is not None
                        or args.vlm_models or args.vlm_frame_count is not None or args.vlm_ball_model):
                    raise ValueError("--football-review requires isolated --reclassify-only")
                from .football_review import football_review
                progress = TerminalProgress()
                try:
                    report = football_review(video, output, cfg, indices=args.qwen_audit_indices,
                        ranges=args.football_range, variants=args.football_variants, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, progress=progress.update)
                finally:
                    progress.close()
                print(f"Football review: {report['status']} — {report['report']}")
                for name, result in report["variants"].items():
                    counts = result.get("counts", {})
                    print(f"  {name}: {result['status']} | highlights={counts.get('highlight', 0)}, "
                          f"none={counts.get('none', 0)}, unknown={counts.get('unknown', 0)}")
                return int(report["status"] != "completed")
            if sum((args.qwen_input_audit,args.qwen_evidence_audit,args.vlm_compare))>1:
                raise ValueError("Choose only one visual audit")
            if (args.vlm_models or args.vlm_frame_count is not None or args.vlm_ball_model) and not args.vlm_compare:
                raise ValueError("VLM model, frame-count and ball-model options require --vlm-compare")
            if args.vlm_compare and (not args.reclassify_only or args.qwen_precision is not None
                    or args.qwen_confirmed_actions or args.reassociate_persons):
                raise ValueError("--vlm-compare requires --reclassify-only and controls its own model precision")
            if args.qwen_reference_labels and (not (args.qwen_evidence_audit or args.vlm_compare) or args.qwen_confirmed_actions):
                raise ValueError("--qwen-reference-labels requires --qwen-evidence-audit or --vlm-compare without --qwen-confirmed-actions")
            if args.qwen_audit_indices is not None and not (args.qwen_input_audit or args.qwen_evidence_audit or args.vlm_compare):
                raise ValueError("--qwen-audit-indices requires a Qwen audit")
            if (args.qwen_input_audit or args.qwen_evidence_audit or args.vlm_compare) and (args.qwen_compare or args.overwrite or args.qwen is False
                    or args.retrack_only or args.rebuild_highlights_only or args.duration is not None
                    or args.only_last_source or args.qwen_structured_output is not None):
                raise ValueError("Qwen input audit is isolated and controls its own output constraints")
            if args.qwen_confirmed_actions and (args.qwen_compare or args.overwrite or args.qwen is False
                    or args.retrack_only or args.rebuild_highlights_only or args.duration is not None):
                raise ValueError("Confirmed-action review is isolated; do not combine with other execution modes")
            if args.reassociate_persons and not args.retrack_only:
                raise ValueError("--reassociate-persons requires --retrack-only")
            if args.retrack_only:
                cfg.setdefault("runtime", {})["reassociate_persons"] = args.reassociate_persons
                if args.reclassify_only or args.overwrite or args.rebuild_highlights_only or args.duration is not None:
                    raise ValueError("--retrack-only requires a complete existing analysis")
                cfg.setdefault("runtime", {})["retrack_only"] = True
            if args.reclassify_only and (args.overwrite or args.rebuild_highlights_only or args.duration is not None):
                raise ValueError("--reclassify-only requires an existing full analysis and cannot be combined with overwrite, duration or rebuild")
            if args.reclassify_only:
                cfg.setdefault("runtime", {})["reclassify_only"] = True
            if args.qwen is not None:
                cfg["qwen"]["enabled"] = args.qwen
            if args.qwen_precision is not None:
                cfg["qwen"]["precision"] = args.qwen_precision
            if args.qwen_structured_output is not None:
                cfg["qwen"]["structured_output"] = args.qwen_structured_output
            if args.qwen_compare and (not args.reclassify_only or args.qwen is False or args.qwen_precision is not None):
                raise ValueError("--qwen-compare requires --reclassify-only, without --no-qwen or --qwen-precision")

            if args.max_candidates is not None:
                cfg["clips"]["max_candidates"] = max(0, args.max_candidates)
            if args.profiling is not None:
                cfg.setdefault("profiling", {})["enabled"] = args.profiling
            if args.profiling_interval is not None:
                cfg.setdefault("profiling", {})["sample_interval_seconds"] = max(0.5, args.profiling_interval)
            if args.export_rejected is not None:
                cfg.setdefault("runtime", {})["export_rejected"] = args.export_rejected
            if args.clip_mode is not None:
                cfg.setdefault("clips", {})["mode"] = args.clip_mode
            if args.encoder is not None:
                cfg.setdefault("clips", {})["encoder"] = args.encoder
            if args.parallel_jobs is not None:
                cfg.setdefault("clips", {})["parallel_jobs"] = max(1, args.parallel_jobs)
            cfg.setdefault("runtime", {})["verbose_console"] = bool(args.verbose)

            if args.rebuild_highlights_only:
                set_verbose(bool(args.verbose))
                require_tool(args.ffmpeg)
                require_tool(args.ffprobe)
                final = rebuild_highlights_from_existing_clips(
                    args.ffmpeg, output, cfg["clips"], cfg.get("highlights_complete", {}), args.ffprobe
                )
                print(f"Gesamtvideo neu erstellt: {final}")
                return 0

            if video.is_dir():
                ordered_sources = discover_video_files(video)
                print("\nQuellreihenfolge")
                for index, source_file in enumerate(ordered_sources, 1):
                    print(f"  {index}. {source_file.name}")
                print()

            if args.vlm_compare:
                from .vlm_compare import compare_models
                progress = TerminalProgress()
                try:
                    comparison=compare_models(video,output,cfg,models=args.vlm_models,indices=args.qwen_audit_indices,
                        references=args.qwen_reference_labels,frame_count=args.vlm_frame_count or 12,ball_model=args.vlm_ball_model,ffmpeg=args.ffmpeg,ffprobe=args.ffprobe,progress=progress.update)
                finally:
                    progress.close()
                print(f"VLM Model Comparison: {comparison['status']} — {comparison['report']}")
                return int(comparison["status"]!="completed")

            if args.qwen_evidence_audit:
                from .qwen_evidence_audit import audit_evidence
                progress = TerminalProgress()
                try:
                    audit = audit_evidence(video, output, cfg, indices=args.qwen_audit_indices,
                                           labels=args.qwen_confirmed_actions, references=args.qwen_reference_labels,
                                           ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, progress=progress.update)
                finally:
                    progress.close()
                print(f"Qwen Evidence Audit: {audit['status']} — {audit['report']}")
                for archive in audit["archives"]:
                    print(f"Audit-ZIP: {archive}")
                return int(audit["status"] != "completed")

            if args.qwen_input_audit:
                from .qwen_input_audit import audit_qwen
                progress = TerminalProgress()
                try:
                    audit = audit_qwen(video, output, cfg, indices=args.qwen_audit_indices,
                                      labels=args.qwen_confirmed_actions, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
                                      progress=progress.update)
                finally:
                    progress.close()
                print(f"Qwen Input Audit: {audit['status']} — {audit['archive']}")
                return int(audit["status"] != "completed")

            if args.qwen_confirmed_actions:
                if args.qwen_compare or args.overwrite or args.qwen is False or args.retrack_only or args.rebuild_highlights_only:
                    raise ValueError("Confirmed-action review is isolated; do not combine with other execution modes")
                from .qwen_manual import review_confirmed_actions
                report = review_confirmed_actions(video, output, cfg, args.qwen_confirmed_actions, args.ffmpeg, args.ffprobe)
                print(f"Confirmed-action review: {report}")
                return 0

            if args.qwen_compare:
                from .qwen_compare import compare_qwen
                progress = TerminalProgress()
                try:
                    comparison = compare_qwen(video, output, cfg, args.ffmpeg, args.ffprobe, progress.update)
                finally:
                    progress.close()
                for mode, result in comparison["modes"].items():
                    stats = result.get("stats", {})
                    print(f"{mode}: {result['status']}; valid={stats.get('qwen_valid_reviews', 0)}, "
                          f"decisive={stats.get('qwen_decisive_reviews', 0)}, changes={stats.get('qwen_decisions_changed', 0)}")
                print(f"Vergleich: {output / 'analysis' / 'qwen_precision_comparison.json'}")
                return int(any(result["status"] in {"load_failed", "failed", "review_errors"}
                               for result in comparison["modes"].values()))

            terminal_progress = None if args.verbose else TerminalProgress()
            progress = terminal_progress.update if terminal_progress else None
            try:
                summary = run(
                    video,
                    output,
                    cfg,
                    args.overwrite,
                    args.ffmpeg,
                    args.ffprobe,
                    progress_callback=progress,
                    analysis_duration_seconds=max(0.1, float(args.duration)) if args.duration is not None else None,
                )
            finally:
                if terminal_progress is not None:
                    terminal_progress.close()
            _print_summary(summary)
        return 0
    except KeyboardInterrupt:
        print("\nAbgebrochen.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nFEHLER: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
