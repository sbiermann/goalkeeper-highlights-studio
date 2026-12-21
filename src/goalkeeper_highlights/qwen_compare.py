"""Compare exact Qwen precisions on the same saved preclassification candidates."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback
from typing import Any, Callable

from .action_windows import prepare_review_window
from .classification import QwenLoadError, classify
from .models import Candidate
from .sources import prepare_source_timeline
from .store import AnalysisStore

PRECISIONS = ("4bit", "fp16", "bf16")


def compare_qwen(source: Path, output: Path, config: dict[str, Any], ffmpeg: str = "ffmpeg",
                 ffprobe: str = "ffprobe", progress_callback: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """Never regenerate clips, run YOLO, or replace candidate/state records."""
    database = output / "analysis.sqlite3"
    manifest_path = output / "source_manifest.json"
    if not database.is_file() or not manifest_path.is_file():
        raise ValueError("Qwen comparison requires an existing full analysis")
    previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with TemporaryDirectory() as temporary:
        manifest = prepare_source_timeline(source, Path(temporary), ffmpeg, ffprobe)
    if previous_manifest != manifest.as_dict():
        raise ValueError("Source timeline differs from cached analysis")

    report: dict[str, Any] = {"model": config["qwen"]["model"], "modes": {}, "candidate_count": 0,
                              "first_pass_frame_comparison": {},
                              "note": "No ground truth: validity/evidence/decision changes do not measure accuracy."}
    report_path = output / "analysis" / "qwen_precision_comparison.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    store = AnalysisStore(database)
    try:
        store.connection.execute("PRAGMA query_only=ON")
        snapshot = store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete", False) or snapshot is None:
            raise ValueError("Qwen comparison requires the complete preclassification snapshot")
        report["candidate_count"] = len(snapshot)
        for index, precision in enumerate(PRECISIONS):
            cfg = deepcopy(config)
            cfg["qwen"].update(enabled=True, precision=precision, record_frame_hashes=True)
            candidates = [Candidate(**deepcopy(item)) for item in snapshot]
            for candidate in candidates:
                prepare_review_window(candidate, manifest, manifest.total_duration_seconds)
            if progress_callback:
                progress_callback(index / len(PRECISIONS), f"Qwen {precision}: lade Modell")
            started = time.perf_counter()
            mode: dict[str, Any] = {"status": "running"}
            report["modes"][precision] = mode
            try:
                stats = classify(
                    manifest, candidates, cfg, keeper_lookup=store.keeper_box_at,
                    debug_dir=output / "debug" / "qwen_comparison_inputs" / precision,
                    ball_lookup=lambda timestamp: store.ball_box_at(timestamp, minimum_confidence=float(cfg["keeper"].get("minimum_ball_confidence", .15))),
                    progress_callback=(lambda i, n, msg: progress_callback(
                        (index + i/max(1, n))/len(PRECISIONS), f"Qwen {precision}: {msg}")) if progress_callback else None,
                )
                mode.update(status=stats["qwen_status"], stats=stats,
                            accepted=sum(c.accepted for c in candidates), candidates=[
                    {"candidate_id": c.candidate_id, "index": number, "trigger": c.trigger_time,
                     "accepted": c.accepted, "category": c.category, "routing": c.routing_category,
                     "visual": {key: value for key, value in c.score_breakdown.items() if key.startswith("visual_")}}
                    for number, c in enumerate(candidates, 1)])
            except QwenLoadError as exc:
                mode.update(status="load_failed", error=str(exc), load=exc.report)
            except Exception as exc:
                mode.update(status="failed", error=str(exc), traceback=traceback.format_exc())
            finally:
                mode["seconds"] = time.perf_counter() - started
                save()
        hashes: dict[int, dict[str, str]] = {}
        for precision, mode in report["modes"].items():
            for candidate in mode.get("candidates", []):
                digest = candidate["visual"].get("visual_first_generation", {}).get("frame_sha256")
                if digest:
                    hashes.setdefault(candidate["index"], {})[precision] = digest
        report["first_pass_frame_comparison"] = {
            "all_three_identical": sum(len(values) == len(PRECISIONS) and len(set(values.values())) == 1 for values in hashes.values()),
            "mismatched": [i for i, values in hashes.items() if len(set(values.values())) > 1],
            "incomplete": [i for i, values in hashes.items() if len(values) < len(PRECISIONS)],
        }
        save()
    finally:
        store.close()
    return report
