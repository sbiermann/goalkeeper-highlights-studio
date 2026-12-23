"""Read-only football-first review of selected cached timeline windows."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from .action_windows import prepare_review_window
from .game_context import sample_window
from .qwen_input_audit import select_candidates
from .qwen_review import parse_review_object
from .sources import prepare_source_timeline
from .store import AnalysisStore
from .vlm_backend import PROFILES, TransformersBackend

CATEGORIES = {
    "A": "Goal defense: shot, save, catch, deflection, missed save, goal conceded, post/bar or near miss.",
    "B": "Space defense: dangerous cross, interception, rushing out, closing angle, one-on-one.",
    "C": "Distribution: receiving a backpass, controlling and passing, long kick, goal kick, throw or dribble by the selected keeper.",
    "D": "Set pieces: opponent corner, dangerous free kick or penalty against the defended goal.",
}


def football_prompt(count: int) -> str:
    return (
        f"You are a football goalkeeper coach. Watch these {count} chronological frames. "
        "Yellow boxes are optional tracker hints for the selected goalkeeper, not proof. "
        "Judge football actions, not detector scores. Follow the selected keeper and their defended goal. "
        "A goalkeeper touch is NOT required for a shot, conceded goal, dangerous cross or opponent corner. "
        "Do not include ordinary play far away or attacks on the other goal. "
        "If the relevant goal or action cannot be established, say unknown. "
        + "\n".join(f"{key}: {value}" for key, value in CATEGORIES.items())
        + "\nReturn only JSON: status is highlight, none or unknown; events is an array. "
        "For each distinct action give category (A/B/C/D), first_frame, last_frame (1-based integers), "
        "and description (plain football language describing what actually happens). "
        "Combine reception and subsequent distribution when they form one action. "
        "Multiple different actions may be listed. For none or unknown use an empty events array."
    )


def decode_football(raw: str, rows: list[dict], generation: dict) -> dict:
    def unknown(reason):
        return {"status": "unknown", "events": [], "reason": reason}
    if generation.get("loop_stopped") or generation.get("token_limit_reached"):
        return unknown("incomplete_generation")
    try:
        data = parse_review_object(raw)
    except (ValueError, TypeError):
        return unknown("invalid_json")
    if not isinstance(data, dict) or set(data) != {"status", "events"}:
        return unknown("invalid_schema")
    status, events = data["status"], data["events"]
    if status not in ("highlight", "none", "unknown") or not isinstance(events, list) or bool(events) != (status == "highlight"):
        return unknown("invalid_status")
    mapped = []
    for event in events:
        if not isinstance(event, dict) or set(event) != {"category", "first_frame", "last_frame", "description"}:
            return unknown("invalid_event")
        category, a, b, description = (event[k] for k in ("category", "first_frame", "last_frame", "description"))
        if not isinstance(category, str) or category not in CATEGORIES or type(a) is not int or type(b) is not int or not 1 <= a <= b <= len(rows):
            return unknown("invalid_category_or_frames")
        if not isinstance(description, str) or not description.strip():
            return unknown("missing_description")
        mapped.append({**event, "start": rows[a-1]["timestamp"], "end": rows[b-1]["timestamp"]})
    return {"status": status, "events": mapped, "reason": ""}


def review_windows(manifest, start: float, end: float):
    if not all(map(math.isfinite, (start, end))) or not 0 <= start < end <= manifest.total_duration_seconds:
        raise ValueError("Invalid global review time range")
    for source in manifest.files:
        lo = max(start, source.global_start_seconds)
        hi = min(end, source.global_end_seconds)
        while lo < hi:
            stop = min(lo+12., hi)
            yield source, lo, stop
            if stop >= hi:
                break
            lo += 9.


def football_review(source: Path, output: Path, config: dict, *, indices=None, ranges=None,
                    ffmpeg="ffmpeg", ffprobe="ffprobe", progress=None) -> dict:
    database, manifest_path = output/"analysis.sqlite3", output/"source_manifest.json"
    if not database.is_file() or not manifest_path.is_file():
        raise ValueError("Football review requires a complete existing analysis")
    if indices is not None and ranges:
        raise ValueError("Choose candidate indices or time ranges")
    with TemporaryDirectory() as temp:
        manifest = prepare_source_timeline(source, Path(temp), ffmpeg, ffprobe)
    if manifest.as_dict() != json.loads(manifest_path.read_text(encoding="utf-8")):
        raise ValueError("Source timeline differs from cached analysis")
    store = AnalysisStore(database, read_only=True)
    backend = None
    try:
        snapshot = store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete", False) or snapshot is None:
            raise ValueError("Complete preclassification snapshot required")
        selections = []
        if ranges:
            selections = [(None, float(a), float(b)) for a,b in ranges]
        else:
            for index, candidate, _ in select_candidates(snapshot, config, indices):
                prepare_review_window(candidate, manifest, manifest.total_duration_seconds)
                selections.append((index, candidate.review_start, candidate.review_end))
        windows = [(index, item, a, b) for index, start, end in selections
                   for item,a,b in review_windows(manifest, start, end)]
        if not windows:
            raise ValueError("No review windows selected")
        parent = output/"debug"/"football_review"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="run_", dir=parent))
        path = root/"report.json"
        report = {"status":"running", "report":str(path), "model":"qwen3-8b",
                  "categories":CATEGORIES, "windows_total":len(windows), "windows":[],
                  "note":"Experimental visual proposals, not verified accuracy. Existing analysis and clips unchanged."}
        def save():
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        save()
        try:
            backend = TransformersBackend(PROFILES["qwen3-8b"])
            report["load"] = backend.load_metadata
            for n,(index,item,a,b) in enumerate(windows):
                if progress:
                    progress(n/len(windows), f"Football review {n+1}/{len(windows)}")
                entry = {"candidate":index,"source":str(item.path),"start":a,"end":b}
                report["windows"].append(entry)
                try:
                    images, sequence = sample_window(item,a,b,24,store.keeper_box_at)
                    prompt = football_prompt(len(images))
                    raw, generation = backend.generate(images,sequence["fps"],"frames",prompt)
                    entry.update(sequence=sequence, raw=raw, generation=generation,
                                 decision=decode_football(raw,sequence["rows"],generation))
                except Exception as exc:
                    entry["decision"] = {"status":"unknown","events":[],"reason":f"{type(exc).__name__}: {exc}"}
                save()
            report["counts"] = dict(Counter(e["decision"]["status"] for e in report["windows"]))
            report["status"] = "completed"
            if progress:
                progress(1., "Football review complete")
        except Exception as exc:
            report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        finally:
            save()
        return report
    finally:
        store.close()
        del backend
