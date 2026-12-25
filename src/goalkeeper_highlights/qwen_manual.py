"""Isolated human-labelled action review; never modifies cached decisions."""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .classification import extract_frames, load_qwen, decode_review_response
from .models import Candidate
from .qwen_review import ReviewGenerator
from .sources import prepare_source_timeline
from .store import AnalysisStore


def review_confirmed_actions(source: Path, output: Path, config: dict[str, Any],
                             labels: Path, ffmpeg: str, ffprobe: str) -> Path:
    entries = json.loads(labels.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON list of labeled actions")
    with TemporaryDirectory() as temporary:
        manifest = prepare_source_timeline(source, Path(temporary), ffmpeg, ffprobe)
    if json.loads((output / "source_manifest.json").read_text(encoding="utf-8")) != manifest.as_dict():
        raise ValueError("Source timeline differs from cached analysis")
    candidates = []
    for index, entry in enumerate(entries, 1):
        start, contact, end = (float(entry[key]) for key in ("start", "contact", "end"))
        if not all(map(math.isfinite, (start, contact, end))) or not 0 <= start <= contact <= end <= manifest.total_duration_seconds or start == end:
            raise ValueError(f"Invalid action window {index}")
        expected = entry["expected"]
        if expected not in ("visible_contact", "visible_corner", "visible_no_contact"):
            raise ValueError(f"Invalid expected evidence {index}")
        candidates.append((Candidate(start, end, contact, 0., None, action_start=start,
                                     action_end=end, candidate_id=f"manual-{index:03d}"), expected))
    cfg = dict(config["qwen"], record_frame_hashes=True)
    root = output / "debug" / "qwen_confirmed_actions"
    root.mkdir(parents=True, exist_ok=True)
    store = AnalysisStore(output / "analysis.sqlite3")
    try:
        store.connection.execute("PRAGMA query_only=ON")
        processor, model, device, load = load_qwen(cfg)
        generator = ReviewGenerator(processor, model, device, cfg)
        results = []
        for candidate, expected in candidates:
            images = extract_frames(manifest, candidate, min(8, int(cfg.get("frames_per_candidate", 8))),
                                    store.keeper_box_at, store.ball_box_at, root / candidate.candidate_id)
            if len(images) < 3:
                raise RuntimeError(f"Too few frames: {candidate.candidate_id}")
            raw, generation = generator.generate(images)
            evidence = decode_review_response(raw, len(images), generation)
            results.append({"candidate": candidate.as_dict(), "expected": expected,
                            "raw": raw, "generation": generation, "evidence": evidence,
                            "matches": evidence.get("evidence") == expected and not evidence.get("validation_errors")})
        report = root / "report.json"
        report.write_text(json.dumps({"load": load, "results": results}, indent=2), encoding="utf-8")
        return report
    finally:
        store.close()
