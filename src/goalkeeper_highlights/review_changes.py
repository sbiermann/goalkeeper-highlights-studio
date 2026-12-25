"""Compare selected action cores, never the overlapping clip padding."""

from __future__ import annotations

import json
from pathlib import Path


def _signature(report: dict) -> tuple:
    football = report["football"]
    return (
        report["mode"],
        football["score_review"],
        tuple((s["source"], s["start"], s["end"]) for s in football["sources"]),
        tuple(sorted(s["candidate"] for s in report["scenes"])),
    )


def _summary(source: dict, groups: list[dict], index: int, offset: int = 0) -> list[dict]:
    return [
        {
            "id": f"{index:02d}_{n:03d}",
            "source": source["source"],
            "start": float(g["start"]),
            "end": float(g["end"]),
            "local_start": round(g["start"] - source["start"], 3),
            "local_end": round(g["end"] - source["start"], 3),
            "clip": g.get("clip"),
            "reason": g.get("selection_reason", g.get("reason")),
        }
        for n, g in enumerate(groups, offset + 1)
    ]


def _matches(a: dict, others: list[dict]) -> list[str]:
    # Compare at source-local action times, allowing a small change of trigger.
    return [b["id"] for b in others if a["start"] <= b["end"] + 0.25 and b["start"] <= a["end"] + 0.25]


def changes(previous: dict, current: dict) -> dict:
    lost, added, retained = [], [], []
    for index, (old, new) in enumerate(
        zip(previous["football"]["sources"], current["football"]["sources"], strict=True), 1
    ):
        before = _summary(old, old["proposals"], index)
        after = _summary(new, new["proposals"], index)
        held = _summary(new, new["uncertain"], index, len(after))
        for prior in before:
            matches = _matches(prior, after)
            if matches:
                retained.append({"previous": prior["id"], "current": matches})
                continue
            review = _matches(prior, held)
            lost.append({**prior, "status": "demoted" if review else "missing", "uncertain_ids": review})
        added.extend(g for g in after if not _matches(g, before))
    return {"retained": retained, "lost": lost, "added": added}


def compare_previous(parent: Path, current: dict) -> dict:
    """Use the newest completed comparable run. Damaged histories are optional."""
    candidates = []
    for path in parent.glob("run_*/report.json"):
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, path in sorted(candidates, reverse=True):
        try:
            previous = json.loads(path.read_text(encoding="utf-8-sig"))
            if previous["status"] != "completed" or _signature(previous) != _signature(current):
                continue
            return {"status": "compared", "report": str(path), **changes(previous, current)}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    return {"status": "no_comparable_run", "report": None, "lost": [], "added": [], "retained": []}
