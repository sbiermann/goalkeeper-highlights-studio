"""Model-independent staged evidence contracts; no production classification changes."""
from __future__ import annotations

import json
from typing import Any

from .qwen_review import parse_review_object
from .qwen_evidence_audit import decode_action
from .qwen_contact_quality import BODY_PARTS, MOTIONS

# Only lexical equivalents. Never infer control from proximity, rest or a kick.
MOTION_ALIASES = {"approaching": "approach", "departing": "departure",
                  "departed": "departure", "held": "controlled",
                  "in motion, kicked away": "departure", "in motion after being kicked": "departure",
                  "in motion away from goal": "departure"}
PART_ALIASES = {"hands": "hand", "feet": "foot", "gloves": "hand"}


def normalize_fields(data: dict[str, Any]) -> list[dict[str, Any]]:
    changes = []
    for field, aliases in (("body_part", PART_ALIASES), ("ball_before", MOTION_ALIASES),
                           ("ball_after", MOTION_ALIASES)):
        value = data.get(field)
        if isinstance(value, str):
            canonical = aliases.get(value.strip().lower(), value.strip().lower())
            if canonical != value:
                changes.append({"field": field, "original": value, "normalized": canonical})
                data[field] = canonical
    return changes


def decode_comparison(raw: str, count: int, generation: dict[str, Any]) -> tuple[dict, list]:
    """Retain the original description; adapt only the legacy display field."""
    try:
        data = parse_review_object(raw)
    except (ValueError, TypeError):
        return decode_action(raw, count, generation, quality=True), []
    changes = normalize_fields(data)
    description = data.get("description")
    if isinstance(description, str) and len(description) > 160:
        data["description"] = description[:160]
        changes.append({"field": "description", "original_length": len(description),
                        "normalized_length": 160})
    verdict = decode_action(json.dumps(data), count, generation, quality=True)
    if isinstance(description, str):
        verdict["full_description"] = description
    return verdict, changes


def frame_list(value: Any, count: int) -> bool:
    return (isinstance(value, list) and all(type(n) is int and 1 <= n <= count for n in value)
            and len(set(value)) == len(value))


def localization_prompt(count: int) -> str:
    return (f"Locate the actual football and the tracked goalkeeper independently in these {count} numbered frames. "
            "Yellow box is only a keeper hypothesis. Never mistake net, shoes or markings for ball. "
            "Do not classify an action or infer contact. Return exactly JSON with two keys: "
            "ball_frames and keeper_frames, each an array of distinct visible FRAME numbers, [] if not visible.")


def motion_prompt(count: int) -> str:
    return (f"Inspect these {count} chronological numbered football frames independently. "
            "Trace the same visible ball before and after the instant of touch. Do not name an action. "
            "Return exactly JSON with five keys: actor (keeper, field_player, none, unknown), "
            "contact_frames (distinct visible FRAME numbers of actual touch, [] if none or uncertain), "
            "body_part (hand, foot, body, none, unknown), ball_before and ball_after "
            "(each approach, departure, controlled, deflected, elsewhere, unknown). "
            "Only use none if the ball is clearly elsewhere and no touch is visible; "
            "if hidden or uncertain use unknown. A stance or proximity is not a touch.")


def decode_stage(raw: str, count: int, stage: str) -> tuple[dict | None, list]:
    try:
        data = parse_review_object(raw)
    except (ValueError, TypeError):
        return None, []
    if stage == "localization":
        if set(data) == {"ball_frames", "keeper_frames"} and all(frame_list(v, count) for v in data.values()):
            return data, []
        return None, []
    if set(data) != {"actor", "contact_frames", "body_part", "ball_before", "ball_after"}:
        return None, []
    changes = normalize_fields(data)
    if (data["actor"] not in ("keeper", "field_player", "none", "unknown")
            or not frame_list(data["contact_frames"], count)
            or data["body_part"] not in BODY_PARTS or data["ball_before"] not in MOTIONS
            or data["ball_after"] not in MOTIONS):
        return None, changes
    if data["actor"] in ("keeper", "field_player"):
        if not data["contact_frames"] or data["body_part"] not in ("hand", "foot", "body"):
            return None, changes
    elif data["contact_frames"] or data["body_part"] not in ("none", "unknown"):
        return None, changes
    return data, changes


def corroborate_stages(gated: dict, proposed: dict, localization: dict | None, motion: dict | None) -> dict:
    """Independent stages may withhold a claim; never manufacture one."""
    if gated.get("evidence") not in ("visible_contact", "visible_no_contact"):
        return gated
    reasons = []
    if localization is None or motion is None:
        reasons.append("stage_evidence_unavailable")
    else:
        visible = set(localization["ball_frames"]) & set(localization["keeper_frames"])
        actor = proposed.get("actor")
        if gated["evidence"] == "visible_contact" or actor == "field_player":
            contact = set(gated.get("contact_frames", []))
            if not (contact & visible & set(motion["contact_frames"])):
                reasons.append("independent_contact_frames_disagree")
            if motion["actor"] != actor or motion["body_part"] != proposed.get("body_part"):
                reasons.append("independent_actor_or_body_part_disagrees")
            if any(motion[key] != proposed.get(key) for key in ("ball_before", "ball_after")):
                reasons.append("independent_motion_disagrees")
        elif motion["actor"] != "none" or len(visible & set(proposed.get("evidence_frames", []))) < 2:
            reasons.append("independent_no_contact_not_supported")
    if not reasons:
        return gated
    return {**gated, "status": "abstained", "evidence": "unknown", "category": "unknown",
            "actor": "unknown", "reasons": [*gated.get("reasons", []), *reasons]}
