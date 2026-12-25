"""Quality-first, source-local visual contact corroboration for the evidence audit.

Pose and trajectories are corroborating measurements, not labels or proof of touch.
"""
from __future__ import annotations

import math
from typing import Any

BODY_PARTS = ("hand", "foot", "body", "none", "unknown")
MOTIONS = ("approach", "departure", "controlled", "deflected", "elsewhere", "unknown")
HAND_ACTIONS = {"catch", "punch", "throw"}
FOOT_ACTIONS = {"receive", "pass", "goal_kick", "dribble"}


def contact_properties(count: int) -> dict[str, Any]:
    return {
        "contact_frames": {"type": "array", "items": {"type": "integer", "enum": list(range(1, count+1))},
                           "maxItems": count, "uniqueItems": True},
        "body_part": {"type": "string", "enum": list(BODY_PARTS)},
        "ball_before": {"type": "string", "enum": list(MOTIONS)},
        "ball_after": {"type": "string", "enum": list(MOTIONS)},
    }


def valid_contact_fields(data: dict[str, Any], count: int) -> bool:
    frames = data.get("contact_frames")
    return (isinstance(frames, list) and all(type(n) is int and 1 <= n <= count for n in frames)
            and len(set(frames)) == len(frames) and isinstance(data.get("evidence_frames"), list)
            and all(n in data["evidence_frames"] for n in frames)
            and data.get("body_part") in BODY_PARTS and data.get("ball_before") in MOTIONS
            and data.get("ball_after") in MOTIONS)


def pose_proximity(ball: Any, keypoints: list, height: float) -> dict[str, float]:
    """Normalized distance from ball edge to visible COCO wrist/ankle keypoints."""
    result = {}
    a,b,c,d = ball
    for part, indices in (("hand", (9,10)), ("foot", (15,16))):
        distances = []
        for i in indices:
            if i >= len(keypoints):
                continue
            x,y,confidence = keypoints[i]
            if confidence >= .5 and all(math.isfinite(v) for v in (x,y,confidence)):
                distances.append(math.hypot(max(a-x,0.,x-c),max(b-y,0.,y-d))/max(1.,height))
        if distances:
            result[part] = min(distances)
    return result


class ContactPose:
    """Lazy native-crop pose inference. Explicitly report missing/ambiguous pose."""
    def __init__(self, model: str = "yolo11s-pose.pt") -> None:
        self.model_name = model
        self.model = None
        self.error = None

    def annotate(self, image: Any, row: dict[str, Any]) -> None:
        if row.get("actor") not in ("keeper","field_player") or not row.get("ball_box"):
            return
        box = row.get("keeper_box") if row["actor"] == "keeper" else row.get("actor_box")
        if not box:
            return
        if self.error:
            row["pose_status"] = self.error
            return
        try:
            from ultralytics import YOLO
            import numpy as np
            if self.model is None:
                self.model = YOLO(self.model_name)
            a,b,c,d = box
            h = d-b
            pad = max(12., .35*h)
            x,y = max(0,math.floor(a-pad)),max(0,math.floor(b-pad))
            bounds = (x,y,min(image.width,math.ceil(c+pad)),min(image.height,math.ceil(d+pad)))
            crop = np.asarray(image.crop(bounds))[:,:,::-1].copy()
            res = self.model.predict(crop, imgsz=640, conf=.25, device="cpu", verbose=False)[0]
            if res.keypoints is None or res.keypoints.conf is None:
                row["pose_status"] = "no_visible_pose"
                return
            matches = []
            for p,k,conf in zip(res.boxes.xyxy.cpu().tolist(),res.keypoints.xy.cpu().tolist(),res.keypoints.conf.cpu().tolist()):
                u,v,w,z = p[0]+x,p[1]+y,p[2]+x,p[3]+y
                intersection = max(0.,min(c,w)-max(a,u))*max(0.,min(d,z)-max(b,v))
                iou = intersection/max(1.,(c-a)*(d-b)+(w-u)*(z-v)-intersection)
                if iou >= .5:
                    matches.append((iou,[(px+x,py+y,pc) for (px,py),pc in zip(k,conf)]))
            matches.sort(key=lambda m:m[0], reverse=True)
            if not matches or (len(matches)>1 and matches[0][0]-matches[1][0]<.15):
                row["pose_status"] = "pose_identity_uncertain"
                return
            row["pose_distances"] = pose_proximity(row["ball_box"], matches[0][1],h)
            row["pose_status"] = "measured" if row["pose_distances"] else "no_visible_joints"
        except Exception as exc:
            self.error = f"pose_unavailable: {type(exc).__name__}: {exc}"
            row["pose_status"] = self.error


def quality_contact_reasons(proposed: dict[str, Any], rows: list[dict[str, Any]],
                            same: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Require explicit contact localization, body-part compatibility and actual motion.

    Only rows from the same supported track are used. Relative bounding-box
    proximity cannot independently establish whether hands or feet touched it.
    """
    category = proposed.get("category")
    actor = proposed.get("actor")
    field = actor == "field_player"
    touching = proposed.get("evidence") == "visible_contact" or field
    part = proposed.get("body_part")
    contacts = [r for r in same if r["frame"] in proposed.get("contact_frames",[])
                and r.get("actor") == ("field_player" if field else "keeper")]
    if not touching:
        if proposed.get("contact_frames") or part != "none":
            return ["non_contact_claim_has_contact"], []
        return [], []
    reasons = []
    if not contacts or part not in {"hand","foot","body"}:
        reasons.append("explicit_visible_contact_missing")
    if (category in HAND_ACTIONS and part != "hand") or (category in FOOT_ACTIONS and part != "foot"):
        reasons.append("action_body_part_mismatch")
    if field and part == "hand":
        # A field player's hand contact is not automatically a clearance.
        reasons.append("field_player_hand_contact_uncertain")
    # Reject confidently inconsistent joint proximity; missing keypoints are
    # not negative evidence. Require more than a box overlap for the body region.
    compatible = []
    for r in contacts:
        distances = r.get("pose_distances",{})
        if part in distances and distances[part] > .16:
            continue
        if part == "hand" and distances.get("foot",1.) <= .08 and distances.get("hand",0.) > .12:
            continue
        if part == "foot" and distances.get("hand",1.) <= .08 and distances.get("foot",0.) > .12:
            continue
        # When pose cannot locate the wrist, a ball at the foot of an upright
        # keeper is incompatible with a claimed hand catch unless posture is
        # visually resolved by a subsequent distinct sequence.
        keeper, ball = r.get("keeper_box"),r.get("ball_box")
        if part == "hand" and not field and keeper and ball and "hand" not in distances:
            h=keeper[3]-keeper[1]
            if h > 1.4*(keeper[2]-keeper[0]) and (ball[1]+ball[3])/2 >= keeper[3]-.15*h:
                continue
        compatible.append(r)
    if contacts and not compatible:
        reasons.append("contact_body_geometry_conflicts")
    # Evaluate dynamics around the exact cited contact, not any unrelated
    # point in the candidate or any distinct ball track.
    before,after = proposed.get("ball_before"),proposed.get("ball_after")
    if category in ("catch","receive") and (before!="approach" or after!="controlled"):
        reasons.append("acquisition_without_observed_control")
    if category in ("pass","goal_kick","throw","clearance","punch") and after not in ("departure","deflected"):
        reasons.append("release_without_observed_departure")
    if category == "save" and (before!="approach" or after not in ("controlled","deflected")):
        reasons.append("save_without_observed_stopped_or_deflected_ball")
    # Same-track movement must support the claimed local action. A
    # deflection needs actual departure, not just approaching the keeper.
    if compatible:
        context = [r for r in rows if r.get("decoder_aligned") and r.get("ball_track")==compatible[0]["ball_track"]
                   and r.get("ball_timestamp") is not None and r.get("normalized_gap") is not None]
        if not field:
            def direction(c, earlier):
                return any(.02 < (c["ball_timestamp"]-r["ball_timestamp"] if earlier else r["ball_timestamp"]-c["ball_timestamp"]) <= 1.2
                           and r["normalized_gap"] >= c["normalized_gap"]+.12
                           and r.get("actor") != "ambiguous" for r in context)
            incoming = any(direction(c,True) for c in compatible)
            outgoing = any(direction(c,False) for c in compatible)
            controlled = any(.035 < r["ball_timestamp"]-c["ball_timestamp"] <= .8 and
                             r["normalized_gap"] <= .12 and r.get("actor")=="keeper"
                             for c in compatible for r in context)
            if category in ("catch","receive","save") and not incoming:
                reasons.append("no_local_incoming_motion")
            if category in ("pass","goal_kick","throw","clearance","punch") or (category=="save" and after=="deflected"):
                if not outgoing:
                    reasons.append("no_local_departing_motion")
            if category in ("catch","receive") or (category=="save" and after=="controlled"):
                if not controlled:
                    reasons.append("no_local_control_support")
        else:
            if after not in ("departure","deflected","controlled"):
                reasons.append("field_player_action_without_ball_outcome")
            # A field player must have a moving same-track ball around the
            # cited touch, not just stand near a ball elsewhere in the frame.
            def center(r):
                a,b,c,d=r["ball_box"]
                return ((a+c)/2,(b+d)/2)
            motion=False
            for c in compatible:
                box=c.get("actor_box")
                if not box or not c.get("ball_box"):
                    continue
                for r in context:
                    dt=r["ball_timestamp"]-c["ball_timestamp"]
                    if .02 < dt <= 1.2 and r.get("ball_box") and math.dist(center(c),center(r)) >= .12*(box[3]-box[1]):
                        motion=True
            if not motion:
                reasons.append("no_local_field_player_ball_motion")
    return reasons,compatible


def fresh_agreement(first: dict[str,Any], second: dict[str,Any]) -> dict[str,Any]:
    """Corroborate different sequences by source time and actual contact part."""
    a,b=first.get("gated",{}),second.get("gated",{})
    reasons=[]
    if first.get("status")!="reviewed" or second.get("status")!="reviewed" or a.get("evidence") in (None,"unknown"):
        reasons.append("independent_evidence_insufficient")
    if (a.get("evidence"),a.get("category"),a.get("actor"),a.get("body_part")) != (b.get("evidence"),b.get("category"),b.get("actor"),b.get("body_part")):
        reasons.append("fresh_verdict_disagreement")
    if a.get("evidence")=="visible_contact" or a.get("actor")=="field_player":
        if not any(abs(x-y)<=.12 for x in a.get("contact_times",[]) for y in b.get("contact_times",[])):
            reasons.append("no_shared_contact_time")
    elif not any(abs(x-y)<=.12 for x in a.get("support_times",[]) for y in b.get("support_times",[])):
        reasons.append("no_shared_supported_time")
    return {"evidence":"unknown","category":"unknown","status":"abstained","reasons":reasons} if reasons else dict(b)
