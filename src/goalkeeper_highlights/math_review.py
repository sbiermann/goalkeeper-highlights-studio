"""Read-only, model-independent goalkeeper action review of a detection cache.

Geometry is evidence of motion, not proof of ball contact or a football result.
In particular, no ball observation is not evidence that no action happened.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from statistics import median
from tempfile import mkdtemp, TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from .action_windows import prepare_review_window
from .models import Candidate
from .qwen_ball_evidence import (
    BallObservation, build_tracks, cached_observations, displacement, supported,
)
from .store import AnalysisStore


@dataclass(frozen=True)
class MotionRules:
    """Perspective-normalized thresholds (keeper heights, seconds)."""
    confidence: float = .12
    max_fragment_gap: float = .48
    min_contact_seconds: float = .08
    min_control_seconds: float = .32
    phase_seconds: float = .8
    approach_gap: float = .28
    departure_gap: float = .35
    near_gap: float = .18
    min_release_speed: float = .8
    min_negative_coverage: float = .8
    max_negative_gap: float = .24


def _velocity(a: BallObservation, b: BallObservation) -> tuple[float, float]:
    dt = b.timestamp - a.timestamp
    return ((b.center[0]-a.center[0])/dt, (b.center[1]-a.center[1])/dt)


def _fragment_cost(left: list[BallObservation], right: list[BallObservation],
                   rules: MotionRules) -> float | None:
    """Stitch short missed-detection gaps only with two-sided motion agreement."""
    if len(left) < 3 or len(right) < 3:
        return None
    a, b = left[-1], right[0]
    dt = b.timestamp-a.timestamp
    if not .24 < dt <= rules.max_fragment_gap or not supported(a) or not supported(b):
        return None
    if a.keeper is None or b.keeper is None:
        return None
    h = min(a.keeper_height, b.keeper_height)
    if max(a.diameter,b.diameter)/max(1.,min(a.diameter,b.diameter)) > 1.8:
        return None
    va, vb = _velocity(left[-3], a), _velocity(b, right[2])
    if min(math.hypot(*va), math.hypot(*vb)) < .15*h:
        return None
    # Require consistent direction; do not infer a bounce, kick or contact
    # inside an unobserved gap.
    cosine = sum(x*y for x,y in zip(va,vb))/(math.hypot(*va)*math.hypot(*vb))
    if cosine < .65 or max(math.hypot(*va),math.hypot(*vb))/min(math.hypot(*va),math.hypot(*vb)) > 2.5:
        return None
    forward = (a.center[0]+va[0]*dt, a.center[1]+va[1]*dt)
    backward = (b.center[0]-vb[0]*dt, b.center[1]-vb[1]*dt)
    residual = max(math.dist(forward,b.center), math.dist(backward,a.center))
    limit = max(3., min(.32*h, max(a.diameter,b.diameter)*2))
    if residual > limit or displacement(a,b) > 8*h*dt:
        return None
    return residual/limit


def stitch_fragments(tracks: list[list[BallObservation]], rules: MotionRules) -> tuple[list[list[BallObservation]], list[dict]]:
    """Only mutually unique links; preserve all actual detections and gaps."""
    by_start = sorted(range(len(tracks)), key=lambda i: tracks[i][0].timestamp)
    starts = [tracks[i][0].timestamp for i in by_start]
    observed_times = sorted({x.timestamp for track in tracks for x in track if supported(x)})
    successors: dict[int, list[tuple[int,float]]] = defaultdict(list)
    predecessors: dict[int, list[int]] = defaultdict(list)
    for i, left in enumerate(tracks):
        lo = bisect_right(starts, left[-1].timestamp+.24)
        hi = bisect_right(starts, left[-1].timestamp+rules.max_fragment_gap)
        for j in by_start[lo:hi]:
            # A third supported trajectory inside the gap is a competing
            # identity, even if it is not present at either endpoint.
            if bisect_right(observed_times,left[-1].timestamp) < bisect_left(observed_times,tracks[j][0].timestamp):
                continue
            cost = _fragment_cost(left, tracks[j], rules)
            if cost is not None:
                successors[i].append((j,cost))
                predecessors[j].append(i)
    links = {i: options[0][0] for i,options in successors.items()
             if len(options)==1 and len(predecessors[options[0][0]])==1}
    joined = set(links.values())
    result, audit = [], []
    for i in range(len(tracks)):
        if i in joined:
            continue
        merged = list(tracks[i])
        while i in links:
            j = links[i]
            audit.append({"before":merged[-1].timestamp,"after":tracks[j][0].timestamp,
                          "gap_seconds":tracks[j][0].timestamp-merged[-1].timestamp})
            merged.extend(tracks[j])
            i = j
        for item in merged:
            item.track = len(result)
        result.append(merged)
    return result, audit


def _unique_supported(tracks: list[list[BallObservation]]) -> dict[float, BallObservation]:
    """Withhold competing spatially distinct tracks instead of choosing a ball by score."""
    groups: dict[float,list[BallObservation]] = defaultdict(list)
    for track in tracks:
        for item in track:
            if supported(item):
                groups[item.timestamp].append(item)
    unique = {}
    for timestamp, items in groups.items():
        best = max(items, key=lambda x:x.confidence)
        if all(displacement(best,x)<=max(best.diameter,x.diameter) for x in items):
            unique[timestamp] = best
    return unique


def _contact_groups(track: list[BallObservation], unique: dict[float,BallObservation],
                    rules: MotionRules) -> list[list[BallObservation]]:
    groups: list[list[BallObservation]] = []
    current: list[BallObservation] = []
    for item in track:
        if unique.get(item.timestamp) is not item or item.actor != "keeper" or item.gap is None or item.gap > rules.near_gap:
            if current:
                groups.append(current)
            current = []
            continue
        # A mutually unique, two-sided motion stitch may carry a near-keeper
        # hypothesis across a short dropout; never count missing time as control.
        if current and (item.timestamp-current[-1].timestamp > rules.max_fragment_gap
                        or (item.timestamp-current[-1].timestamp > .16
                            and math.dist(_relative(current[-1]),_relative(item))>.18)):
            groups.append(current)
            current = []
        current.append(item)
    if current:
        groups.append(current)
    return groups


def _relative(item: BallObservation) -> tuple[float,float]:
    assert item.keeper is not None
    a,b,c,d = item.keeper
    x,y = item.center
    return (x-(a+c)/2)/item.keeper_height,(y-(b+d)/2)/item.keeper_height


def _phase_speed(items: list[BallObservation]) -> float:
    return median(displacement(a,b)/min(a.keeper_height,b.keeper_height)/(b.timestamp-a.timestamp)
                  for a,b in zip(items,items[1:])) if len(items)>=2 else 0.


def _continuous_phase(track: list[BallObservation], anchor: BallObservation,
                      unique: dict[float,BallObservation], direction: int,
                      rules: MotionRules) -> list[BallObservation]:
    """Stop at a missing/competing observation or actor change, even on a stitched track."""
    index = track.index(anchor)
    phase = [anchor]
    for i in range(index+direction, len(track) if direction>0 else -1, direction):
        item = track[i]
        if (abs(item.timestamp-anchor.timestamp)>rules.phase_seconds
                or abs(item.timestamp-phase[-1].timestamp)>.24
                or unique.get(item.timestamp) is not item or item.keeper is None
                or item.actor in ("field_player","ambiguous")):
            break
        phase.append(item)
    return sorted(phase,key=lambda x:x.timestamp)


def _field_actions(track: list[BallObservation], unique: dict[float,BallObservation]) -> list[dict]:
    """A distinct actor's direction change can provide context, never a keeper touch."""
    events = []
    for i in range(2,len(track)-2):
        a,b,c,d,e = track[i-2:i+3]
        if (c.actor!="field_player" or any(unique.get(x.timestamp) is not x for x in (a,b,c,d,e))
                or any(y.timestamp-x.timestamp>.16 for x,y in zip((a,b,c,d),(b,c,d,e)))
                or any(x.actor=="keeper" for x in (a,b,d,e))):
            continue
        u,v = _velocity(a,c),_velocity(c,e)
        if min(math.hypot(*u),math.hypot(*v))<.8*c.keeper_height:
            continue
        cosine = sum(x*y for x,y in zip(u,v))/(math.hypot(*u)*math.hypot(*v))
        if cosine<.5 and (not events or c.timestamp-events[-1]["time"]>.3):
            events.append({"track":c.track,"time":c.timestamp,"actor":"field_player",
                           "kind":"direction_change_near_field_player","direction_cosine":round(cosine,3)})
    return events


def actions_for_tracks(tracks: list[list[BallObservation]], rules: MotionRules) -> tuple[list[dict],dict]:
    unique = _unique_supported(tracks)
    actions = []
    tentative = []
    field_actions = []
    for track in tracks:
        field_actions.extend(_field_actions(track,unique))
        for group in _contact_groups(track, unique, rules):
            first,last = group[0],group[-1]
            duration = sum(b.timestamp-a.timestamp for a,b in zip(group,group[1:])
                           if b.timestamp-a.timestamp<=.16)
            if len(group)<3 or duration+1e-8<rules.min_contact_seconds:
                continue
            before = _continuous_phase(track, first, unique, -1, rules)
            after = _continuous_phase(track, last, unique, 1, rules)
            # Do not count the close observations as external approach/departure.
            incoming = (len(before)>=3 and before[0].gap-first.gap >= rules.approach_gap
                        and displacement(before[0],first)>=.15*first.keeper_height)
            outgoing = (len(after)>=3 and after[-1].gap-last.gap >= rules.departure_gap
                        and _phase_speed(after)>=rules.min_release_speed)
            motion = max(displacement(first,x)/first.keeper_height for x in group)
            relative_spread = max(math.dist(_relative(first),_relative(x)) for x in group)
            stable = duration>=rules.min_control_seconds and relative_spread<=.45
            # A ball sticking to the same body location could be a logo/shoe.
            # Stable control requires independently observed arrival or release.
            control = stable and (incoming or outgoing)
            kind = None
            if control and incoming and outgoing and last.timestamp-first.timestamp-duration<.09:
                kind = "receive_and_distribute"
                phases = ["arrival","control","release"]
            elif outgoing and (stable or incoming) and all(x.foot for x in group[-2:]):
                kind = "distribution_candidate"
                phases = (["arrival"] if incoming else []) + (["control"] if stable else []) + ["release"]
            elif control and incoming:
                kind = "keeper_control"
                phases = ["arrival","control"]
            elif incoming and outgoing:
                # A pass through a bounding box is not a touch. Demand a
                # change in velocity near the keeper, not just interception.
                u,v = _velocity(before[0],first),_velocity(last,after[-1])
                angle = sum(a*b for a,b in zip(u,v))/max(1e-6,math.hypot(*u)*math.hypot(*v))
                if angle<.5:
                    kind = "direction_change_near_keeper"
                    phases = ["arrival","direction_change","departure"]
            rec = {"track":first.track,"start":before[0].timestamp if incoming else first.timestamp,
                   "end":after[-1].timestamp if outgoing else last.timestamp,
                   "near_start":first.timestamp,"near_end":last.timestamp,
                   "observations":len(group),"observed_near_seconds":round(duration,3),
                   "unobserved_near_seconds":round(last.timestamp-first.timestamp-duration,3),
                   "incoming":incoming,"outgoing":outgoing,"stable_relative_position":stable,
                   "motion_heights":round(motion,3),"relative_spread":round(relative_spread,3),
                   "incoming_speed_heights_s":round(_phase_speed(before),3),
                   "outgoing_speed_heights_s":round(_phase_speed(after),3),
                   "foot_observations":sum(x.foot for x in group)}
            if kind:
                def evidence(items: list[BallObservation]) -> list[dict]:
                    return [{"time":x.timestamp,"ball":x.center,"keeper":x.keeper,
                             "gap":round(x.gap,4) if x.gap is not None else None,
                             "confidence":round(x.confidence,4),"actor":x.actor} for x in items]
                rec.update(kind=kind,phases=phases,
                           evidence={"arrival":evidence(before) if incoming else [],
                                     "near":evidence(group),"release":evidence(after) if outgoing else []},
                           category="C" if kind in ("receive_and_distribute","distribution_candidate") else None)
                actions.append(rec)
            else:
                rec["reason"]="near_keeper_without_verified_motion_sequence"
                tentative.append(rec)
    for action in actions:
        # Keep distinct actors separate. Only attach preceding evidence on the
        # same ball trajectory; never transfer a field player's contact.
        action["preceding_field_actions"] = [f for f in field_actions if
            f["track"]==action["track"] and 0<=action["start"]-f["time"]<=rules.phase_seconds]
    return sorted(actions,key=lambda x:x["start"]), {
        "field_player_motion":sorted(field_actions,key=lambda x:x["time"]),
        "supported_unique_frames":len(unique),
        "competing_frames":len({x.timestamp for t in tracks for x in t if supported(x)}-unique.keys()),
        "tentative_contacts":sorted(tentative,key=lambda x:x["start"]),
        "unique":unique,
    }


def evaluate(observations: list[BallObservation], frame_times: list[float], start: float,end: float,
             rules: MotionRules = MotionRules()) -> dict[str,Any]:
    observations = [x for x in observations if start<=x.timestamp<end and x.confidence>=rules.confidence]
    tracks = build_tracks(observations)
    original_count = len(tracks)
    original_actions,_ = actions_for_tracks(tracks,rules)
    tracks, links = stitch_fragments(tracks,rules)
    actions, diagnostics = actions_for_tracks(tracks,rules)
    unique = diagnostics.pop("unique")
    frame_set = set(frame_times)
    covered = {t for t,x in unique.items() if t in frame_set and x.keeper is not None}
    coverage = len(covered)/max(1,len(frame_set))
    ordered = [start,*sorted(covered),end]
    max_gap = max(b-a for a,b in zip(ordered,ordered[1:]))
    # Negative contact evidence only under sustained visibility, never
    # a blanket no-highlight decision (goals/corners need separate evidence).
    negative = (coverage>=rules.min_negative_coverage and max_gap<=rules.max_negative_gap
                and all(x.gap is not None and x.gap>.65 for t,x in unique.items() if t in covered)
                and all(x.gap is not None and x.gap>.65 for x in observations))
    return {"status":"motion_supported" if actions else "observed_no_contact" if negative else "unknown",
            "actions":actions,"original_tracking_actions":original_actions,
            "context_status":"not_evaluated", "frames":len(frame_set),
            "ball_frames":len({x.timestamp for x in observations}),
            "usable_ball_and_keeper_frames":len(covered),"usable_coverage":round(coverage,4),
            "max_unobserved_seconds":round(max_gap,3), "tracks_before":original_count,
            "tracks_after":len(tracks),"fragment_links":links,
            "foot_ambiguous_observations":sum(any(f.startswith("foot_") for f in x.flags) for x in observations),
            **diagnostics}


def _manifest(path: Path) -> tuple[dict,Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    duration = float(payload["total_duration_seconds"])
    files = [SimpleNamespace(**f) for f in payload["files"]]
    if (not files or not math.isfinite(duration) or duration<=0
            or any(not 0<=f.global_start_seconds<f.global_end_seconds<=duration for f in files)
            or abs(files[0].global_start_seconds)>1e-6
            or abs(files[-1].global_end_seconds-duration)>1e-6
            or any(abs(a.global_end_seconds-b.global_start_seconds)>1e-6 for a,b in zip(files,files[1:]))):
        raise ValueError("Invalid cached source timeline")
    return payload,SimpleNamespace(files=files,total_duration_seconds=duration)


def _qwen_comparison(report: dict, index: int, start: float,end: float, source: str) -> dict:
    match = [s for s in report["selections"] if s.get("candidate")==index]
    if len(match)!=1 or abs(match[0]["start"]-start)>1e-6 or abs(match[0]["end"]-end)>1e-6:
        raise ValueError(f"Qwen report selection does not match cached candidate {index}")
    rows = [w for w in report["windows"] if w.get("selection")==match[0]["selection"]]
    if not rows or any(w.get("candidate")!=index or w.get("source")!=source
                       or not start-1e-6<=w["start"]<w["end"]<=end+1e-6 for w in rows):
        raise ValueError(f"Qwen report source/window mismatch for candidate {index}")
    result = {}
    for variant in sorted({w["variant"] for w in rows}):
        entries = [w for w in rows if w["variant"]==variant]
        decisions = [w.get("decision",{}) for w in entries]
        result[variant] = {"windows":len(entries),
                           "counts":dict(Counter(d.get("status","unknown") for d in decisions)),
                           "categories":dict(Counter(e["category"] for d in decisions if d.get("status")=="highlight"
                                                     for e in d.get("events",[]))),
                           "events":[e for d in decisions if d.get("status")=="highlight" for e in d.get("events",[])]}
    return result


def math_review(output: Path, *, indices: list[int] | None = None,
                qwen_report: Path | None = None, source: Path | None = None,
                ball_model: str = "yolo11s.pt", full_timeline: bool = False, diagnostic_video: bool = False,
                refresh_cache: bool = False, four_categories: bool = False, calibrate: bool = False,
                review_clips: bool = False, action_review: bool = False, score_review: bool = False, progress=None) -> dict:
    """Compare frozen heuristic candidates, improved geometry and existing visual results."""
    action_review = action_review or score_review
    four_categories = four_categories or calibrate or action_review
    if review_clips and not four_categories:
        raise ValueError("--review-clips requires --four-categories")
    if (calibrate or review_clips) and source is None:
        raise ValueError("Calibration and clip export require --source")
    if (diagnostic_video or refresh_cache) and source is None:
        raise ValueError("Diagnostic video and cache refresh require --source")
    database = output/"analysis.sqlite3"
    if not database.is_file() or not (output/"source_manifest.json").is_file():
        raise ValueError("Complete existing analysis directory required")
    payload,manifest = _manifest(output/"source_manifest.json")
    visual = json.loads(qwen_report.read_text(encoding="utf-8")) if qwen_report else None
    if visual is not None and (visual.get("status") not in ("completed","completed_with_errors")
                               or not visual.get("selections") or not visual.get("windows")):
        raise ValueError("Complete football-review report required")
    if visual is not None and indices is None:
        indices = [s["candidate"] for s in visual["selections"] if s.get("candidate") is not None]
        if not indices:
            raise ValueError("Qwen report contains no candidate selections")
    store = AnalysisStore(database,read_only=True)
    detector = None
    started = perf_counter()
    rules = MotionRules()
    try:
        snapshot = store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete",False) or snapshot is None or (not snapshot and not four_categories):
            raise ValueError("Complete preclassification snapshot required")
        if indices is None:
            indices = list(range(1,len(snapshot)+1))
        if (not indices and (snapshot or not four_categories)) or len(set(indices))!=len(indices) or any(not 1<=i<=len(snapshot) for i in indices):
            raise ValueError("Indices must be distinct 1-based preclassification candidate numbers")
        if source is not None:
            from .sources import prepare_source_timeline
            from .vlm_ball_search import TiledBallDetector
            with TemporaryDirectory() as temp:
                native_manifest = prepare_source_timeline(source.expanduser().resolve(),Path(temp),"ffmpeg","ffprobe")
            if native_manifest.as_dict()!=payload:
                raise ValueError("Original source timeline differs from cached analysis")
            detector = TiledBallDetector(ball_model)
        if four_categories:
            from . import football_math as football
            from .pitch import calibration
            pitches = calibration(output,payload,store,calibrate)
        reactions = {}
        if score_review:
            from .review_identity import prepare
            from .review_reactions import reaction_seeds
            identity_reports = prepare(store, manifest.files)
            # Compute context on each whole source before any candidate slicing.
            source_frames = {}
            for item in manifest.files:
                samples = football.frames(store, item.global_start_seconds, item.global_end_seconds)
                source_frames[item.path] = samples
                reactions[item.path] = reaction_seeds(samples, pitches[item.path])
        parent = output/"debug"/"math_review"
        parent.mkdir(parents=True,exist_ok=True)
        root = Path(mkdtemp(prefix="run_",dir=parent))
        path = root/"report.json"
        report = {"status":"completed","mode":"cached_plus_native_ball" if detector else "cached_only",
                  "rules":asdict(rules),"qwen_report":str(qwen_report) if qwen_report else None,
                  "note":"Original heuristic = frozen pre-Qwen snapshot, not an earlier release. "
                         "Geometry proposes motion sequences, not proven contact, saves, goals or corners. "
                         "Velocities are image-space keeper heights per second, not physical speeds. "
                         "Unknown is not ordinary play. Qwen window counts are overlapping proposals, not accuracy.",
                  "scenes":[]}
        for n,index in enumerate(indices):
            if progress:
                progress(n/len(indices),f"Mathematik {n+1}/{len(indices)}")
            candidate = Candidate(**snapshot[index-1])
            prepare_review_window(candidate,manifest,manifest.total_duration_seconds)
            start,end = candidate.review_start,candidate.review_end
            if not start<end:
                raise ValueError(f"Empty review window for candidate {index}")
            item = next(f for f in manifest.files if f.global_start_seconds<=start< f.global_end_seconds)
            if end>item.global_end_seconds+1e-6:
                raise ValueError("Review may not cross a source boundary")
            times = [float(row[0]) for row in store.connection.execute(
                "SELECT timestamp FROM frames WHERE timestamp>=? AND timestamp<? ORDER BY timestamp",(start,end))]
            observations = cached_observations(store,start,end,rules.confidence)
            scene = {"candidate":index,"candidate_id":candidate.candidate_id,"source":item.path,
                     "start":start,"end":end,"trigger":candidate.trigger_time,
                     "heuristic":{"accepted":candidate.accepted,"category":candidate.category,
                                  "event_score":candidate.event_score,"reason":candidate.rejection_reason,
                                  "action_start":candidate.action_start,"action_end":candidate.action_end},
                     "math":evaluate(observations,times,start,end,rules)}
            scene["global_cached"] = global_motion(observations,observations,{},scene["math"],rules)
            if four_categories:
                cached = football.detect(observations, observations, {}, scene["math"], rules,
                                         football.frames(store,start,end), pitches[item.path])
                scene["football_cached"] = {k:v for k,v in cached.items() if k != "motion"}
            if visual:
                scene["qwen"] = _qwen_comparison(visual,index,start,end,item.path)
            if detector is not None:
                try:
                    from .math_native import measurements
                    from .vlm_ball_search import iou
                    extra,diagnostics,shifts = measurements(output,native_manifest,candidate,store,
                        detector,times,refresh_cache,
                        (lambda i,total: progress((n+i/max(1,total))/len(indices),
                            f"Mathematik {n+1}/{len(indices)}: Ball-Suche {i}/{total}")) if progress else None)
                    groups = defaultdict(list)
                    for x in [*observations,*extra]:
                        groups[x.timestamp].append(x)
                    combined = []
                    for group in groups.values():
                        kept = []
                        for x in sorted(group,key=lambda x:-x.confidence):
                            if not any(iou(x.box,y.box)>=.5 for y in kept):
                                kept.append(x)
                        combined.extend(kept)
                    diagnostics["status"] = ("completed" if diagnostics["decoded"]==diagnostics["requested"]
                                             else "partial" if diagnostics["decoded"] else "failed")
                    scene["native_search"] = diagnostics
                    native_rules = replace(rules,confidence=.06)
                    scene["math_native"] = evaluate(combined,times,start,end,native_rules)
                    scene["native_rules"] = asdict(native_rules)
                    # Preserve original coordinates when native tiles duplicate a box.
                    fused = list(observations)
                    base = defaultdict(list)
                    for x in observations:
                        base[x.timestamp].append(x)
                    fused.extend(x for x in extra if not any(iou(x.box,y.box)>=.5 for y in base[x.timestamp]))
                    scene["global_native"] = global_motion(fused,observations,shifts,scene["math"],native_rules)
                    overlay = {}
                    if four_categories:
                        pitch = pitches[item.path]
                        analysis = football.detect(fused,observations,shifts,scene["math"],native_rules,
                                                   football.frames(store,start,end),pitch,
                                                   reactions=reactions.get(item.path))
                        scene["football_native"] = analysis
                        overlay = {"pitch":pitch,"football":analysis}
                    if diagnostic_video and not score_review:
                        from .math_native import render
                        clip = root/f"trajectory_{index:03d}.mp4"
                        try:
                            render(clip,item,times,fused,scene["global_native"],store,**overlay)
                            scene["diagnostic_video"] = str(clip)
                        except Exception as exc:
                            clip.unlink(missing_ok=True)
                            scene["video_error"] = str(exc)
                            report["status"] = "completed_with_errors"
                except Exception as exc:
                    scene["native_search"] = {"status":"failed","error":f"{type(exc).__name__}: {exc}"}
            motion = scene.get("global_native",scene["global_cached"])
            scene["comparison"] = {"heuristic_accepted":candidate.accepted,
                "original":scene["math"]["status"],"global_cached":scene["global_cached"]["status"],
                "native":scene.get("math_native",{}).get("status"),
                "global_native":scene.get("global_native",{}).get("status"),
                "preserved":len(motion["preserved_original_actions"]),
                "qwen_windows":{k:v["counts"] for k,v in scene.get("qwen",{}).items()}}
            report["scenes"].append(scene)
        if four_categories:
            from .video import cut_virtual_clip
            sources = []
            for item in manifest.files:
                lo,hi = item.global_start_seconds,item.global_end_seconds
                if progress:
                    progress(1.,f"A/B/C/D: {item.name}")
                observed = cached_observations(store,lo,hi,rules.confidence)
                samples = source_frames[item.path] if score_review else football.frames(store,lo,hi)
                seeds = reactions.get(item.path)
                scan = football.detect(observed,observed,{},{"actions":[]},rules,samples,pitches[item.path],
                                       reactions=seeds)
                events = [dict(e,origin="cached") for e in scan["events"]]
                for scene in report["scenes"]:
                    if scene["source"]==item.path and "football_native" in scene:
                        events.extend(dict(e,origin="native") for e in scene["football_native"]["events"])
                source_scenes = [s for s in report["scenes"] if s["source"] == item.path]
                if score_review:
                    from . import highlight_score as scoring
                    scan["identity_review"] = identity_reports[item.path]
                    pitch = pitches[item.path]
                    scores, contacts = scoring.score(samples,pitch,scan)
                    overlay_path = {r["time"]:r for r in scan["motion"]["path"]}
                    covered = [(s["start"],s["end"]) for s in source_scenes
                               if s.get("native_search",{}).get("status")=="completed"]
                    windows = list(scoring.search_windows(scores,covered,lo,hi,reaction_times=seeds))
                    extras = scoring.additional(output,native_manifest,store,detector,samples,observed,
                        pitch,rules,windows,refresh_cache,progress,reactions=seeds) if detector else []
                    scan.update(search_windows=windows, extra_searches=extras)
                    for extra_window in extras:
                        if "error" in extra_window:
                            report["status"]="completed_with_errors"
                        if "analysis" in extra_window:
                            extra_analysis=extra_window["analysis"]
                            source_scenes.append({**extra_window,"football_native":extra_analysis,
                                                  "heuristic":{"accepted":False}})
                            events.extend(dict(e,origin="extra") for e in extra_analysis["events"])
                    for scene in source_scenes:
                        if "football_native" in scene:
                            segment = [f for f in samples if scene["start"]<=f.time<scene["end"]]
                            local_scores, local_contacts = scoring.score(segment,pitch,scene["football_native"])
                            if diagnostic_video:
                                for row in scene["football_native"]["motion"]["path"]:
                                    stamp=row["time"]
                                    if stamp in local_scores and local_scores[stamp][4]>=scores[stamp][4]:
                                        overlay_path[stamp]={**row,"segment":(scene["start"],row["segment"])}
                            scoring.merge_scores(scores,local_scores)
                            contacts.extend(local_contacts)
                proposals = football.plan(events,snapshot,lo,hi)
                uncertain = []
                if action_review:
                    from .action_review import plan_actions
                    scan["baseline_proposals"] = proposals
                    proposals, uncertain, held = plan_actions(
                        events, proposals, source_scenes,
                        scan, samples, pitches[item.path], lo, hi,
                        verified_releases=contacts if score_review else None)
                    scan.update(uncertain=uncertain, held_events=held)
                if score_review:
                    scan["action_proposals"]=proposals
                    from .review_context import select
                    # A cached trajectory and a denser search can see the same burst.
                    flights = []
                    for contact in contacts:
                        if contact["kind"] == "reactive_delivery_candidate":
                            if any(e["start"] <= contact["end"] and contact["start"] <= e["end"]
                                   for e in flights):
                                continue
                            flights.append(contact)
                        events.append(contact)
                    scan["reaction_review"]["combined_events"] = flights
                    proposals=scoring.edit(scores,events,proposals,lo,hi)
                    uncertain=[u for u in uncertain if not any(
                        p["start"]<=u["end"] and p["end"]>=u["start"] for p in proposals)]
                    proposals, demoted = select(proposals, samples, pitch, scores,
                        [scan] + [s["football_native"] for s in source_scenes if "football_native" in s])
                    uncertain.extend(demoted)
                    scan.update(uncertain=uncertain,score_columns=["time","danger","keeper","situation","score"],
                                score_timeline=list(scores.values()))
                    if diagnostic_video:
                        from .math_native import render
                        for number,g in enumerate(proposals+uncertain,1):
                            prefix = "score" if number <= len(proposals) else "uncertain"
                            clip=root/f"{prefix}_{len(sources)+1:02d}_{number:03d}.mp4"
                            stamps=[t for t in scores if g["clip_start"]<=t<g["clip_end"]]
                            try:
                                render(clip,item,stamps,observed,scan["motion"],store,pitch=pitch,
                                       football={**scan,"motion":{"path":list(overlay_path.values())},"events":events,
                                                 "selection_reason":g.get("selection_reason",g.get("reason",""))},scores=scores)
                                g["diagnostic_video"]=str(clip)
                            except Exception as exc:
                                clip.unlink(missing_ok=True)
                                g["video_error"]=str(exc)
                                report["status"]="completed_with_errors"
                scan["cached_decisions"] = scan.pop("decisions")
                scan["events"] = sorted(events,key=lambda e:e["start"])
                sources.append(dict(source=item.path,start=lo,end=hi,**scan,proposals=proposals))
                if review_clips:
                    for j,g in enumerate(proposals+uncertain,1):
                        tags = "-".join(g["categories"]) or "heuristic"
                        if g.get("score_only"):
                            tags = "score" + ("-" + "-".join(g["categories"]) if g["categories"] else "")
                        folder = "review_clips" if j<=len(proposals) else "uncertain_clips"
                        target = root/folder/f"{len(sources):02d}_{j:03d}_{tags}.mp4"
                        try:
                            target.parent.mkdir(exist_ok=True)
                            cut_virtual_clip("ffmpeg",native_manifest,target,g["clip_start"],g["clip_end"],{"mode":"accurate","encoder":"libx264"})
                            g["clip"] = str(target)
                        except Exception as exc:
                            target.unlink(missing_ok=True)
                            g["clip_error"] = str(exc)
                            report["status"] = "completed_with_errors"
            report["football"] = {"score_review":score_review,"action_review":action_review,"categories":football.CATEGORIES,"sources":sources,
                "counts":{k:sum(k in g["categories"] for src in sources for g in src["proposals"])
                          for k in football.CATEGORIES},
                "comparison":football.compare(snapshot,sources,report["scenes"]),
                "calibration":json.loads((output/"pitch_calibration.json").read_text(encoding="utf-8"))["profiles"],
                "note":"Full cache plus selected native windows. Proposals require review. "
                       "Comparison shows raw evidence before action filtering. Missing Qwen comparisons are null."}
        if full_timeline:
            report["timeline"] = []
            for item in manifest.files:
                if progress:
                    progress(1.,f"Mathematik Gesamtzeitachse: {item.name}")
                start,end = item.global_start_seconds,item.global_end_seconds
                times = [float(row[0]) for row in store.connection.execute(
                    "SELECT timestamp FROM frames WHERE timestamp>=? AND timestamp<? ORDER BY timestamp",(start,end))]
                obs = cached_observations(store,start,end,rules.confidence)
                result = evaluate(obs,times,start,end,rules)
                result["global_cached"] = global_motion(obs,obs,{},result,rules)
                # Compare against every snapshot candidate, not merely the
                # selected examples. A discovered action is not ground truth.
                for action in result["actions"]+result["global_cached"]["actions"]:
                    action["overlapping_candidates"] = [i for i,p in enumerate(snapshot,1)
                        if p["start"] < action["end"] and p["end"] > action["start"]]
                report["timeline"].append({"source":item.path,"start":start,"end":end,"math":result})
        report["global_counts"] = dict(Counter(
            s.get("global_native",s["global_cached"])["status"] for s in report["scenes"]))
        report["counts"] = dict(Counter(s["math"]["status"] for s in report["scenes"]))
        if detector is not None:
            report["native_counts"] = dict(Counter(s.get("math_native",{}).get("status","unknown") for s in report["scenes"]))
            if any(s["native_search"]["status"]!="completed" for s in report["scenes"]):
                report["status"] = "completed_with_errors"
        if score_review:
            from .review_changes import compare_previous
            report["football"]["previous_review"] = compare_previous(parent, report)
        report["wall_seconds"] = round(perf_counter()-started,3)
        report["report"] = str(path)
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        if progress:
            progress(1.,"Mathematik abgeschlossen")
        return report
    finally:
        if detector is not None:
            detector.close()
        store.close()


def global_motion(values, originals, shifts, baseline, rules):
    from .math_path import optimize, phases
    paths,summary = optimize(values,{id(x) for x in originals},shifts)
    actions,rows,states = [],[],[]
    ambiguous = set(summary["ambiguous_times"])
    for number,path in enumerate(paths):
        # A fresh unsupported fragment must not gain contact credibility from
        # running the optimizer. Re-apply local spatial and actor validation.
        tracks,_ = stitch_fragments(build_tracks(path),rules)
        current,_ = actions_for_tracks(tracks,rules)
        current = [a for a in current if not any(a["start"]<=t<=a["end"] for t in ambiguous)]
        for action in current:
            action["segment"] = number
            action["coordinates"] = "camera_stabilized_pixels"
            actions.append(action)
        state_rows = phases([[replace(x,keeper=None) if x.timestamp in ambiguous or not supported(x)
                              else x for x in path]])
        states.extend(state_rows)
        for x in path:
            dx,dy = shifts.get(x.timestamp,(0.,0.))
            phase = "tracking" if supported(x) else "unverified"
            if x.timestamp in ambiguous:
                phase = "ambiguous"
            for chain in state_rows:
                for step in chain:
                    if step[1]==x.timestamp:
                        phase = step[0]
            for a in current:
                if a["start"]<=x.timestamp<=a["end"]:
                    phase = ("arrival" if x.timestamp<a["near_start"] else
                             "departure" if x.timestamp>a["near_end"] else a["kind"])
            rows.append({"segment":number,"time":x.timestamp,"phase":phase,
                         "center":[x.center[0]+dx,x.center[1]+dy],"camera_shift":[dx,dy]})
    # Retain unsupported-by-fusion baseline evidence for inspection without
    # promoting it to an independently corroborated or negative decision.
    preserved = [a for a in baseline["actions"] if not any(
        b["kind"]==a["kind"] and b["near_start"]<=a["near_end"] and
        b["near_end"]>=a["near_start"] for b in actions)]
    return {**summary,"path":rows,"actions":actions,"preserved_original_actions":preserved,
            "state_hypotheses":states,"context_status":"not_evaluated",
            "status":"motion_supported" if actions else "original_only" if preserved else "unknown"}
