"""V0.16.34 read-only evidence experiment. Never publishes classification decisions."""
from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import time
from typing import Any, Callable
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import cv2
from PIL import Image
import torch

from .action_windows import prepare_review_window
from .classification import (QwenLoadError, decode_review_response, extract_frames,
                             load_qwen, normalize_visual_evidence, review_timestamps)
from .models import Candidate
from .qwen_ball_evidence import (BallObservation, build_tracks, cached_observations, choose_contact,
                                 observation_at, track_report, valid_box,
                                 trajectory_timestamps, contact_coverage)
from .qwen_ball_redetection import NativeBallDetector, retry_ball_observations
from .qwen_input_audit import (labeled_candidates, select_candidates, focused_timestamps,
                               frame_coverage)
from .qwen_processor_audit import export_processor_images
from .qwen_review import CONTACT_CATEGORIES, ReviewGenerator, parse_review_object, review_prompt, review_schema
from .sources import prepare_source_timeline
from .store import AnalysisStore

LOW_TOKENS = 384
HIGH_TOKENS = 768
ARCHIVE_LIMIT = 32*1024*1024
TRIAL_NAMES = ("baseline", "roi_low", "roi_high", "observations", "verified")
ACTIONS = (*CONTACT_CATEGORIES, "corner_kick", "no_contact", "unknown")


def action_schema(count: int) -> dict[str,Any]:
    # One action enum removes impossible evidence/category combinations.
    result=review_schema(count)
    properties=result["properties"]
    properties.pop("evidence");properties.pop("category")
    result["properties"]={"action":{"type":"string","enum":list(ACTIONS)},**properties}
    result["required"]=list(result["properties"])
    return result


def decode_action(raw: str,count: int,generation: dict[str,Any]) -> dict[str,Any]:
    def invalid(reason: str) -> dict[str,Any]:
        return normalize_visual_evidence({"evidence":"unknown","evidence_frames":[],"validation_errors":[reason]},count)
    try:
        data=parse_review_object(raw)
    except (ValueError,TypeError):
        return invalid("invalid_json")
    if set(data)!=set(action_schema(count)["required"]):
        return invalid("invalid_schema")
    action=data.pop("action")
    if not isinstance(action,str) or action not in ACTIONS:
        return invalid("invalid_action")
    evidence="visible_contact" if action in CONTACT_CATEGORIES else {
        "corner_kick":"visible_corner","no_contact":"visible_no_contact","unknown":"unknown"}[action]
    data.update(evidence=evidence,category="none" if action=="no_contact" else action)
    return decode_review_response(json.dumps(data),count,generation)



def stable_crop(rows: list[dict[str,Any]], width: int, height: int) -> tuple[int,int,int,int]:
    """Union of confirmed keeper boxes and supported ball boxes with bounded padding.

    Same rectangle for the complete sequence. If too large or keeper missing,
    return a full overview rather than silently cutting off the ball.
    """
    keepers=[r["keeper_box"] for r in rows if r.get("keeper_box") and valid_box(r["keeper_box"])]
    if not keepers:
        return 0,0,width,height
    balls=[r["ball_box"] for r in rows if r.get("ball_box") and valid_box(r["ball_box"])]
    boxes=keepers+balls
    pad=max(12.,.35*max(box[3]-box[1] for box in keepers))
    bounds=(max(0,math.floor(min(b[0] for b in boxes)-pad)),
            max(0,math.floor(min(b[1] for b in boxes)-pad)),
            min(width,math.ceil(max(b[2] for b in boxes)+pad)),
            min(height,math.ceil(max(b[3] for b in boxes)+pad)))
    if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:
        return 0,0,width,height
    if (bounds[2]-bounds[0])*(bounds[3]-bounds[1])>.8*width*height:
        return 0,0,width,height
    return bounds


def focused_sequence(manifest: Any, candidate: Candidate, center: float, count: int,
                     store: AnalysisStore, tracks: list[list[BallObservation]]) -> tuple[list[Image.Image], list[dict[str,Any]]]:
    from dataclasses import replace
    # Use dense sampling around the evidence-selected center. Retain the
    # original candidate trigger in the recorded metadata and database.
    stamp_candidate=replace(candidate,trigger_time=center)
    stamps=trajectory_timestamps(tracks,center,float(candidate.review_start),
        min(float(candidate.review_end),float(candidate.review_source_end)),count,
        focused_timestamps(stamp_candidate,count))
    frames=[]; rows=[]; seen=set()
    item,_=manifest.locate(center)
    cap=cv2.VideoCapture(str(item.path))
    try:
        for timestamp in stamps:
            source,local=manifest.locate(timestamp)
            if source.path!=item.path:
                raise ValueError("Contact sequence crosses source boundary")
            cap.set(cv2.CAP_PROP_POS_MSEC,local*1000)
            ok,frame=cap.read()
            row={"timestamp":timestamp,"local_timestamp":local,"source":str(source.path),
                 "trigger_offset":timestamp-candidate.trigger_time,"contact_offset":timestamp-center}
            rows.append(row)
            if not ok:
                row["read_failed"]=True
                continue
            position=float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000
            index=float(cap.get(cv2.CAP_PROP_POS_FRAMES))-1
            row.update(decoder_position_ms=position*1000,decoder_frame_index=index)
            if index>=0 and index in seen:
                row.update(read_failed=True,reason="duplicate_decoded_frame")
                continue
            if index>=0:
                seen.add(index)
            # If seeking did not land near the requested image, withhold the
            # cached box rather than attach it to the wrong visual observation.
            aligned=math.isfinite(position) and math.isfinite(index) and index>=0 and abs(position-local)<=.075
            actual=timestamp+position-local if aligned else timestamp
            aligned=aligned and candidate.review_source_start<=actual<candidate.review_source_end
            ball,reason=observation_at(tracks,actual) if aligned else (None,"decoder_timestamp_mismatch")
            keeper=store.keeper_box_at(actual) if aligned else None
            if ball is not None and ball.keeper is not None:
                keeper=ball.keeper  # exactly the same observation for gap computation
            row.update(frame=len(frames)+1,actual_timestamp=actual if aligned else None,
                       contact_offset=actual-center if aligned else timestamp-center,
                       keeper_box=keeper,ball_box=ball.box if ball else None,
                       ball_timestamp=ball.timestamp if ball else None,ball_track=ball.track if ball else None,
                       ball_reason=reason,ball_confidence=ball.confidence if ball else None,
                       normalized_gap=ball.gap if ball else None,decoder_aligned=aligned)
            frames.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    if not frames:
        return [],rows
    size=frames[0].size
    if any(im.size!=size for im in frames):
        raise ValueError("Image dimensions changed within one source")
    bounds=stable_crop(rows,*size)
    for row in rows:
        if not row.get("read_failed"):
            row.update(crop_bounds=bounds,original_size=size,input_size=(bounds[2]-bounds[0],bounds[3]-bounds[1]))
    return [image.crop(bounds) for image in frames],rows


def descriptive_prompt(count: int) -> str:
    return (f"These are {count} ordered frames from a football camera behind the goal. "
            "They share a fixed crop. The foreground net can hide the ball. "
            "For each frame where a ball is visible describe its position relative to the goalkeeper "
            "and any visible change of direction or contact. Mention frame numbers. "
            "Distinguish a ball from shoes, net knots and lines. If not visible say so. "
            "Do not infer a goal, a save or a dive from posture; do not make a verdict. "
            "Use brief observations only, no JSON.")


def structured_prompt(count: int, *, verification: bool = False) -> str:
    prompt=(f"Inspect these {count} chronological behind-goal images using their FRAME numbers. "
            "A net, a shoe or a line is not a ball. A pose or proximity is not proof of contact. "
            "Use the actual pictures, not assumptions about a typical football scene. "
            "Choose exactly ONE action: save, catch, punch, clearance, pass, goal_kick, throw, dribble, corner_kick, no_contact, or unknown. "
            "Only use a contact action when goalkeeper-ball contact is visible. "
            "Do not assert a goal, a dive or a touch unless shown. Unknown is appropriate when occluded. "
            "Return one JSON object with exactly five keys: action (one string), "
            f"evidence_frames (distinct integers 1..{count}; empty for unknown), confidence and quality_score "
            "(numbers 0..1), description (short visible observation). No alternatives or nested objects.")
    if verification:
        prompt += ("\nIndependent verification: locate the same visible ball in multiple distinct frames. "
                   "Trace its position before, during and after the suspected action. "
                   "For contact, cite the image showing the touch and another showing the ball trajectory. "
                   "If you cannot distinguish it from a shoe or net, or the touch itself is hidden, choose unknown. "
                   "Do not infer a touch from motion alone.")
    return prompt


def plausibility_gate(proposed: dict[str,Any], rows: list[dict[str,Any]]) -> dict[str,Any]:
    """Conservative corroboration, never infer contact or no-contact from tracking alone."""
    outcome=proposed.get("evidence","unknown")
    if outcome=="unknown" or proposed.get("validation_errors"):
        return {"evidence":"unknown","status":"abstained","reasons":proposed.get("validation_errors",[]) or ["visual_unknown"]}
    by_number={r["frame"]:r for r in rows if not r.get("read_failed")}
    cited=[by_number[n] for n in proposed.get("evidence_frames",[]) if n in by_number]
    tracked=[r for r in cited if r.get("ball_track") is not None and r.get("decoder_aligned")]
    counts=Counter(r["ball_track"] for r in tracked)
    common={track for track,n in counts.items() if n>=2}
    same=[r for r in tracked if r["ball_track"] in common]
    reasons=[]
    if len(cited)<2 or len(tracked)!=len(cited) or len(common)!=1 or len(same)!=len(tracked):
        reasons.append("no_consistent_supported_ball_in_cited_frames")
    if len({r.get("decoder_frame_index") for r in same})<2 or len({r.get("ball_timestamp") for r in same})<2:
        reasons.append("no_distinct_temporal_evidence")
    gaps=[r.get("normalized_gap") for r in same if r.get("normalized_gap") is not None]
    if outcome=="visible_contact" and (not gaps or min(gaps)>.18):
        reasons.append("no_supported_ball_close_to_keeper")
    if outcome=="visible_no_contact" and (len(gaps)!=len(same) or not gaps or min(gaps)<.20):
        reasons.append("cannot_corroborate_absence_of_contact")
    # The tracker only corroborates, never overrides UNKNOWN or proves contact.
    return {"evidence":"unknown" if reasons else outcome,
            "status":"abstained" if reasons else "visually_claimed_tracking_corroborated",
            "category":"unknown" if reasons else proposed.get("category","unknown"),
            "reasons":reasons,"cited_frames":[r["frame"] for r in cited],
            "supported_frames":[r["frame"] for r in same]}


def compact_archives(root: Path, limit: int=ARCHIVE_LIMIT) -> list[Path]:
    """One lossless PNG per distinct RGB image; split at a conservative upload size.

    Each ZIP includes the report and relative shared-preview paths, and can be
    unpacked into the same directory. No raw frames or videos in archives.
    """
    report=root/"report.json"
    files=sorted((root/"previews").glob("*.png"))
    template=root/"reference_labels.json"
    base=report.stat().st_size+2048+(template.stat().st_size+512 if template.is_file() else 0)
    if base>limit:
        raise ValueError(f"Audit report alone exceeds archive limit: {report}")
    groups: list[list[Path]]=[[]]
    size=base
    for file in files:
        weight=file.stat().st_size+512
        if base+weight>limit:
            raise ValueError("One audit preview exceeds upload archive limit")
        if size+weight>limit and groups[-1]:
            groups.append([]);size=base
        groups[-1].append(file);size+=weight
    archives=[]
    for i,group in enumerate(groups,1):
        archive=root.parent/(root.name+f".{i:03d}.zip")
        with ZipFile(archive,"w",compression=ZIP_STORED) as zipped:
            zipped.write(report,"report.json",compress_type=ZIP_DEFLATED)
            if i==1 and template.is_file():
                zipped.write(template,"reference_labels.json",compress_type=ZIP_DEFLATED)
            for file in group:
                zipped.write(file,file.relative_to(root))
        if archive.stat().st_size>limit:
            raise ValueError(f"Audit archive exceeds configured size: {archive}")
        archives.append(archive)
    return archives


def run_trial(generator: ReviewGenerator, processor: Any, root: Path, images: list[Image.Image],
              prompt: str, *, constrain: bool, budget: int | None=None,
              rows: list[dict[str,Any]] | None=None, expected: str | None=None) -> dict[str,Any]:
    trial: dict[str,Any]={"prompt":prompt,"requested_image_tokens":budget,"constrained":constrain}
    start=time.perf_counter()
    cuda=str(generator.device).startswith("cuda") and torch.cuda.is_available()
    try:
        if len(images)<3:
            raise ValueError("Too few distinct readable frames")
        if cuda:
            torch.cuda.reset_peak_memory_stats(generator.device)
        raw,meta=generator.generate(images,prompt=prompt,constrain=constrain,image_token_budget=budget,
            schema=action_schema(len(images)) if constrain and rows is not None else None,
            input_audit=lambda inputs:export_processor_images(processor.image_processor,inputs,root/"previews",deduplicate=True))
        trial.update(raw=raw,generation=meta,preview_directory="previews",status="reviewed" if constrain else "observed")
        if cuda:
            trial["peak_cuda_allocated_mib"]=round(torch.cuda.max_memory_allocated(generator.device)/2**20,1)
            trial["peak_cuda_reserved_mib"]=round(torch.cuda.max_memory_reserved(generator.device)/2**20,1)
        if meta["processor_audit"]["status"]!="ok":
            trial["status"]="processor_audit_failed"
        elif meta["loop_stopped"] or meta["token_limit_reached"]:
            trial["status"]="generation_incomplete"
        elif constrain and meta["structured_output"]!="json_schema":
            trial["status"]="constraint_unavailable"
        if constrain:
            evidence=decode_action(raw,len(images),meta) if rows is not None else decode_review_response(raw,len(images),meta)
            trial["proposed"]=evidence
            decision=plausibility_gate(evidence,rows) if rows is not None else {
                "evidence":evidence["evidence"],"category":evidence["category"],"status":"baseline_not_gated","reasons":evidence["validation_errors"]}
            if trial["status"]!="reviewed":
                decision={"evidence":"unknown","status":"abstained","reasons":[trial["status"]]}
            trial["gated"]=decision
            trial["matches_expected"]=(decision["evidence"]==expected) if expected is not None else None
        if rows is not None and meta["processor_audit"]["status"]=="ok":
            sizes=[]
            for row,frame in zip((r for r in rows if not r.get("read_failed")),meta["processor_audit"]["frames"],strict=True):
                w,h=row["input_size"];pw,ph=frame["size"]
                sizes.append({"frame":row["frame"],"processor_size":frame["size"],
                    "visual_tokens":frame["visual_tokens"],"native_crop_size":[w,h],
                    "pixel_values_sha256":frame["pixel_values_sha256"],"grid_thw":frame["grid_thw"],
                    "ball_projected_px":([round((row["ball_box"][2]-row["ball_box"][0])*pw/w,2),
                                           round((row["ball_box"][3]-row["ball_box"][1])*ph/h,2)] if row.get("ball_box") else None)})
            trial["projected_sizes"]=sizes
    except Exception as exc:
        trial.update(status="failed",error=f"{type(exc).__name__}: {exc}")
    finally:
        trial["seconds"]=time.perf_counter()-start
        if trial["status"]=="failed" and cuda:
            gc.collect()
            torch.cuda.empty_cache()
    return trial


def compare_resolution(low: dict[str,Any],high: dict[str,Any]) -> dict[str,Any]:
    a,b=low.get("generation",{}),high.get("generation",{})
    same=a.get("frame_sha256") is not None and a.get("frame_sha256")==b.get("frame_sha256")
    low_sizes=low.get("projected_sizes",[]);high_sizes=high.get("projected_sizes",[])
    deltas=[]
    for x,y in zip(low_sizes,high_sizes):
        lw,lh=x["processor_size"]; hw,hh=y["processor_size"]
        higher=(x["frame"]==y["frame"] and lw<=hw and lh<=hh and lw*lh<hw*hh
                and y["visual_tokens"]>x["visual_tokens"]
                and x["pixel_values_sha256"]!=y["pixel_values_sha256"]
                and .80*LOW_TOKENS<=x["visual_tokens"]<=LOW_TOKENS
                and .80*HIGH_TOKENS<=y["visual_tokens"]<=HIGH_TOKENS)
        deltas.append({"frame":x["frame"],"low_size":[lw,lh],"high_size":[hw,hh],
                       "low_tokens":x["visual_tokens"],"high_tokens":y["visual_tokens"],
                       "token_delta":y["visual_tokens"]-x["visual_tokens"],"higher":higher})
    increased=bool(deltas and len(low_sizes)==len(high_sizes) and all(d["higher"] for d in deltas))
    valid=low.get("status")==high.get("status")=="reviewed" and same and increased
    return {"same_native_input":same,"all_frames_higher_resolution":increased,"comparable":valid,
            "low_tokens":sum(r["visual_tokens"] for r in low_sizes),
            "high_tokens":sum(r["visual_tokens"] for r in high_sizes),"frames":deltas}


def same_processor_pixels(a: dict[str,Any],b: dict[str,Any]) -> bool:
    def identity(trial: dict[str,Any]) -> tuple:
        generation=trial.get("generation",{})
        frames=generation.get("processor_audit",{}).get("frames",[])
        return (generation.get("frame_sha256"),tuple((tuple(f["grid_thw"]),f["pixel_values_sha256"]) for f in frames))
    first,second=identity(a),identity(b)
    return bool(first[0] and first[1]) and first==second


def verify_agreement(reference: dict[str,Any], verifier: dict[str,Any]) -> dict[str,Any]:
    a,b=reference.get("gated",{}),verifier.get("gated",{})
    reasons=[]
    if not same_processor_pixels(reference,verifier):
        reasons.append("reference_input_mismatch")
    if (reference.get("status")!="reviewed" or verifier.get("status")!="reviewed"
            or a.get("evidence") in (None,"unknown") or b.get("evidence") in (None,"unknown")):
        reasons.append("independent_evidence_insufficient")
    if (a.get("evidence"),a.get("category"))!=(b.get("evidence"),b.get("category")):
        reasons.append("independent_verdict_disagreement")
    if not set(a.get("supported_frames",[])) & set(b.get("supported_frames",[])):
        reasons.append("no_shared_supported_frame")
    return {"evidence":"unknown","category":"unknown","status":"abstained","reasons":reasons} if reasons else dict(b)


def snapshot_hash(snapshot: list[dict[str,Any]]) -> str:
    return hashlib.sha256(json.dumps(snapshot,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def reference_labels(path: Path, snapshot: list[dict[str,Any]]) -> dict[int,dict[str,Any]]:
    data=json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data,dict) or data.get("snapshot_sha256")!=snapshot_hash(snapshot) or not isinstance(data.get("labels"),list):
        raise ValueError("Reference labels must match this preclassification snapshot")
    result={}
    seen=set()
    for entry in data["labels"]:
        index=entry.get("index")
        if type(index) is not int or not 1<=index<=len(snapshot) or index in seen:
            raise ValueError("Invalid or duplicate reference candidate index")
        seen.add(index)
        evidence=entry.get("expected");category=entry.get("expected_category")
        if evidence is None and category is None:
            continue
        compatible={"visible_contact":CONTACT_CATEGORIES,"visible_corner":("corner_kick",),
                    "visible_no_contact":("none",)}
        if evidence not in compatible or (category is not None and category not in compatible[evidence]):
            raise ValueError(f"Invalid reference evidence/category for candidate {index}")
        result[index]={"expected":evidence,"expected_category":category}
    if not result:
        raise ValueError("Reference file contains no confirmed labels")
    return result


def reference_template(snapshot: list[dict[str,Any]],selected: list[tuple[int,Candidate,str|None]],manifest: Any) -> dict[str,Any]:
    entries=[]
    for index,candidate,_ in selected:
        source,local=manifest.locate(candidate.trigger_time)
        entries.append({"index":index,"candidate_id":candidate.candidate_id,
                        "source":source.name,"source_local_trigger":local,
                        "start":candidate.start,"trigger":candidate.trigger_time,"end":candidate.end,
                        "expected":None,"expected_category":None})
    return {"snapshot_sha256":snapshot_hash(snapshot),"labels":entries}


def label_metrics(results: list[dict[str,Any]],name: str) -> dict[str,int]:
    evidence_total=category_total=matches=category_matches=abstained=wrong=category_wrong=0
    for result in results:
        expected=result.get("expected");category=result.get("expected_category")
        if expected is None:
            continue
        decision=result["trials"].get(name,{}).get("gated",{})
        actual=decision.get("evidence","unknown")
        evidence_total+=1
        matches+=actual==expected
        abstained+=actual=="unknown"
        wrong+=actual not in ("unknown",expected)
        if category is not None:
            category_total+=1
            category_matches+=actual==expected and decision.get("category")==category
            category_wrong+=actual!="unknown" and (actual!=expected or decision.get("category")!=category)
    return {"human_label_total":evidence_total,"human_label_matches":matches,
            "human_label_abstained":abstained,"human_label_wrong":wrong,
            "human_category_total":category_total,"human_category_matches":category_matches,
            "human_category_wrong":category_wrong}


def audit_evidence(source: Path, output: Path, config: dict[str,Any], *, indices: list[int] | None=None,
                   labels: Path | None=None, references: Path | None=None, ffmpeg: str="ffmpeg",ffprobe: str="ffprobe",
                   progress: Callable[[float,str],None] | None=None) -> dict[str,Any]:
    database=output/"analysis.sqlite3";manifest_path=output/"source_manifest.json"
    if not database.is_file() or not manifest_path.is_file():
        raise ValueError("Evidence audit requires an existing full analysis")
    if labels is not None and (indices is not None or references is not None):
        raise ValueError("Select indices OR manually labeled actions")
    with TemporaryDirectory() as temp:
        manifest=prepare_source_timeline(source,Path(temp),ffmpeg,ffprobe)
    if json.loads(manifest_path.read_text(encoding="utf-8"))!=manifest.as_dict():
        raise ValueError("Source timeline differs from cached analysis")
    cfg=dict(config["qwen"],record_frame_hashes=True,structured_output=True)
    if cfg.get("precision","auto")=="auto":
        cfg["precision"]="bf16"
    count=max(3,min(8,int(cfg.get("frames_per_candidate",8)),int(cfg.get("max_review_frames",8))))
    store=AnalysisStore(database,read_only=True)
    try:
        snapshot=store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete",False) or snapshot is None:
            raise ValueError("Evidence audit requires complete detection snapshot")
        reference=reference_labels(references,snapshot) if references else {}
        if reference and indices is None:
            indices=sorted(reference)
        selected=labeled_candidates(labels,manifest.total_duration_seconds) if labels else select_candidates(snapshot,config,indices)
        if not selected:
            raise ValueError("No candidates selected")
        for _,candidate,expected in selected:
            prepare_review_window(candidate,manifest,manifest.total_duration_seconds)
            if labels and expected and (candidate.start<candidate.review_source_start or candidate.end>candidate.review_source_end):
                raise ValueError("A labeled action must not span source boundaries")
        parent=output/"debug"/"qwen_evidence_audit";parent.mkdir(parents=True,exist_ok=True)
        root=Path(mkdtemp(prefix="run_",dir=parent))
        report: dict[str,Any]={"status":"running","version":"0.16.34","selection":"labels" if labels else "snapshot",
            "selected":[i for i,_,_ in selected],"results":[],"report":str(root/"report.json"),
            "note":"No cached decisions or clips are modified. Tracking is corroboration, not proof; unlabeled results are not accuracy."}
        if not labels:
            template=reference_template(snapshot,selected,manifest)
            report["reference_template"]=template
            (root/"reference_labels.json").write_text(json.dumps(template,indent=2,ensure_ascii=False),encoding="utf-8")
        def save() -> None:
            (root/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        save()
        try:
            if progress: progress(0.,"Qwen: Modell laden")
            processor,model,device,report["load"]=load_qwen(cfg)
            generator=ReviewGenerator(processor,model,device,cfg)
            confidence=float(config["keeper"].get("minimum_ball_confidence",.15))
            detector=NativeBallDetector(config)
            for ordinal,(index,candidate,expected) in enumerate(selected):
                expected=reference.get(index,{}).get("expected",expected)
                result={"index":index,"candidate":candidate.as_dict(),"expected":expected,"expected_category":reference.get(index,{}).get("expected_category"),"trials":{}}
                report["results"].append(result)
                trials=result["trials"]
                try:
                    start=float(candidate.review_start);end=float(candidate.review_end)
                    # Preserve the source's exclusive end, but include a real
                    # observation exactly at the bounded action end if allowed.
                    source_end=float(candidate.review_source_end)
                    tracks=build_tracks(cached_observations(store,start,min(source_end,math.nextafter(end,math.inf)),confidence))
                    result["ball_tracks"]=track_report(tracks)
                    center,reason=(candidate.trigger_time,"manual_contact") if labels else choose_contact(tracks,candidate.trigger_time,start,min(end,source_end))
                    original_coverage=contact_coverage(tracks,center)
                    result["local_redetection"]={"status":"not_needed","cached_coverage":original_coverage}
                    if not original_coverage["adequate"] or reason.endswith("unverified"):
                        retry_report={"status":"failed","cached_coverage":original_coverage}
                        try:
                            if progress: progress(ordinal/len(selected),f"Native Ball ROI {index}")
                            retry,retry_report=retry_ball_observations(manifest,store,candidate,center,detector)
                            retry_tracks=build_tracks(retry)
                            retry_center,retry_reason=(center,"manual_contact") if labels else choose_contact(
                                retry_tracks,center,start,min(end,source_end))
                            retry_coverage=contact_coverage(retry_tracks,retry_center)
                            retry_report.update(cached_coverage=original_coverage,coverage=retry_coverage,
                                                tracks=track_report(retry_tracks),used=False)
                            # Never combine unrelated detector hypotheses or replace
                            # coherent cached evidence with low-confidence noise.
                            if retry_coverage["adequate"] and not original_coverage["adequate"]:
                                tracks=retry_tracks;center=retry_center;reason=retry_reason
                                retry_report["used"]=True
                        except Exception as exc:
                            retry_report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
                        result["local_redetection"]=retry_report
                    result["selected_contact_coverage"]=contact_coverage(tracks,center)
                    result["selected_ball_source"]="native_roi" if result["local_redetection"].get("used") else "cache"
                    result["contact_anchor"]={"timestamp":center,"reason":reason,"original_trigger":candidate.trigger_time}
                    base_rows=[]
                    base_times=sorted({min(t,math.nextafter(source_end,-math.inf)) for t in review_timestamps(candidate,count)})
                    baseline=extract_frames(manifest,candidate,count,store.keeper_box_at,
                        lambda t:store.ball_box_at(t,minimum_confidence=confidence),timestamps=base_times,capture_metadata=base_rows)
                    result["baseline_frames"]=base_rows
                    images,rows=focused_sequence(manifest,candidate,center,count,store,tracks)
                    result["focused_frames"]=rows
                    result["frame_coverage"]=frame_coverage(rows)
                    result["frame_coverage"].update(
                        before_contact=sum(r["contact_offset"]<0 for r in rows if not r.get("read_failed")),
                        after_contact=sum(r["contact_offset"]>0 for r in rows if not r.get("read_failed")),
                        supported_ball_frames=sum(r.get("ball_track") is not None for r in rows),
                        supported_before_contact=sum(r.get("ball_track") is not None and r["contact_offset"]<0 for r in rows),
                        supported_after_contact=sum(r.get("ball_track") is not None and r["contact_offset"]>0 for r in rows),
                        supported_close_contact=sum(r.get("normalized_gap") is not None and r["normalized_gap"]<=.18 for r in rows))
                    def run(name: str, imgs: list[Image.Image],prompt: str,constrain: bool,budget: int|None=None,
                            evidence_rows: list[dict[str,Any]]|None=None) -> None:
                        if progress: progress((ordinal*len(TRIAL_NAMES)+TRIAL_NAMES.index(name))/(len(selected)*len(TRIAL_NAMES)),f"Qwen Evidence {index}: {name}")
                        trials[name]=run_trial(generator,processor,root,imgs,prompt,constrain=constrain,budget=budget,rows=evidence_rows,expected=expected)
                        save()
                    run("baseline",baseline,review_prompt(len(baseline)),True)
                    prompt=structured_prompt(len(images))
                    run("roi_low",images,prompt,True,LOW_TOKENS,rows)
                    run("roi_high",images,prompt,True,HIGH_TOKENS,rows)
                    result["resolution_comparison"]=compare_resolution(trials["roi_low"],trials["roi_high"])
                    budget=HIGH_TOKENS if result["resolution_comparison"]["comparable"] else LOW_TOKENS
                    result["verification_budget"]=budget
                    run("observations",images,descriptive_prompt(len(images)),False,budget,rows)
                    # Free-text remains diagnostic only: never forward its
                    # unverified claims into the independent verifier.
                    run("verified",images,structured_prompt(len(images),verification=True),True,budget,rows)
                    reference_trial=trials["roi_high" if budget==HIGH_TOKENS else "roi_low"]
                    verified=trials["verified"]
                    result["verification_same_processor_pixels"]=same_processor_pixels(reference_trial,verified)
                    result["observation_same_processor_pixels"]=same_processor_pixels(trials["observations"],verified)
                    verified["independent_gated"]=verified.get("gated")
                    verified["gated"]=verify_agreement(reference_trial,verified)
                    verified["matches_expected"]=(verified["gated"]["evidence"]==expected) if expected is not None else None
                    if not result["verification_same_processor_pixels"] and verified["status"]=="reviewed":
                        verified["status"]="reference_input_mismatch"
                    save()
                except Exception as exc:
                    result.update(status="failed",error=f"{type(exc).__name__}: {exc}")
                    save()
            report["summary"]={name:{"completed":sum(t.get("status") in {"reviewed","observed"} for t in trials),
                "decisive_proposed":sum(t.get("proposed",{}).get("evidence") not in (None,"unknown") for t in trials),
                "decisive_gated":sum(t.get("gated",{}).get("evidence") not in (None,"unknown") for t in trials),
                **(label_metrics(report["results"],name) if name!="observations" else {"human_label_total":0})}
                for name in TRIAL_NAMES for trials in [[r["trials"].get(name,{}) for r in report["results"]]]}
            report["status"]="completed" if all(r.get("status")!="failed" and r.get("resolution_comparison",{}).get("comparable")
                and r.get("local_redetection",{}).get("status")!="failed"
                and len(r["trials"])==len(TRIAL_NAMES) and all(t["status"] in {"reviewed","observed"} for t in r["trials"].values()) for r in report["results"]) else "completed_with_errors"
        except QwenLoadError as exc:
            report.update(status="load_failed",load=exc.report,error=str(exc))
        save()
        report["archives"]=[str(path) for path in compact_archives(root)]
        return report
    finally:
        store.close()
