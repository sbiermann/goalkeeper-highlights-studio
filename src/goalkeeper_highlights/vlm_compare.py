"""Read-only comparison of local vision-language models and temporal input modes."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory, mkdtemp
import time
from typing import Any, Callable

import cv2
from PIL import Image, ImageDraw, ImageFont
import torch

from .action_windows import prepare_review_window
from .qwen_action_episodes import action_episodes, episode_decision
from .qwen_ball_evidence import build_tracks, cached_observations
from .qwen_contact_quality import ContactPose
from .qwen_evidence_audit import (focused_sequence, structured_prompt, decode_action, plausibility_gate,
    reference_labels, reference_template, snapshot_hash, chain_metrics, label_metrics)
from .qwen_input_audit import select_candidates
from .sources import prepare_source_timeline
from .store import AnalysisStore
from .vlm_backend import DEFAULT_MODELS, PROFILES, TransformersBackend, input_digest, gated_access_hint
from .vlm_quality import (decode_comparison, localization_prompt, motion_prompt,
                          decode_stage, corroborate_stages)
from .vlm_ball_search import TiledBallDetector, native_search, merge_observations

MODES=("frames","video")
FRAME_COUNT=12


def uniform_schedule(start: float,end: float,source_start: float,native_fps: float,
                     count: int=FRAME_COUNT,center: float | None=None,target_fps: float=6.25) -> tuple[list[float],float]:
    """Evenly spaced, real source frame indices; never duplicate or cross a source."""
    if not math.isfinite(native_fps) or native_fps<=0:
        raise ValueError("Invalid source FPS")
    first=math.ceil((start-source_start)*native_fps-1e-7)
    last=math.ceil((end-source_start)*native_fps-1e-7)-1
    count=min(count,last-first+1)
    count-=count%2  # Qwen temporal patch size is two.
    if count<4:
        raise ValueError("Not enough source frames for a temporal comparison")
    stride=max(1,(last-first)//(count-1))
    if center is not None:
        stride=min(stride,max(1,round(native_fps/target_fps)))
        anchor=round((center-source_start)*native_fps)
        first=max(first,min(last-stride*(count-1),anchor-stride*(count//2)))
    return [source_start+(first+i*stride)/native_fps for i in range(count)],native_fps/stride


def labeled_frames(images: list[Image.Image],rows: list[dict[str,Any]]) -> list[Image.Image]:
    """Same keeper hypothesis and readable frame ID in both modalities."""
    result=[]
    for i,(image,row) in enumerate(zip(images,rows,strict=True),1):
        try:
            font=ImageFont.load_default(size=max(18,round(image.width*.045)))
        except TypeError:
            font=ImageFont.load_default()
        # Add an external strip; don't cover native scene content.
        margin=max(26,round(image.width*.065))
        canvas=Image.new("RGB",(image.width,image.height+margin),"black")
        canvas.paste(image,(0,margin))
        draw=ImageDraw.Draw(canvas)
        draw.text((4,2),f"FRAME {i}",font=font,fill="white")
        keeper=row.get("keeper_box")
        if keeper is not None:
            x,y,_,_=row["crop_bounds"]
            a,b,c,d=keeper
            draw.rectangle((a-x,b-y+margin,c-x,d-y+margin),outline="#ffd400",width=max(2,round(image.width/300)))
        result.append(canvas)
    return result


def make_sequence(manifest,candidate,center,store,tracks,pose,overview: bool,frame_count: int=FRAME_COUNT,target_fps: float=6.25) -> tuple[list[Image.Image],dict[str,Any]]:
    item,_=manifest.locate(center)
    cap=cv2.VideoCapture(str(item.path))
    try:
        native_fps=float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    start=max(float(candidate.review_start),item.global_start_seconds)
    end=min(float(candidate.review_end),item.global_end_seconds)
    stamps,fps=uniform_schedule(start,end,item.global_start_seconds,native_fps,
                                count=frame_count,center=None if overview else center,target_fps=target_fps)
    images,rows=focused_sequence(manifest,candidate,center,len(stamps),store,tracks,
                                  pose=pose,stamps_override=stamps,padding=1.1 if overview else .5)
    if len(images)!=len(stamps) or len(rows)!=len(stamps) or any(not r.get("decoder_aligned") for r in rows):
        raise ValueError("Uniform sequence contains missing or misaligned decoded frames")
    actual=[r["actual_timestamp"] for r in rows]
    if any(abs((b-a)-1/fps)>.025 for a,b in zip(actual,actual[1:])):
        raise ValueError("Decoded video timing does not match the sampled FPS")
    # Require exact source-frame spacing as well as time alignment.
    indices=[r["decoder_frame_index"] for r in rows]
    if any(b-a!=indices[1]-indices[0] for a,b in zip(indices,indices[1:])) or indices[1]<=indices[0]:
        raise ValueError("Non-uniform or duplicate source-frame indices")
    images=labeled_frames(images,rows)
    return images,{"center":center,"overview":overview,"source":item.name,"fps":fps,
                   "native_fps":native_fps,"frame_count":len(images),"rows":rows,"target_fps":None if overview else target_fps,
                   "input_sha256":input_digest(images)}


def response_object(raw: str) -> str:
    """Only unwrap explicit reasoning/answer delimiters, never search arbitrary JSON."""
    result=raw.strip()
    if "</think>" in result:
        result=result.split("</think>",1)[1].strip()
    match=re.fullmatch(r"<answer>\s*(.*?)\s*</answer>",result,flags=re.S)
    return match.group(1).strip() if match else result


def compare_trial(backend,images,sequence,mode,*,experimental=False) -> dict[str,Any]:
    trial={"status":"running","seconds":0.}
    start=time.perf_counter()
    try:
        prompt=structured_prompt(len(images),quality=True).replace("description (short visible observation)", "description (short visible observation, maximum 160 characters)")+(
            " Yellow box identifies the tracked goalkeeper hypothesis only, not a confirmed action. "
            "Read the visible FRAME numbers. If the ball is clearly elsewhere, choose no_contact; "
            "if the ball or touch is not visible, choose unknown. Describe only this sequence. "+
            f"Consecutive frames are {1/sequence['fps']:.3f} seconds apart.")
        if experimental:
            prompt+=" Return the final JSON inside <answer> and </answer> after any reasoning."
        trial["prompt"]=prompt
        # Independently observe location and motion before assigning a category.
        # Neither the previous model nor its narrative becomes a prompt label.
        trial["stages"]={}
        for name,stage_prompt in (("localization",localization_prompt(len(images))),
                                  ("motion",motion_prompt(len(images)))):
            stage={"prompt":stage_prompt}
            trial["stages"][name]=stage
            try:
                reply,info=backend.generate(images,sequence["fps"],mode,stage_prompt)
                stage.update(raw=reply,generation=info)
                if info.get("input_sha256")!=sequence["input_sha256"]:
                    raise ValueError("Stage input digest differs from the frozen source sequence")
                if not info.get("loop_stopped") and not info.get("token_limit_reached"):
                    result,changes=decode_stage(response_object(reply),len(images),name)
                    stage.update(parsed=result,normalizations=changes)
                stage["status"]="reviewed" if stage.get("parsed") is not None else "invalid"
            except Exception as exc:
                stage.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        raw,meta=backend.generate(images,sequence["fps"],mode,prompt)
        trial.update(status="reviewed",raw=raw,generation=meta)
        if meta["input_sha256"]!=sequence["input_sha256"]:
            raise ValueError("Backend input digest differs from the frozen source sequence")
        if meta.get("loop_stopped") or meta.get("token_limit_reached"):
            trial["status"]="generation_incomplete"
            trial["gated"]={"evidence":"unknown","category":"unknown","reasons":["generation_incomplete"]}
        else:
            proposed,changes=decode_comparison(response_object(raw),len(images),meta)
            trial["proposed"]=proposed
            trial["normalizations"]=changes
            trial["tracking_gate"]=plausibility_gate(proposed,sequence["rows"])
            trial["gated"]=corroborate_stages(trial["tracking_gate"],proposed,
                trial["stages"]["localization"].get("parsed"),trial["stages"]["motion"].get("parsed"))
        if torch.cuda.is_available():
            trial["peak_cuda_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20,1)
    except Exception as exc:
        trial.update(status="failed",error_type=type(exc).__name__,error=str(exc),
                     gated={"evidence":"unknown","category":"unknown","reasons":["backend_failed"]})
    finally:
        trial["seconds"]=time.perf_counter()-start
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return trial


def aggregate_candidates(sequences: list[dict[str,Any]],trials: dict,mode: str,refs: dict) -> list[dict[str,Any]]:
    results=[]
    for index in sorted({s["index"] for s in sequences}):
        phases=[]
        for s in sequences:
            if s["index"]!=index:
                continue
            t=trials.get(s["id"],{}).get(mode,{})
            # Whole-window overview assesses context, not a duplicate action.
            # Only distinct local windows contribute positive action phases.
            g=t.get("gated",{})
            if s["overview"] and g.get("evidence")!="visible_no_contact":
                continue
            phases.append({"center":s["center"],"gated":g})
        # Overlapping frame rates can disagree on the same physical contact.
        # Withhold contradictory claims rather than emit two different actions.
        conflicts=set()
        def positive(g):
            return g.get("evidence")=="visible_contact" or (g.get("evidence")=="visible_no_contact" and g.get("actor")=="field_player")
        for i,phase in enumerate(phases):
            a=phase["gated"]
            if not positive(a):
                continue
            for j in range(i+1,len(phases)):
                b=phases[j]["gated"]
                if positive(b) and (a.get("category"),a.get("actor"))!=(b.get("category"),b.get("actor")) and any(
                        abs(x-y)<=.12 for x in a.get("contact_times",[]) for y in b.get("contact_times",[])):
                    conflicts.update((i,j))
        for i in conflicts:
            g=phases[i]["gated"]
            phases[i]["gated"]={**g,"evidence":"unknown","category":"unknown","actor":"unknown",
                                  "reasons":[*g.get("reasons",[]),"overlapping_rate_contact_conflict"]}
        # An unknown overview must not be interpreted as verified absence.
        decision=episode_decision(phases)
        if conflicts:
            decision["conflicting_phase_count"]=len(conflicts)
        if decision["evidence"]=="visible_no_contact" and any(
                trials.get(s["id"],{}).get(mode,{}).get("gated",{}).get("evidence")!="visible_no_contact"
                for s in sequences if s["index"]==index):
            decision={"evidence":"unknown","category":"unknown","actions":decision["actions"],"status":"abstained"}
        results.append({"index":index,**refs.get(index,{}),"episode_decision":decision})
    return results


def prepare_ball_evidence(manifest,candidate,store,detector,cached,start,end):
    """Scan all candidate context at >=5 FPS, then all native frames around phases."""
    source,_=manifest.locate(candidate.trigger_time)
    cap=cv2.VideoCapture(str(source.path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    diagnostic={"status":"running","cached_observations":len(cached),"scans":[]}
    values=list(cached)
    tracks=build_tracks(values)
    plans=action_episodes(tracks,candidate.trigger_time,start,end)
    try:
        if not math.isfinite(fps) or fps<=0:
            raise ValueError("Invalid source FPS for ball search")
        first=math.ceil((max(start,source.global_start_seconds)-source.global_start_seconds)*fps-1e-7)
        last=math.ceil((min(end,source.global_end_seconds)-source.global_start_seconds)*fps-1e-7)
        def stamps(indices):
            return [source.global_start_seconds+i/fps for i in indices]
        seen=set()
        found,scan=native_search(manifest,candidate,store,detector,stamps(range(first,last,max(1,int(fps/5)))),seen)
        values.extend(found)
        diagnostic["scans"].append({"phase":"wide",**scan})
        tracks=build_tracks(merge_observations(values,source.global_start_seconds,fps))
        plans=action_episodes(tracks,candidate.trigger_time,start,end)
        dense=set()
        for p in plans:
            anchor=round((p.center-source.global_start_seconds)*fps)
            radius=math.ceil(fps*1.2)
            dense.update(range(max(first,anchor-radius),min(last,anchor+radius+1)))
        found,scan=native_search(manifest,candidate,store,detector,stamps(sorted(dense)),seen)
        values.extend(found)
        diagnostic["scans"].append({"phase":"native_contact",**scan})
        tracks=build_tracks(merge_observations(values,source.global_start_seconds,fps))
        # Keep the already densely scanned hypotheses as well as newly found
        # phases; the latter receive an additional dense scan before freezing.
        updated=action_episodes(tracks,candidate.trigger_time,start,end)
        extra=set()
        for p in updated:
            anchor=round((p.center-source.global_start_seconds)*fps)
            radius=math.ceil(fps*1.2)
            extra.update(range(max(first,anchor-radius),min(last,anchor+radius+1)))
        found,scan=native_search(manifest,candidate,store,detector,stamps(sorted(extra-dense)),seen)
        values.extend(found)
        diagnostic["scans"].append({"phase":"new_contact",**scan})
        tracks=build_tracks(merge_observations(values,source.global_start_seconds,fps))
        plans=updated
        diagnostic["status"]="completed"
    except Exception as exc:
        diagnostic.update(status="partial_or_failed",error=f"{type(exc).__name__}: {exc}")
    diagnostic["tracks"]=len(tracks)
    diagnostic["episodes"]=[asdict(p) for p in plans]
    return tracks,plans,diagnostic


def compare_models(source: Path,output: Path,config: dict[str,Any],*,models: list[str] | None=None,
                   indices: list[int] | None=None,references: Path | None=None,frame_count: int=FRAME_COUNT,
                   ffmpeg: str="ffmpeg",ffprobe: str="ffprobe",progress: Callable|None=None,ball_model: str|None=None) -> dict[str,Any]:
    if frame_count not in (8,12,16):
        raise ValueError("Choose 8, 12 or 16 frames per comparison sequence")
    names=list(DEFAULT_MODELS if models is None else models)
    if not names or len(set(names))!=len(names) or any(n not in PROFILES for n in names):
        raise ValueError("Choose distinct supported visual-model profiles")
    database=output/"analysis.sqlite3"
    manifest_path=output/"source_manifest.json"
    if not database.is_file() or not manifest_path.is_file():
        raise ValueError("VLM comparison requires a complete existing analysis")
    with TemporaryDirectory() as temp:
        manifest=prepare_source_timeline(source,Path(temp),ffmpeg,ffprobe)
    if manifest.as_dict()!=json.loads(manifest_path.read_text(encoding="utf-8")):
        raise ValueError("Source timeline differs from cached analysis")
    parent=output/"debug"/"vlm_model_comparison"
    parent.mkdir(parents=True,exist_ok=True)
    root=Path(mkdtemp(prefix="run_",dir=parent))
    report={"version":"0.16.39","status":"running","report":str(root/"report.json"),
            "note":"Diagnostic only. No cached classifications/clips changed. No accuracy or winner without human labels.",
            "sequences":[],"models":{},"requested_frames_per_sequence":frame_count}
    def save():
        (root/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    store=AnalysisStore(database,read_only=True)
    try:
        snapshot=store.get_state("preclassification_candidates")
        if not store.get_state("detection_complete",False) or snapshot is None:
            raise ValueError("Complete preclassification snapshot required")
        refs=reference_labels(references,snapshot) if references else {}
        selected=select_candidates(snapshot,config,indices if indices is not None else sorted(refs) if refs else None)
        if not selected:
            raise ValueError("No candidates selected")
        report["snapshot_sha256"]=snapshot_hash(snapshot)
        report["selected"]=[i for i,_,_ in selected]
        report["reference_template"]=reference_template(snapshot,selected,manifest)
        pose=ContactPose(config["qwen"].get("audit_pose_model","yolo11s-pose.pt"))
        detector=TiledBallDetector(ball_model or config["yolo"]["model"])
        report["ball_search"]={"checkpoint":detector.checkpoint,"candidates":{}}
        for index,candidate,_ in selected:
            if progress: progress(0.,f"VLM Kandidat {index}: native Ballsuche und Bildsequenzen")
            prepare_review_window(candidate,manifest,manifest.total_duration_seconds)
            start=float(candidate.review_start)
            end=min(float(candidate.review_end),float(candidate.review_source_end))
            cached=cached_observations(store,start,end,float(config["keeper"].get("minimum_ball_confidence",.15)))
            tracks,plans,search=prepare_ball_evidence(manifest,candidate,store,detector,cached,start,end)
            report["ball_search"]["candidates"][str(index)]=search
            windows=[(candidate.trigger_time,True,6.25)]
            windows.extend((p.center,False,rate) for p in plans for rate in (6.25,12.5,25.))
            for ordinal,(center,overview,rate) in enumerate(windows):
                seqid=f"{index:04d}-{ordinal:02d}"
                seq={"id":seqid,"index":index,"center":center,"overview":overview,"status":"running"}
                report["sequences"].append(seq)
                try:
                    images,metadata=make_sequence(manifest,candidate,center,store,tracks,pose,overview,frame_count,rate)
                    seq.update(metadata,status="prepared")
                    folder=root/"inputs"/seqid
                    folder.mkdir(parents=True)
                    for n,image in enumerate(images,1):
                        image.save(folder/f"{n:02d}.png")
                except Exception as exc:
                    seq.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        report["pose_error"]=pose.error
        del pose
        detector.close()
        del detector
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        save()
    finally:
        store.close()
    # Persist only one lossless input set; reload exactly the same bytes across
    # all serial model runs. No simultaneous GPU-resident models.
    for number,name in enumerate(names):
        profile=PROFILES[name]
        entry={"profile":asdict(profile),"status":"loading","trials":{}}
        report["models"][name]=entry
        backend=None
        started=time.perf_counter()
        try:
            if progress: progress(number/len(names),f"VLM {name}: Modell laden")
            backend=TransformersBackend(profile)
            entry["load"]=backend.load_metadata
            entry["status"]="reviewing"
            for j,seq in enumerate(report["sequences"]):
                if seq["status"]!="prepared":
                    continue
                folder=root/"inputs"/seq["id"]
                images=[]
                for filename in sorted(folder.glob("*.png")):
                    with Image.open(filename) as image:
                        images.append(image.convert("RGB"))
                if input_digest(images)!=seq["input_sha256"]:
                    raise ValueError("Frozen input integrity failure")
                pair=entry["trials"].setdefault(seq["id"],{})
                for k,mode in enumerate(MODES):
                    if progress: progress((number+(j+k/2)/len(report["sequences"]))/len(names),f"VLM {name}: {seq['id']} {mode}")
                    pair[mode]=compare_trial(backend,images,seq,mode,experimental=profile.experimental)
                    save()
            entry["summary"]={}
            entry["paired_inputs"]={
                "same_native_input":sum(pair.get("frames",{}).get("generation",{}).get("input_sha256") is not None
                    and pair["frames"]["generation"]["input_sha256"]==pair.get("video",{}).get("generation",{}).get("input_sha256")
                    for pair in entry["trials"].values()),
                "same_preprocessor_pixels":sum(pair.get("frames",{}).get("generation",{}).get("processor",{}).get("prepared_sha256") is not None
                    and pair["frames"]["generation"]["processor"]["prepared_sha256"]==pair.get("video",{}).get("generation",{}).get("processor",{}).get("prepared_sha256")
                    for pair in entry["trials"].values()),
                "verified_temporal_frame_count":sum(bool(pair.get("video",{}).get("generation",{}).get("processor",{}).get("temporal_frame_count_verified"))
                    for pair in entry["trials"].values())}
            for mode in MODES:
                all_trials=[t[mode] for t in entry["trials"].values() if mode in t]
                candidates=aggregate_candidates(report["sequences"],entry["trials"],mode,refs)
                entry["summary"][mode]={"attempted":len(all_trials),"status_counts":dict(Counter(t["status"] for t in all_trials)),
                    "proposed_categories":dict(Counter(t.get("proposed",{}).get("category") or "invalid" for t in all_trials)),
                    "stage_status_counts":{name:dict(Counter(t.get("stages",{}).get(name,{}).get("status","not_run") for t in all_trials)) for name in ("localization","motion")},
                    "normalization_counts":dict(Counter(c["field"] for t in all_trials for c in t.get("normalizations",[]))),
                    "gated_categories":dict(Counter(t.get("gated",{}).get("category","unknown") for t in all_trials)),
                    "candidates":candidates,"action_chain":chain_metrics(candidates),
                    "label_metrics":label_metrics([{**r,"trials":{"aggregate":{"gated":r["episode_decision"]}}} for r in candidates],"aggregate")}
            entry["status"]="completed" if all(
                t["status"]=="reviewed" and not any(stage.get("status")=="failed" for stage in t.get("stages",{}).values()) for pair in entry["trials"].values() for t in pair.values()) and entry["trials"] else "completed_with_errors"
        except Exception as exc:
            entry.update(status="failed" if backend is not None else "load_failed",error_type=type(exc).__name__,error=str(exc))
            hint=gated_access_hint(profile,exc)
            if hint:
                entry["access_required"]=hint
        finally:
            if backend is not None:
                backend.close()
            backend=None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            entry["seconds"]=time.perf_counter()-started
            save()
    report["status"]="completed" if all(e["status"]=="completed" for e in report["models"].values()) and all(
        s["status"]=="prepared" for s in report["sequences"]) and all(
        s["status"]=="completed" for s in report["ball_search"]["candidates"].values()) else "completed_with_errors"
    report["production_model_changed"]=False
    save()
    return report
