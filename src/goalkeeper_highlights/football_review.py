"""Read-only football-first review of selected cached timeline windows."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import time

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from .action_windows import prepare_review_window
from .game_context import sample_window
from .qwen_input_audit import select_candidates
from .qwen_review import parse_review_object
from .sources import prepare_source_timeline
from .store import AnalysisStore
from .vlm_backend import PROFILES, TransformersBackend, input_digest

CATEGORIES = {
    "A": "Goal defense: shot, save, catch, deflection, missed save, goal conceded, post/bar or near miss.",
    "B": "Space defense: dangerous cross, interception, rushing out, closing angle, one-on-one.",
    "C": "Distribution: receiving a backpass, controlling and passing, long kick, goal kick, throw or dribble by the selected keeper.",
    "D": "Set pieces: opponent corner, dangerous free kick or penalty against the defended goal.",
}


@dataclass(frozen=True)
class ReviewVariant:
    name: str
    mode: str = "frames"
    precision: str = "4bit"
    window_seconds: float = 12.
    stride_seconds: float = 9.
    image_token_budget: int = 768
    detail: bool = False
    evidence: bool = False
    reference: str | None = None
    target_fps: float | None = None


# Keep the original result reproducible. Change one input factor at a time
# relative to the named reference; combined is intentionally multifactorial.
VARIANTS = {v.name: v for v in (
    ReviewVariant("baseline"),
    ReviewVariant("video", mode="video", reference="baseline"),
    ReviewVariant("dense-6", mode="video", window_seconds=4., stride_seconds=2.,
                  target_fps=6.25, reference="video"),
    ReviewVariant("dense-12", mode="video", window_seconds=2., stride_seconds=1.,
                  target_fps=12.5, reference="dense-6"),
    ReviewVariant("highres", mode="video", image_token_budget=1536, reference="video"),
    ReviewVariant("detail", mode="video", image_token_budget=1536, detail=True, reference="highres"),
    ReviewVariant("evidence", mode="video", evidence=True, reference="video"),
    ReviewVariant("combined", mode="video", window_seconds=4., stride_seconds=2.,
                  target_fps=6.25, image_token_budget=1536, detail=True, evidence=True,
                  reference="dense-6"),
    ReviewVariant("bf16", precision="bf16", reference="baseline"),
)}


def select_variants(names: list[str] | None) -> list[ReviewVariant]:
    if names is None:
        return [VARIANTS["baseline"]]
    if names == ["all"]:
        return list(VARIANTS.values())
    if not names or len(set(names)) != len(names) or any(name not in VARIANTS for name in names):
        raise ValueError("Choose distinct football variants, or 'all' alone")
    # Load the same weights only once per precision, even if the user lists
    # a BF16 trial before a quantized one.
    return sorted((VARIANTS[name] for name in names), key=lambda v: v.precision != "4bit")


def detail_views(images: list[Image.Image], sequence: dict) -> tuple[list[Image.Image], list[dict]]:
    """Preserve the complete marked field, plus a native-pixel keeper crop.

    No guessed keeper center if the cache cannot establish a box. A fixed
    side panel preserves the video tensor shape and temporal correspondence.
    """
    result, metadata = [], []
    for image, row in zip(images, sequence["rows"], strict=True):
        w, h = image.size
        margin = max(32, round(w*.065))  # sample_window's external label strip
        field_h = h-margin
        panel_w = max(1, w//2)
        canvas = Image.new("RGB", (w+panel_w, h), "black")
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=max(12, round(w*.025)))
        except TypeError:
            font = ImageFont.load_default()
        draw.text((w+4, 2), "KEEPER DETAIL", fill="white", font=font)
        bounds = None
        box = row.get("keeper_box")
        if box is not None:
            x1,y1,x2,y2 = box
            cw = min(w, max(round(w*.22), math.ceil(4*(x2-x1))))
            ch = min(field_h, max(round(field_h*.35), math.ceil(3*(y2-y1))))
            x = max(0, min(w-cw, round((x1+x2-cw)/2)))
            y = max(0, min(field_h-ch, round((y1+y2-ch)/2)))
            bounds = [x,y,x+cw,y+ch]
            crop = image.crop((x,y+margin,x+cw,y+ch+margin))
            # The crop is taken before the model resize, not from its
            # already downscaled full-field representation.
            panel = ImageOps.contain(crop, (panel_w, field_h), Image.Resampling.LANCZOS)
            canvas.paste(panel, (w+(panel_w-panel.width)//2, margin+(field_h-panel.height)//2))
        else:
            draw.text((w+4, margin), "Unavailable", fill="white", font=font)
        result.append(canvas)
        metadata.append({"frame":row["frame"], "crop_bounds":bounds,
                         "native_field_size":[w,field_h], "composite_size":list(canvas.size)})
    return result, metadata


def football_prompt(count: int, *, evidence: bool = False, detail: bool = False) -> str:
    prompt = (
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

    if detail:
        prompt += (" The left panel is the entire field. The right panel is a zoom of the same instant, "
                   "not a second time or camera. A missing detail panel provides no evidence.")
    if evidence:
        prompt += (
            "\nEvidence rules: describe the visible ball path BEFORE and AFTER the kick, catch, shot or restart "
            "and identify which player acts. Cite distinct first and last FRAME labels of that actual action. "
            "Do not call a defender's clearance a goalkeeper save, or a backpass followed by a goalkeeper kick "
            "a shot. Do not infer a goal from a dive, player reaction or a ball disappearing: claim a goal ONLY "
            "when the ball is visibly across the defended goal line between the posts or in that net after the shot. "
            "A catch requires visible secure possession; a parry needs visible change of ball path attributable to "
            "the keeper. Do not assume a touch from proximity, posture or the yellow box. A long pass or clearance "
            "by the goalkeeper belongs to C, not A. Opponent corners, genuine goal-bound threats and active "
            "interceptions can still qualify without keeper contact; distinguish actual restarts from preparation. "
            "Ordinary play with the ball far away is none only if that is clearly visible. When ball path, actor, "
            "action or defended goal is unclear, choose unknown. Describe only what is visible within these frames, "
            "not what might happen next; do not extend an action beyond the evidence."
        )
    return prompt


def decode_football(raw: str, rows: list[dict], generation: dict, *, evidence: bool = False) -> dict:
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
        if evidence and a == b:
            return unknown("insufficient_temporal_evidence")
        if not isinstance(description, str) or not description.strip():
            return unknown("missing_description")
        mapped.append({**event, "start": rows[a-1]["timestamp"], "end": rows[b-1]["timestamp"]})
    return {"status": status, "events": mapped, "reason": ""}


def review_windows(manifest, start: float, end: float, window: float = 12., stride: float = 9.):
    if not all(map(math.isfinite, (start, end))) or not 0 <= start < end <= manifest.total_duration_seconds:
        raise ValueError("Invalid global review time range")
    if not 0 < stride <= window or not math.isfinite(window):
        raise ValueError("Invalid review window geometry")
    for source in manifest.files:
        lo = max(start, source.global_start_seconds)
        hi = min(end, source.global_end_seconds)
        while lo < hi:
            stop = min(lo+window, hi)
            yield source, lo, stop
            if stop >= hi:
                break
            lo += stride


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _gpu_memory() -> dict:
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"free_mib":round(free/2**20, 1), "total_mib":round(total/2**20, 1),
            "allocated_mib":round(torch.cuda.memory_allocated()/2**20, 1),
            "reserved_mib":round(torch.cuda.memory_reserved()/2**20, 1)}


def _summarize(entries: list[dict]) -> dict:
    return {"counts":dict(Counter(e["decision"]["status"] for e in entries)),
            "categories":dict(Counter(event["category"] for e in entries for event in e["decision"]["events"])),
            "errors":sum("error" in e for e in entries),
            "generation_seconds":round(sum(e.get("generation", {}).get("generation_seconds", 0.)
                                            for e in entries), 3)}


def _pair_input_comparisons(report: dict) -> None:
    # Paired windows only. Dense windows intentionally change temporal extent,
    # so they cannot be claimed as pixel-identical comparisons.
    entries = {(e["variant"], e["selection"], e["source"], e["start"], e["end"]):e
               for e in report["windows"]}
    for e in report["windows"]:
        reference = VARIANTS[e["variant"]].reference
        if reference is None:
            continue
        other = entries.get((reference, e["selection"], e["source"], e["start"], e["end"]))
        if other is None or "sequence" not in other or "sequence" not in e:
            e["reference_input"] = {"variant":reference, "paired":False}
            continue
        a,b = e["sequence"],other["sequence"]
        pa,pb = (x.get("generation", {}).get("processor", {}) for x in (e,other))
        sizes_a,sizes_b = pa.get("prepared_sizes"),pb.get("prepared_sizes")
        load_a = report["loads"][VARIANTS[e["variant"]].precision].get("metadata", {})
        load_b = report["loads"][VARIANTS[reference].precision].get("metadata", {})
        hash_a,hash_b = load_a.get("commit_hash"),load_b.get("commit_hash")
        e["reference_input"] = {
            "variant":reference, "paired":True,
            "same_checkpoint_revision":hash_a == hash_b if hash_a and hash_b else None,
            "same_full_field_pixels":a["input_sha256"] == b["input_sha256"],
            "same_source_frames":[r["source_frame"] for r in a["rows"]] == [r["source_frame"] for r in b["rows"]],
            "same_prepared_pixels":bool(pa.get("prepared_sha256")) and pa.get("prepared_sha256") == pb.get("prepared_sha256"),
            "prepared_sizes":sizes_a, "reference_prepared_sizes":sizes_b,
        }


def football_review(source: Path, output: Path, config: dict, *, indices=None, ranges=None,
                    variants: list[str] | None = None, ffmpeg="ffmpeg", ffprobe="ffprobe", progress=None) -> dict:
    selected = select_variants(variants)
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
        plans = {v.name:[(selection, index, item, a, b)
                         for selection,(index,start,end) in enumerate(selections, 1)
                         for item,a,b in review_windows(manifest, start, end, v.window_seconds, v.stride_seconds)]
                 for v in selected}
        total = sum(map(len, plans.values()))
        if not total:
            raise ValueError("No review windows selected")
        parent = output/"debug"/"football_review"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="run_", dir=parent))
        path = root/"report.json"
        report = {"status":"running", "report":str(path), "model":"qwen3-8b",
                  "categories":CATEGORIES, "windows_total":total, "windows":[], "loads":{},
                  "selections":[{"selection":i,"candidate":idx,"start":a,"end":b}
                                for i,(idx,a,b) in enumerate(selections,1)],
                  "variants":{v.name:{**asdict(v),"status":"pending","windows_total":len(plans[v.name])}
                              for v in selected},
                  "note":"Experimental visual proposals, not verified accuracy. Overlapping windows are not distinct highlights. "
                         "Existing analysis and clips unchanged; no automatic production model selection."}
        def save():
            temp_path = path.with_suffix(".tmp")
            temp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            temp_path.replace(path)
        save()
        completed = 0
        started = time.perf_counter()
        try:
            for precision in dict.fromkeys(v.precision for v in selected):
                group = [v for v in selected if v.precision == precision]
                backend = None
                load = {"status":"running", "requested_precision":precision}
                report["loads"][precision] = load
                try:
                    _release_cuda()
                    load["memory_before"] = _gpu_memory()
                    backend = TransformersBackend(replace(PROFILES["qwen3-8b"], precision=precision))
                    load.update(status="loaded", metadata=backend.load_metadata, memory_after=_gpu_memory())
                    save()
                    for v in group:
                        summary = report["variants"][v.name]
                        summary["status"] = "running"
                        entries = []
                        for selection,index,item,a,b in plans[v.name]:
                            if progress:
                                progress(completed/total, f"Football review {v.name}")
                            entry = {"variant":v.name, "selection":selection, "candidate":index,
                                     "source":str(item.path),"start":a,"end":b}
                            entries.append(entry)
                            report["windows"].append(entry)
                            images = None
                            try:
                                images, sequence = sample_window(item,a,b,24,store.keeper_box_at)
                                entry["sequence"] = sequence
                                if v.target_fps is not None:
                                    entry["sampling"] = {"target_fps":v.target_fps,
                                                         "effective_fps":sequence["fps"],
                                                         "target_met":sequence["fps"] >= v.target_fps-1e-6}
                                if v.detail:
                                    images, entry["detail_views"] = detail_views(images, sequence)
                                prompt = football_prompt(len(images), evidence=v.evidence, detail=v.detail)
                                entry["prompt"] = prompt
                                entry["model_input_sha256"] = input_digest(images)
                                if torch.cuda.is_available():
                                    torch.cuda.reset_peak_memory_stats()
                                raw, generation = backend.generate(images,sequence["fps"],v.mode,prompt,
                                                                   image_token_budget=v.image_token_budget)
                                entry.update(raw=raw, generation=generation)
                                if v.mode == "video" and not generation.get("processor", {}).get("temporal_frame_count_verified"):
                                    raise ValueError("Native video frame count was not verified")
                                entry["decision"] = decode_football(raw,sequence["rows"],generation,evidence=v.evidence)
                            except Exception as exc:
                                reason = f"{type(exc).__name__}: {exc}"
                                entry["error"] = reason
                                entry["decision"] = {"status":"unknown","events":[],"reason":reason}
                            finally:
                                if torch.cuda.is_available():
                                    entry["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
                                    entry["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved()/2**20, 1)
                                del images
                            if "error" in entry:
                                _release_cuda()
                            completed += 1
                            save()
                        summary.update(_summarize(entries))
                        summary["status"] = ("failed" if summary["errors"] == len(entries) else
                                             "completed_with_errors" if summary["errors"] else "completed")
                        summary["selections"] = {str(i):_summarize([e for e in entries if e["selection"] == i])
                                                   for i in range(1,len(selections)+1)}
                        save()
                except Exception as exc:
                    load.update(status="failed" if backend is None else "error",
                                error=f"{type(exc).__name__}: {exc}")
                    for v in group:
                        summary = report["variants"][v.name]
                        if summary["status"] in ("pending","running"):
                            summary.update(status="load_failed" if backend is None else "failed", error=load["error"])
                            completed += len(plans[v.name]) - sum(e["variant"] == v.name for e in report["windows"])
                    save()
                finally:
                    if backend is not None:
                        backend.close()
                    del backend
                    _release_cuda()
            report.update(_summarize(report["windows"]))
            _pair_input_comparisons(report)
            statuses = [v["status"] for v in report["variants"].values()]
            report["status"] = ("completed" if all(s == "completed" for s in statuses) else
                                "failed" if all(s in ("failed","load_failed") for s in statuses) else "completed_with_errors")
            if progress:
                progress(1., "Football review complete")
        except Exception as exc:
            report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        except KeyboardInterrupt:
            report["status"] = "interrupted"
            raise
        finally:
            report["wall_seconds"] = round(time.perf_counter()-started, 3)
            save()
        return report
    finally:
        store.close()
