"""No-contact game situations must be discoverable without any contact candidates."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from goalkeeper_highlights import game_context as gc
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.sources import SourceItem, SourceManifest


def manifest(*durations):
    items = []
    offset = 0.
    for index, length in enumerate(durations):
        items.append(SourceItem(f"source{index}.mp4", f"source{index}.mp4", length, offset, offset+length))
        offset += length
    return SourceManifest("directory", "test", offset, items)


def sequence(times, marker=True):
    return {"rows": [{"frame": i+1, "source_frame": round(t*100), "timestamp": t,
                      "keeper_box": [0,0,10,10] if marker else None} for i,t in enumerate(times)],
            "fps": 2., "input_sha256": "test"}


def raw_event(category, a=1, b=2, c=3, **overrides):
    event = {"category": category, "target": "defended_goal", "first_frame": a, "event_frame": b,
             "last_frame": c, "confidence": .85, "description": "Visible event.", **overrides}
    return json.dumps({"status": "events", "events": [event]})


def test_scan_covers_all_sources_and_tail_without_candidates():
    m = manifest(19, 13)
    windows = gc.scan_windows(m, 31., {"window_seconds": 8, "stride_seconds": 6})
    assert [(s.name, a, b) for s,a,b in windows] == [
        ("source0.mp4",0,8), ("source0.mp4",6,14), ("source0.mp4",12,19),
        ("source1.mp4",19,27), ("source1.mp4",25,31)]
    with pytest.raises(ValueError):
        gc.scan_windows(m, 31., {"window_seconds": 6, "stride_seconds": 8})


@pytest.mark.parametrize("category", gc.EVENTS)
def test_no_contact_required_for_game_context(category):
    response = gc.decode_context(raw_event(category), sequence([5.,6.,7.]), tuple(gc.EVENTS), {}, .65)
    assert response["status"] == "events"
    event = response["events"][0]
    c = gc.make_candidate(event, event, manifest(20).files[0], 20., {}, "context-1", 1)
    assert c.accepted and c.category == category and c.contact_frames == 0
    assert c.keeper_track_id is None and c.ball_confidence == 0.
    assert c.start == 0 and c.end > c.action_end
    assert not c.score_breakdown["game_context_contact_measured"]


@pytest.mark.parametrize("response,reason", [
    (raw_event("goal_conceded", b=0), "invalid_frame_references"),
    (raw_event("corner_kick", a=2, b=2, c=2), "invalid_frame_references"),
    (raw_event("goal_conceded", b=4), "invalid_frame_references"),
    (raw_event("corner_kick", target="opponent_goal"), "irrelevant_or_unverified_target"),
    (raw_event("goal_conceded", confidence="0.9"), "invalid_event_values"),
    (raw_event("goal_conceded", confidence=.3), "low_confidence"),
    (raw_event("ordinary_pass"), "irrelevant_or_unverified_target"),
    ('{"status":"none","events":[{}]}', "invalid_events"),
    ('{"status":"events","events":[]}', "invalid_events"),
    ('{"status":"none","status":"unknown","events":[]}', "invalid_json"),
])
def test_bad_event_or_wrong_goal_remains_unknown(response, reason):
    result = gc.decode_context(response, sequence([1.,2.,3.]), tuple(gc.EVENTS), {}, .65)
    assert result == {"status":"unknown","events":[], "reason":reason}


def test_unknown_is_not_none_and_requires_defended_goal():
    for status in ("unknown","none"):
        raw = json.dumps({"status":status,"events":[]})
        assert gc.decode_context(raw, sequence([1.,2.,3.]), tuple(gc.EVENTS), {}, .65)["status"] == status
    assert gc.decode_context(raw_event("corner_kick"), sequence([1.,2.,3.], False), tuple(gc.EVENTS), {}, .65)["reason"] == "defended_goal_unidentified"
    assert gc.decode_context(raw_event("goal_conceded"), sequence([1.,2.,3.]), tuple(gc.EVENTS), {"loop_stopped":True}, .65)["status"] == "unknown"


def test_confirmation_compares_real_event_time_not_frame_labels():
    a = gc.decode_context(raw_event("corner_kick"), sequence([1.,2.,3.]), tuple(gc.EVENTS), {}, .65)["events"][0]
    verified = gc.decode_context(raw_event("corner_kick",2,3,4), sequence([0.,1.,2.,3.]), tuple(gc.EVENTS), {}, .65)["events"]
    assert gc.matching_event(a, verified, 1.5)
    assert not gc.matching_event(a, [{**verified[0], "trigger":9.}], 1.5)
    assert not gc.matching_event(a, [{**verified[0], "category":"goal_conceded"}], 1.5)


def test_merge_keeps_context_margin_and_distinct_source_actions():
    m = manifest(40,40)
    event = {"category":"corner_kick","start":10.,"trigger":12.,"end":14.,"confidence":.9,"description":"Corner"}
    first = gc.make_candidate(event,event,m.files[0],80.,{},"context-1",1)
    duplicate = gc.make_candidate(event,event,m.files[0],80.,{},"context-2",2)
    goal = {**event,"category":"goal_conceded","start":14.,"trigger":15.,"end":16.}
    second = gc.make_candidate(goal,goal,m.files[0],80.,{},"context-3",3)
    save = Candidate(5,20,13,.1,1,category="catch_or_control",action_start=12,action_end=13,candidate_id="save")
    # Padding overlaps, observed actions do not.
    unrelated = Candidate(16,30,24,.1,1,category="distribution",action_start=23,action_end=25,candidate_id="pass")
    other_source = Candidate(40,46,41,.1,1,action_start=40,action_end=42,candidate_id="other")
    candidates = [save,unrelated,other_source]
    gc.merge_game_context(candidates,[first,duplicate,second],m,80.,{})
    assert sum(c.accepted for c in candidates) == 3
    assert first.accepted and first.category == "goal_conceded" and first.action_start == 10 and first.action_end == 16
    assert first.start == 2 and first.end == 22
    assert {e["category"] for e in first.score_breakdown["game_context_events"]} == {"corner_kick","goal_conceded"}
    assert save.continuation_absorbed and duplicate.continuation_absorbed
    assert unrelated.accepted and other_source.accepted


def test_distinct_goals_not_merged_just_for_context_overlap():
    m = manifest(40)
    event = {"category":"goal_conceded","start":10.,"trigger":11.,"end":12.,"confidence":.9,"description":"Goal"}
    other = {**event,"start":15.,"trigger":16.,"end":17.}
    a = gc.make_candidate(event,event,m.files[0],40.,{},"a",1)
    b = gc.make_candidate(other,other,m.files[0],40.,{},"b",2)
    candidates = []
    gc.merge_game_context(candidates,[a,b],m,40.,{})
    assert all(c.accepted for c in candidates)


def test_native_sample_full_frame_unique_source_indices(tmp_path):
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10., (160,90))
    if not writer.isOpened():
        pytest.skip("MJPG fixture encoder unavailable")
    for i in range(50):
        writer.write(np.full((90,160,3), i*3, np.uint8))
    writer.release()
    src = SourceItem(path.name,str(path),5.,20.,25.)
    images, info = gc.sample_window(src,20.,25.,16,lambda t: (10,10,30,40))
    assert len(images) == 16 and all(im.width == 160 and im.height > 90 for im in images)
    indices = [r["source_frame"] for r in info["rows"]]
    assert len(set(indices)) == len(indices)
    assert all(20 <= r["timestamp"] < 25 for r in info["rows"])


def test_discovery_runs_without_ball_tracks_or_candidates(monkeypatch, tmp_path):
    model = manifest(8,8)
    calls = []
    class FakeBackend:
        def __init__(self, profile):
            self.load_metadata = {"precision":profile.precision}
        def close(self):
            calls.append("closed")
    monkeypatch.setattr(gc,"TransformersBackend",FakeBackend)
    def review(backend, source, start, end, count, keeper_lookup, categories, mode, confidence):
        calls.append((source.name,mode))
        offset = source.global_start_seconds
        # The second source has no relevant event, while the first has a goal
        # with no input candidate and no detector ball observation.
        stamps = [offset+1,offset+2,offset+3] if mode=="frames" else [offset+.5,offset+1.5,offset+2,offset+3.5]
        seq = sequence(stamps)
        raw = (raw_event("goal_conceded") if mode=="frames" else raw_event("goal_conceded",2,3,4)) if offset==0 else '{"status":"none","events":[]}'
        return {"sequence":seq,"mode":mode,"raw":raw,"generation":{},"decision":gc.decode_context(raw,seq,categories,{},confidence)}
    monkeypatch.setattr(gc,"_review",review)
    path = tmp_path/"game_context.json"
    found,stats = gc.discover_game_context(model,16.,load_config(None)["qwen"]["game_context"],None,path)
    assert len(found)==1 and found[0].category=="goal_conceded" and found[0].contact_frames==0
    assert calls==[("source0.mp4","frames"),("source0.mp4","video"),("source1.mp4","frames"),"closed"]
    assert stats["game_context_status"]=="completed"
    assert json.loads(path.read_text())["windows"][1]["status"]=="none"


def test_uncorroborated_proposal_does_not_export(monkeypatch,tmp_path):
    monkeypatch.setattr(gc,"TransformersBackend",lambda profile: SimpleNamespace(load_metadata={},close=lambda:None))
    def review(backend,source,start,end,count,keeper_lookup,categories,mode,confidence):
        seq=sequence([1.,2.,3.] if mode=="frames" else [.5,1.5,2.5])
        raw=raw_event("corner_kick") if mode=="frames" else '{"status":"none","events":[]}'
        return {"sequence":seq,"mode":mode,"raw":raw,"generation":{},"decision":gc.decode_context(raw,seq,categories,{},confidence)}
    monkeypatch.setattr(gc,"_review",review)
    found,stats=gc.discover_game_context(manifest(8),8,load_config(None)["qwen"]["game_context"],None,tmp_path/"report.json")
    assert found==[] and stats["game_context_status"]=="partial"

@pytest.mark.parametrize("second_status,expected", [("none",False),("unknown",True)])
def test_negative_requires_independent_normal_play_and_contact_review(monkeypatch,tmp_path,second_status,expected):
    monkeypatch.setattr(gc,"TransformersBackend",lambda profile: SimpleNamespace(load_metadata={},close=lambda:None))
    def review(backend,source,start,end,count,keeper_lookup,categories,mode,confidence):
        seq=sequence([.5,2.,4.,6.,7.] if mode=="frames" else [.3,1.,3.,5.,7.3])
        raw=json.dumps({"status":"none" if mode=="frames" else second_status,"events":[]})
        return {"sequence":seq,"mode":mode,"raw":raw,"generation":{},"decision":gc.decode_context(raw,seq,categories,{},confidence)}
    monkeypatch.setattr(gc,"_review",review)
    c=Candidate(0,8,4,.1,1,action_start=2,action_end=6,candidate_id="contact",
        score_breakdown={"visual_selected_evidence":{"evidence":"visible_no_contact",
            "confidence":.9,"evidence_frames":[1,2],"validation_errors":[]}})
    innocent=Candidate(0,8,4,.1,1,action_start=2,action_end=6,candidate_id="positive",
        score_breakdown={"visual_selected_evidence":{"evidence":"visible_contact",
            "confidence":.9,"evidence_frames":[1,2],"validation_errors":[]}})
    found,stats=gc.discover_game_context(manifest(8),8,load_config(None)["qwen"]["game_context"],None,
        tmp_path/"report.json",contact_candidates=[c,innocent])
    assert found==[] and c.accepted is expected and innocent.accepted
    if not expected:
        assert c.rejection_reason=="visual_no_contact_and_no_relevant_play"
        assert stats["game_context_irrelevant_candidates_rejected"]==["contact"]


def test_context_report_fails_explicitly_if_model_load_fails(monkeypatch,tmp_path):
    def fail(profile):
        raise RuntimeError("model not available")
    monkeypatch.setattr(gc,"TransformersBackend",fail)
    report=tmp_path/"report.json"
    with pytest.raises(RuntimeError,match="Game-context analysis failed"):
        gc.discover_game_context(manifest(8),8,load_config(None)["qwen"]["game_context"],None,report)
    assert json.loads(report.read_text())["status"]=="failed"


def test_reclassify_pipeline_exports_context_with_empty_contact_snapshot(monkeypatch,tmp_path):
    from goalkeeper_highlights import pipeline
    from goalkeeper_highlights.store import AnalysisStore
    output=tmp_path/"out"
    output.mkdir()
    m=manifest(8,8)
    (output/"source_manifest.json").write_text(json.dumps(m.as_dict()))
    store=AnalysisStore(output/"analysis.sqlite3")
    store.set_state("detection_complete",True)
    store.set_state("preclassification_candidates",[])
    store.close()
    cfg=load_config(None)
    cfg["runtime"]["reclassify_only"]=True
    cfg["qwen"]["enabled"]=True
    cfg["profiling"]["enabled"]=False
    cfg["diagnostics"]["enabled"]=False
    monkeypatch.setattr(pipeline,"require_tool",lambda *a:None)
    monkeypatch.setattr(pipeline,"prepare_source_timeline",lambda *a:m)
    monkeypatch.setattr(pipeline,"classify",lambda video,candidates,*a,**kw:{"qwen_status":"not_needed"})
    monkeypatch.setattr(pipeline,"detect",lambda *a,**kw:pytest.fail("Unexpected retracking"))
    event={"category":"goal_conceded","start":9.,"trigger":10.,"end":11.,"confidence":.9,"description":"Goal"}
    def discover(video,duration,cfg,keeper_lookup,path,**kwargs):
        assert len(video.files)==2 and duration==16 and kwargs["contact_candidates"]==[]
        return [gc.make_candidate(event,event,video.files[1],duration,cfg,"context-1",1)], {"game_context_status":"completed"}
    monkeypatch.setattr(pipeline,"discover_game_context",discover)
    monkeypatch.setattr(pipeline,"resolve_encoder",lambda *a:"test")
    exported=[]
    monkeypatch.setattr(pipeline,"cut_virtual_clip",lambda ffmpeg,manifest,clip,start,end,*a:exported.append((start,end)))
    monkeypatch.setattr(pipeline,"concatenate_highlights",lambda *a:None)
    result=pipeline.run(tmp_path,output,cfg,overwrite=False)
    assert result["accepted"]==1 and result["game_context_highlights"]==1
    assert exported==[(8.,16.)]
    store=AnalysisStore(output/"analysis.sqlite3")
    try:
        assert store.get_state("preclassification_candidates")==[]
        assert store.load_candidates()[0].category=="goal_conceded"
    finally:
        store.close()
