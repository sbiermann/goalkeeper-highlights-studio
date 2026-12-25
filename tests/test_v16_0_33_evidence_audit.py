import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from goalkeeper_highlights import qwen_evidence_audit as audit
from goalkeeper_highlights import qwen_review
from goalkeeper_highlights.cli import parser
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.qwen_ball_evidence import (BallObservation, build_tracks, cached_observations,
    choose_contact, observation_at, supported, track_report)
from goalkeeper_highlights.qwen_processor_audit import export_processor_images
from goalkeeper_highlights.sources import SourceItem, SourceManifest
from goalkeeper_highlights.store import AnalysisStore

KEEPER=(100.,50.,140.,150.)


def obs(t,x,y=100.,confidence=.9,keeper=KEEPER):
    return BallObservation(t,(x-4,y-4,x+4,y+4),confidence,keeper)


def test_shoe_only_and_isolated_jump_are_withheld_but_real_trajectory_survives():
    fake=[obs(i*.04,117.,148.) for i in range(5)]
    jump=obs(.08,900.)
    actual=[obs(i*.04,x,100.,.55) for i,x in enumerate((55.,70.,85.,100.,118.,140.,160.))]
    tracks=build_tracks(fake+actual+[jump])
    assert not any(supported(item) for item in fake)
    assert not supported(jump) and "discontinuous_from_active_tracks" in jump.flags
    chosen,reason=observation_at(tracks,.16)
    assert chosen is actual[4] and reason=="supported_hypothesis"
    evidence=track_report(tracks)
    assert evidence["foot_ambiguous"]==5
    assert evidence["unlinked_jumps"]>=1
    center,reason=choose_contact(tracks,.8,0.,1.)
    assert .08<=center<=.24 and reason=="supported_near_keeper_motion"


def test_competing_tracks_and_trigger_fallback():
    candidates=[obs(i*.04,x+i*4.) for i in range(4) for x in (20.,250.)]
    tracks=build_tracks(candidates)
    assert observation_at(tracks,.08)==(None,"competing_hypotheses")
    assert choose_contact([],2.,1.,3.)==(2.,"heuristic_trigger_unverified")


def test_actual_foot_contact_not_rejected_if_off_foot_trajectory_supports_it():
    seq=[obs(i*.04,x,148.) for i,x in enumerate((70.,90.,110.,120.,145.,165.))]
    tracks=build_tracks(seq)
    assert len(tracks)==1
    assert all(supported(item) for item in tracks[0])
    assert observation_at(tracks,.12)[0] is seq[3]


def test_stable_union_contains_ball_and_keeper_and_fallback():
    rows=[{"keeper_box":KEEPER,"ball_box":(45.,100.,52.,110.)},
          {"keeper_box":(110.,50.,150.,150.),"ball_box":(175.,120.,185.,130.)}]
    x1,y1,x2,y2=audit.stable_crop(rows,320,240)
    assert x1<=45 and y1<=50 and x2>=185 and y2>=150
    assert audit.stable_crop([{"ball_box":(1.,2.,3.,4.)}],320,240)==(0,0,320,240)


def test_strict_single_action_schema_and_gate():
    raw=json.dumps({"action":"save","evidence_frames":[2,3],"confidence":.8,"quality_score":.9,"description":"Ball at keeper."})
    assert "evidence" not in audit.action_schema(3)["properties"]
    verdict=audit.decode_action(raw,3,{})
    assert verdict["evidence"]=="visible_contact" and verdict["category"]=="save"
    rows=[{"frame":i,"decoder_aligned":True,"ball_track":1,"ball_timestamp":i*.12,
           "decoder_frame_index":i,"normalized_gap":gap} for i,gap in [(1,.8),(2,.1),(3,.4)]]
    assert audit.plausibility_gate(verdict,rows)["evidence"]=="visible_contact"
    rows[2]["ball_track"]=2
    assert audit.plausibility_gate(verdict,rows)["evidence"]=="unknown"
    rows[2]["ball_track"]=1;rows[2]["ball_timestamp"]=rows[1]["ball_timestamp"]
    assert audit.plausibility_gate(verdict,rows)["evidence"]=="unknown"
    assert audit.decode_action(raw.replace('"save"','"invented"'),3,{})["validation_errors"]
    assert audit.plausibility_gate({"evidence":"unknown"},rows)["evidence"]=="unknown"
    assert audit.plausibility_gate(audit.decode_action(raw.replace('"save"','"no_contact"'),3,{}),rows)["evidence"]=="unknown"


def test_actual_processor_resolution_and_dedup(tmp_path):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    processor=Qwen2VLImageProcessor()
    image=Image.fromarray(np.random.default_rng(42).integers(0,256,(370,310,3),dtype=np.uint8))
    def process(budget):
        return processor(images=[image],size={"shortest_edge":max(256,budget*2//3)*784,"longest_edge":budget*784},return_tensors="pt")
    low=export_processor_images(processor,process(384),tmp_path,deduplicate=True)
    high=export_processor_images(processor,process(768),tmp_path,deduplicate=True)
    assert low["status"]==high["status"]=="ok"
    a,b=low["frames"][0],high["frames"][0]
    assert 0<a["visual_tokens"]<=384<b["visual_tokens"]<=768
    assert a["previews"][0]==a["previews"][1]
    assert len(list(tmp_path.glob("*.png")))==2
    export_processor_images(processor,process(768),tmp_path,deduplicate=True)
    assert len(list(tmp_path.glob("*.png")))==2


def test_generator_passes_size_and_action_schema(monkeypatch):
    sizes=[];schema_seen=[]
    monkeypatch.setattr(qwen_review,"build_schema_tokenizer_data",lambda tokenizer:object())
    monkeypatch.setattr(qwen_review,"schema_prefix",lambda data,count,schema: schema_seen.append(schema) or (lambda *a:[1]))
    class Processor:
        tokenizer=SimpleNamespace(decode=lambda *a,**kw:"answer")
        image_processor=SimpleNamespace(patch_size=14,merge_size=2)
        def apply_chat_template(self,*a,**kw): return "text"
        def __call__(self,**kw):
            assert kw["images_kwargs"]=={"do_resize":False}
            assert self.image_processor.do_resize is False
            sizes.append(kw["images"][0].size)
            # Simulate the real grid, then an ignored resize on the next call.
            w,h=kw["images"][0].size
            grid=[[1,h//14,w//14]] if len(sizes)==1 else [[1,40,40]]
            return {"input_ids":torch.tensor([[1,2]]),"image_grid_thw":torch.tensor(grid)}
        def batch_decode(self,*a,**kw): return ["answer"]
    class Model:
        def generate(self,**kw): return torch.tensor([[1,2,4]])
    generator=qwen_review.ReviewGenerator(Processor(),Model(),"cpu",{})
    _,meta=generator.generate([Image.new("RGB",(4,4))],prompt="test",schema=audit.action_schema(1),image_token_budget=768)
    assert sizes==[tuple(meta["prepared_image_sizes"][0])]
    assert schema_seen[0]["properties"]["action"]["enum"]==list(audit.ACTIONS)
    assert meta["requested_image_tokens"]==768
    with pytest.raises(ValueError,match="ignored"):
        generator.generate([Image.new("RGB",(4,4))],image_token_budget=384)


def test_archive_splitting_and_manifest_paths(tmp_path):
    root=tmp_path/"run";root.mkdir();(root/"previews").mkdir()
    (root/"report.json").write_text("{}")
    for i in range(3):
        (root/"previews"/f"{i}.png").write_bytes(b"x"*4000)
    archives=audit.compact_archives(root,limit=8000)
    assert len(archives)==3 and all(p.stat().st_size<=8000 for p in archives)
    names=[]
    for archive in archives:
        with ZipFile(archive) as z:
            assert "report.json" in z.namelist()
            names.extend(p for p in z.namelist() if p.endswith(".png"))
    assert sorted(names)==[f"previews/{i}.png" for i in range(3)]


def test_complete_read_only_audit_with_two_sources(tmp_path,monkeypatch):
    cfg=load_config(None)
    output=tmp_path/"existing";output.mkdir();source=tmp_path/"match"
    manifest=SourceManifest("directory",str(source),20.,[
        SourceItem("one.mp4",str(source/"one.mp4"),10.,0.,10.),
        SourceItem("two.mp4",str(source/"two.mp4"),10.,10.,20.)])
    (output/"source_manifest.json").write_text(json.dumps(manifest.as_dict()))
    database=output/"analysis.sqlite3"
    candidate=Candidate(11.,16.,14.,.1,1,action_start=12.,action_end=15.,candidate_id="test")
    store=AnalysisStore(database)
    store.set_state("detection_complete",True);store.set_state("preclassification_candidates",[candidate.as_dict()])
    store.replace_candidates([candidate])
    frames=[];detections=[]
    for i in range(30):
        t=12.4+i*.04;x=55+i*5 if i<15 else 130+(i-15)*4
        frames.append((i,t,2,1,1,1))
        detections.extend([(i,t,1,0,.9,*KEEPER),(i,t,None,32,.8,x-4,96,x+4,104)])
    store.append_frames(frames);store.append_detections(detections)
    store.close()
    original=database.read_bytes()
    (output/"goalkeeper_highlights.mp4").write_bytes(b"untouched")

    class Capture:
        def __init__(self,path):
            assert path.endswith("two.mp4")
            self.pos=0.
        def set(self,code,value): self.pos=value
        def get(self,code):
            return self.pos if code==audit.cv2.CAP_PROP_POS_MSEC else round(self.pos/40)+1
        def read(self):
            return True,np.full((240,320,3),int(self.pos)%225,dtype=np.uint8)
        def release(self): pass

    monkeypatch.setattr(audit.cv2,"VideoCapture",Capture)
    monkeypatch.setattr(audit,"prepare_source_timeline",lambda *a:manifest)
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    processor=Qwen2VLImageProcessor()
    loads=[];calls=[]
    def load(cfg):
        loads.append(cfg["precision"])
        return SimpleNamespace(image_processor=processor),None,"cpu",{"effective_mode":"mock"}
    monkeypatch.setattr(audit,"load_qwen",load)
    class Generator:
        device="cpu"
        def __init__(self,*args): pass
        def generate(self,images,*,prompt,constrain,image_token_budget,schema,input_audit):
            if image_token_budget:
                prepared=qwen_review.budgeted_images(images,image_token_budget,14,2)
                inputs=processor(images=prepared,return_tensors="pt",do_resize=False)
            else:
                inputs=processor(images=images,return_tensors="pt",size={"shortest_edge":256*784,"longest_edge":384*784})
            digest=hashlib.sha256(b"".join(im.tobytes() for im in images)).hexdigest()
            calls.append((image_token_budget,constrain,schema))
            data={"evidence_frames":[2,3],"confidence":.9,"quality_score":.8,"description":"Ball near keeper"}
            data.update(action="save") if schema else data.update(evidence="visible_contact",category="save")
            if schema and "contact_frames" in schema["properties"]:
                data.update(contact_frames=[3],body_part="hand",ball_before="approach",ball_after="deflected")
            return (json.dumps(data) if constrain else "Frame 2: ball near goalkeeper."),{
                "frame_sha256":digest,"processor_audit":input_audit(inputs),
                "structured_output":"json_schema" if constrain else "disabled",
                "loop_stopped":False,"token_limit_reached":False}
    monkeypatch.setattr(audit,"ReviewGenerator",Generator)
    monkeypatch.setattr(audit.ContactPose,"annotate",lambda self,image,row: None)
    result=audit.audit_evidence(source,output,cfg,indices=[1])
    assert result["status"]=="completed",result
    entry=result["results"][0]
    assert loads==["bf16"] and len(calls)>=6
    assert entry["episodes"][0]["context_review"]["new_decoded_frames"]>0
    assert entry["contact_anchor"]["reason"]=="supported_near_keeper_motion"
    assert entry["contact_anchor"]["timestamp"]!=candidate.trigger_time
    assert entry["resolution_comparison"]["comparable"]
    assert entry["verification_same_processor_pixels"]
    assert all(r["source"].endswith("two.mp4") for r in entry["focused_frames"])
    assert len({tuple(r["crop_bounds"]) for r in entry["focused_frames"] if not r.get("read_failed")})==1
    assert database.read_bytes()==original
    assert (output/"goalkeeper_highlights.mp4").read_bytes()==b"untouched"
    names=[]
    for file in result["archives"]:
        with ZipFile(file) as z:
            names.extend(n for n in z.namelist() if n not in ("report.json","reference_labels.json"))
    assert len(names)==len(set(names))
    assert all(p.startswith("previews/") and p.endswith(".png") for p in names)
    label_path=Path(result["report"]).parent/"reference_labels.json"
    reference=json.loads(label_path.read_text())
    reference["labels"][0].update(expected="visible_contact",expected_category="catch")
    label_path.write_text(json.dumps(reference))
    labeled=audit.audit_evidence(source,output,cfg,references=label_path)
    assert labeled["results"][0]["contact_anchor"]==entry["contact_anchor"]
    assert labeled["results"][0]["expected_category"]=="catch"
    assert labeled["summary"]["verified"]["human_label_total"]==1
    assert database.read_bytes()==original
    assert parser().parse_args(["analyze","video","--qwen-evidence-audit"]).qwen_evidence_audit
