import json
import pytest
from PIL import Image

from goalkeeper_highlights.vlm_quality import decode_comparison, decode_stage, corroborate_stages
from goalkeeper_highlights.vlm_compare import uniform_schedule
from goalkeeper_highlights.vlm_ball_search import tile_bounds, merge_observations
from goalkeeper_highlights.qwen_ball_evidence import BallObservation
from goalkeeper_highlights.vlm_backend import internvl_video_frames, gated_access_hint, PROFILES, GatedModelAccessError


def action():
    return dict(action="catch", evidence_frames=[1,2,3], confidence=.9, quality_score=.9,
                description="Visible ball approaches and is caught. "*10,
                contact_frames=[2],body_part="hands",ball_before="approaching",ball_after="held")


def test_format_repair_keeps_semantic_information_and_original_description():
    data=action()
    result,changes=decode_comparison(json.dumps(data),4,{})
    assert result["category"]=="catch" and not result["validation_errors"]
    assert result["body_part"]=="hand" and result["ball_before"]=="approach"
    assert result["ball_after"]=="controlled" and result["full_description"]==data["description"]
    assert {c["field"] for c in changes}=={"body_part","ball_before","ball_after","description"}


@pytest.mark.parametrize("field,value",[("ball_after","at feet"),("contact_frames",[4]),("body_part","nose"),("confidence",2)])
def test_no_semantic_repair(field,value):
    data=action();data[field]=value
    result,_=decode_comparison(json.dumps(data),4,{})
    assert result["evidence"]=="unknown"


def test_dense_schedules_keep_real_source_indices():
    for rate in (12.5,25):
        stamps,fps=uniform_schedule(10.,20.,10.,25.,count=12,center=15.,target_fps=rate)
        assert fps==rate and len(stamps)==12
        assert all(abs((b-a)-1/rate)<1e-8 for a,b in zip(stamps,stamps[1:]))
        assert 10<=stamps[0]<stamps[-1]<20


def test_independent_stages_can_only_withhold_positive():
    proposed,_=decode_comparison(json.dumps(action()),4,{})
    gate={"evidence":"visible_contact","category":"catch","actor":"keeper","contact_frames":[2],"reasons":[]}
    loc,_=decode_stage('{"ball_frames":[1,2,3],"keeper_frames":[1,2,3]}',4,"localization")
    motion,_=decode_stage('{"actor":"keeper","contact_frames":[2],"body_part":"hands","ball_before":"approaching","ball_after":"held"}',4,"motion")
    assert corroborate_stages(gate,proposed,loc,motion)==gate
    assert corroborate_stages(gate,proposed,loc,{**motion,"contact_frames":[3]})["evidence"]=="unknown"
    assert corroborate_stages(gate,proposed,loc,None)["evidence"]=="unknown"
    unknown={"evidence":"unknown"}
    assert corroborate_stages(unknown,proposed,loc,motion)==unknown
    assert decode_stage('{"ball_frames":[0],"keeper_frames":[1]}',4,"localization")[0] is None


def test_overlapping_native_tiles_cover_edges_and_deduplicate():
    tiles=tile_bounds(1920,1080)
    assert (0,0,768,768) in tiles and (1152,312,1920,1080) in tiles
    for x in range(0,1920,100):
        for y in range(0,1080,100):
            assert any(a<=x<c and b<=y<d for a,b,c,d in tiles)
    observations=[BallObservation(1.0001,(10,10,20,20),.4,None),
                  BallObservation(1.001,(10,10,20,20),.8,None),
                  BallObservation(1.001,(80,80,90,90),.7,None)]
    merged=merge_observations(observations,0,25)
    assert len(merged)==2 and merged[0].timestamp==1 and merged[0].confidence==.8


def test_internvl_square_letterboxes_without_distortion():
    image=Image.new("RGB",(1920,1080),"white")
    square=internvl_video_frames([image],448)[0]
    assert square.size==(448,448) and square.getpixel((0,0))==(0,0,0)
    assert square.getpixel((224,224))==(255,255,255)
    with pytest.raises(ValueError):
        internvl_video_frames([image],450)


def test_gated_access_diagnostics_no_secret():
    hint=gated_access_hint(PROFILES["cosmos2-8b"],GatedModelAccessError("local login required"))
    assert hint["login_command"]=="hf auth login" and "Cosmos-Reason2-8B" in hint["model_page"]
    assert gated_access_hint(PROFILES["qwen3-8b"],RuntimeError("gated repo")) is None


def test_overlapping_rates_do_not_create_contradictory_actions():
    from goalkeeper_highlights.vlm_compare import aggregate_candidates
    sequences=[{"index":1,"id":"a","center":1.,"overview":False},
               {"index":1,"id":"b","center":1.,"overview":False}]
    trials={key:{"video":{"gated":{"evidence":"visible_contact","actor":"keeper","category":action,
                                   "contact_times":[1.]}}}
            for key,action in (("a","catch"),("b","pass"))}
    decision=aggregate_candidates(sequences,trials,"video",{})[0]["episode_decision"]
    assert decision["evidence"]=="unknown" and decision["conflicting_phase_count"]==2


def test_native_scan_is_source_local_and_reuses_decoded_frames(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from goalkeeper_highlights import vlm_ball_search as search
    item=SimpleNamespace(path="source.mp4",global_start_seconds=10.,global_end_seconds=12.)
    manifest=SimpleNamespace(locate=lambda t:(item,t-10.))
    class Capture:
        def __init__(self,*args): self.pos=0
        def set(self,key,value): self.pos=value
        def read(self): return True,np.zeros((100,200,3),dtype=np.uint8)
        def get(self,key):
            if key==search.cv2.CAP_PROP_POS_MSEC: return self.pos
            return round(self.pos/40)+1
        def release(self): pass
    monkeypatch.setattr(search.cv2,"VideoCapture",Capture)
    monkeypatch.setattr(search,"people_at",lambda s,t:((20,20,40,60),()))
    seen=set()
    calls=[]
    def detector(frame):
        calls.append(frame.shape)
        return [((10,10,20,20),.9)]
    candidate=SimpleNamespace(trigger_time=11.)
    found,diag=search.native_search(manifest,candidate,None,detector,[9.96,10.,10.04,12.],seen)
    assert len(found)==2 and len(calls)==2 and diag["decoded"]==2
    found,diag=search.native_search(manifest,candidate,None,detector,[10.,10.04,10.08],seen)
    assert len(found)==1 and len(calls)==3 and diag["decoded"]==1
