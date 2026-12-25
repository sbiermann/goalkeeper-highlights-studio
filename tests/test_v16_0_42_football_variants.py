import json
from types import SimpleNamespace

import pytest
from PIL import Image

from goalkeeper_highlights import football_review as review
from goalkeeper_highlights.cli import parser
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.sources import SourceItem, SourceManifest
from goalkeeper_highlights.store import AnalysisStore
from goalkeeper_highlights.vlm_backend import input_digest


def test_variant_controls():
    assert [v.name for v in review.select_variants(None)] == ["baseline"]
    variants = review.select_variants(["all"])
    assert len(variants) == 9
    assert variants[-1].precision == "bf16"
    base, video = review.VARIANTS["baseline"], review.VARIANTS["video"]
    assert video.mode == "video" and base.mode == "frames"
    assert base.window_seconds == video.window_seconds
    assert base.image_token_budget == video.image_token_budget
    assert review.VARIANTS["highres"].image_token_budget > video.image_token_budget
    assert review.VARIANTS["detail"].image_token_budget == review.VARIANTS["highres"].image_token_budget
    assert parser().parse_args(["analyze", "video", "--football-review", "--football-variants",
                                "baseline", "bf16"]).football_variants == ["baseline","bf16"]
    with pytest.raises(ValueError):
        review.select_variants(["all", "video"])
    with pytest.raises(ValueError):
        review.select_variants(["video", "video"])


@pytest.mark.parametrize("name", ["dense-6", "dense-12", "combined"])
def test_dense_window_coverage_and_source_boundaries(name):
    v = review.VARIANTS[name]
    manifest = SimpleNamespace(total_duration_seconds=15., files=[
        SimpleNamespace(global_start_seconds=0., global_end_seconds=7.),
        SimpleNamespace(global_start_seconds=7., global_end_seconds=15.)])
    windows = list(review.review_windows(manifest, .5, 14.5, v.window_seconds, v.stride_seconds))
    assert windows[0][1] == .5 and windows[-1][2] == 14.5
    assert all(src.global_start_seconds <= a < b <= src.global_end_seconds for src,a,b in windows)
    assert all(nxt[1] <= previous[2] for previous,nxt in zip(windows, windows[1:]))
    assert all(b-a <= v.window_seconds for _,a,b in windows)


def test_native_detail_keeps_whole_field_and_marks_missing_box():
    images = [Image.new("RGB",(200,152), (10,20,30)) for _ in range(2)]
    sequence = {"rows":[{"frame":1,"keeper_box":[0,0,10,20]},
                        {"frame":2,"keeper_box":None}]}
    composite, metadata = review.detail_views(images,sequence)
    assert all(im.size == (300,152) for im in composite)
    assert all(result.crop((0,0,200,152)).tobytes() == source.tobytes()
               for source,result in zip(images,composite))
    assert metadata[0]["crop_bounds"] == [0,0,44,60]
    assert metadata[1]["crop_bounds"] is None


def test_evidence_prompt_and_single_frame_claim():
    raw = json.dumps({"status":"highlight","events":[{"category":"A","first_frame":1,
                      "last_frame":1,"description":"Claim"}]})
    rows = [{"timestamp":1.},{"timestamp":2.}]
    assert review.decode_football(raw,rows,{})["status"] == "highlight"
    assert review.decode_football(raw,rows,{},evidence=True)["status"] == "unknown"
    prompt = review.football_prompt(24,evidence=True,detail=True)
    assert "defender's clearance" in prompt
    assert "goal ONLY" in prompt and "without keeper contact" in prompt
    assert "same instant" in prompt


def setup_analysis(tmp_path, monkeypatch):
    cfg = load_config(None)
    output=tmp_path/"existing"; output.mkdir()
    source=tmp_path/"match"
    manifest=SourceManifest("directory",str(source),20.,[
        SourceItem("one.mp4",str(source/"one.mp4"),10.,0.,10.),
        SourceItem("two.mp4",str(source/"two.mp4"),10.,10.,20.)])
    (output/"source_manifest.json").write_text(json.dumps(manifest.as_dict()))
    database=output/"analysis.sqlite3"
    candidate=Candidate(11.,16.,14.,.1,1,action_start=12.,action_end=15.,candidate_id="test")
    store=AnalysisStore(database)
    store.set_state("detection_complete",True)
    store.set_state("preclassification_candidates",[candidate.as_dict()])
    store.replace_candidates([candidate])
    store.close()
    original=database.read_bytes()
    (output/"goalkeeper_highlights.mp4").write_bytes(b"untouched")
    monkeypatch.setattr(review,"prepare_source_timeline",lambda *a:manifest)
    images=[Image.new("RGB",(200,152),(i*20,0,0)) for i in range(4)]
    def sample(item,a,b,count,lookup):
        fps=4/(b-a)
        rows=[{"frame":i+1, "source_frame":int((a-item.global_start_seconds)*100)+i,
               "timestamp":a+i/fps,"keeper_box":[10,20,20,40]} for i in range(4)]
        return images,{"fps":fps,"input_sha256":input_digest(images),"rows":rows}
    monkeypatch.setattr(review,"sample_window",sample)
    return cfg,source,output,original


def test_read_only_variant_matrix_and_explicit_bf16_failure(tmp_path,monkeypatch):
    cfg,source,output,original = setup_analysis(tmp_path,monkeypatch)
    calls=[]
    class Backend:
        def __init__(self,profile):
            calls.append(("load",profile.precision))
            if profile.precision == "bf16":
                raise RuntimeError("simulated VRAM limit")
            self.load_metadata={"precision":profile.precision,"loaded_4bit":True}
        def generate(self,images,fps,mode,prompt,*,image_token_budget):
            calls.append(("review",mode,image_token_budget,input_digest(images)))
            return '{"status":"none","events":[]}', {"processor":{
                "temporal_frame_count_verified":mode=="video",
                "prepared_sha256":input_digest(images)+str(image_token_budget),
                "prepared_sizes":[list(images[0].size)]*len(images)}}
        def close(self):
            calls.append(("close",))
    monkeypatch.setattr(review,"TransformersBackend",Backend)
    report=review.football_review(source,output,cfg,ranges=[(11., 16.)],variants=["all"])
    assert report["status"] == "completed_with_errors"
    assert report["variants"]["bf16"]["status"] == "load_failed"
    assert report["variants"]["combined"]["status"] == "completed"
    assert report["loads"]["bf16"]["error"].endswith("simulated VRAM limit")
    assert [c for c in calls if c[0]=="load"] == [("load","4bit"),("load","bf16")]
    assert calls.index(("close",)) < calls.index(("load","bf16"))
    entries={e["variant"]:e for e in report["windows"]}
    assert entries["video"]["reference_input"]["same_prepared_pixels"]
    assert entries["evidence"]["reference_input"]["same_prepared_pixels"]
    assert entries["highres"]["reference_input"]["same_full_field_pixels"]
    assert not entries["highres"]["reference_input"]["same_prepared_pixels"]
    assert not entries["detail"]["reference_input"]["same_prepared_pixels"]
    assert (output/"analysis.sqlite3").read_bytes() == original
    assert (output/"goalkeeper_highlights.mp4").read_bytes() == b"untouched"
    assert json.loads(open(report["report"],encoding="utf-8").read())["status"] == report["status"]


def test_failed_native_video_is_not_negative(tmp_path,monkeypatch):
    cfg,source,output,_ = setup_analysis(tmp_path,monkeypatch)
    class Backend:
        def __init__(self,profile):
            self.load_metadata={}
        def generate(self,*a,**kw):
            return '{"status":"none","events":[]}', {"processor":{}}
        def close(self):
            pass
    monkeypatch.setattr(review,"TransformersBackend",Backend)
    result=review.football_review(source,output,cfg,ranges=[(11.,16.)],variants=["video"])
    assert result["status"] == "failed"
    assert result["windows"][0]["decision"]["status"] == "unknown"
    assert "not verified" in result["windows"][0]["error"]


@pytest.mark.parametrize("name, expected_fps", [("dense-6",6.25),("dense-12",12.5)])
def test_dense_sample_uses_uniform_native_indices(monkeypatch,name,expected_fps):
    import numpy as np
    from goalkeeper_highlights import game_context
    class Capture:
        pos=0
        def get(self,prop):
            return 25. if prop == game_context.cv2.CAP_PROP_FPS else self.pos
        def set(self,prop,index):
            self.pos=index
            return True
        def read(self):
            self.pos += 1
            return True,np.zeros((100,200,3),dtype=np.uint8)
        def release(self):
            pass
    monkeypatch.setattr(game_context.cv2,"VideoCapture",lambda path:Capture())
    v=review.VARIANTS[name]
    source=SimpleNamespace(path="test.mp4",global_start_seconds=10.)
    images,seq=game_context.sample_window(source,11.,11.+v.window_seconds,24,None)
    assert len(images)==24
    assert seq["fps"]==expected_fps
    stamps=[r["timestamp"] for r in seq["rows"]]
    assert 11.<=stamps[0]<stamps[-1]<11.+v.window_seconds
    assert all(abs(b-a-1/expected_fps)<1e-8 for a,b in zip(stamps,stamps[1:]))
