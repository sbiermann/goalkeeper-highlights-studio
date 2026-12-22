import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from goalkeeper_highlights import qwen_evidence_audit as audit
from goalkeeper_highlights import qwen_ball_redetection as redetection
from goalkeeper_highlights.qwen_review import process_budgeted_images
from goalkeeper_highlights.qwen_ball_evidence import (BallObservation, build_tracks, choose_contact,
    contact_coverage, trajectory_timestamps)
from goalkeeper_highlights.sources import SourceItem, SourceManifest


def test_real_qwen_processor_resolution_roundtrip():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    processor=Qwen2VLImageProcessor()
    class FullProcessor:
        image_processor=processor
        def __call__(self, *, images, images_kwargs, **kwargs):
            # Reproduce the reported regression: ignore the nested kwargs.
            return self.image_processor(images=images,return_tensors="pt")
    images=[Image.new("RGB",(310,370),"red"),Image.new("RGB",(820,210),"blue")]
    low,small=process_budgeted_images(FullProcessor(),"text",images,384)
    high,large=process_budgeted_images(FullProcessor(),"text",images,768)
    assert processor.do_resize is True
    assert [im.size for im in images]==[(310,370),(820,210)]
    for i,(l,h) in enumerate(zip(low["image_grid_thw"].tolist(),high["image_grid_thw"].tolist())):
        assert .8*384<=l[1]*l[2]/4<=384
        assert .8*768<=h[1]*h[2]/4<=768
        assert h[1]>=l[1] and h[2]>=l[2]
        assert small[i]==[l[2]*14,l[1]*14]
        assert large[i]==[h[2]*14,h[1]*14]


def test_full_qwen_processor_actual_image_tokens():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(
        {"[UNK]":0,"<|image_pad|>":1,"<|video_pad|>":2,"[PAD]":3},unk_token="[UNK]")),
        unk_token="[UNK]",pad_token="[PAD]",additional_special_tokens=["<|image_pad|>","<|video_pad|>"])
    processor=Qwen2VLProcessor(image_processor=Qwen2VLImageProcessor(),tokenizer=tokenizer,
                               video_processor=Qwen2VLVideoProcessor())
    image=Image.new("RGB",(310,370))
    low,_=process_budgeted_images(processor,"<|image_pad|>",[image],384)
    high,_=process_budgeted_images(processor,"<|image_pad|>",[image],768)
    l=int((low["input_ids"]==processor.image_token_id).sum())
    h=int((high["input_ids"]==processor.image_token_id).sum())
    assert .8*384<=l<=384<.8*768<=h<=768
    assert processor.image_processor.do_resize is True


def test_resize_failure_restores_defaults():
    class Broken:
        image_processor=SimpleNamespace(patch_size=14,merge_size=2,do_resize=True)
        def __call__(self,**kw):
            assert not self.image_processor.do_resize
            raise RuntimeError("processor failure")
    with pytest.raises(RuntimeError):
        process_budgeted_images(Broken(),"", [Image.new("RGB",(100,100))],384)
    assert Broken.image_processor.do_resize is True


def test_resolution_comparison_requires_real_size_and_hash_change():
    def trial(tokens,size,digest):
        return {"status":"reviewed","generation":{"frame_sha256":"same"},
                "projected_sizes":[{"frame":1,"visual_tokens":tokens,"processor_size":size,"pixel_values_sha256":digest}]}
    low=trial(360,[560,504],"low")
    high=trial(750,[840,700],"high")
    assert audit.compare_resolution(low,high)["comparable"]
    assert not audit.compare_resolution(low,trial(750,[560,504],"high"))["comparable"]
    assert not audit.compare_resolution(low,trial(750,[840,700],"low"))["comparable"]
    assert not audit.compare_resolution(low,trial(500,[840,700],"high"))["comparable"]
    high["generation"]["frame_sha256"]="different"
    assert not audit.compare_resolution(low,high)["comparable"]


def test_contact_anchor_prefers_closest_motion_and_samples_actual_trajectory():
    keeper=(100.,50.,140.,150.)
    # Fast approach, then contact, then withdrawal. Do not select early approach.
    xs=[35,55,75,82,92,102,110,117,127,140,151,165,180]
    observations=[BallObservation(10+i*.08,(x-3,97,x+3,103),.7,keeper) for i,x in enumerate(xs)]
    tracks=build_tracks(observations)
    center,reason=choose_contact(tracks,10.2,10.,11.1)
    assert 10.4<=center<=10.72 and reason=="supported_near_keeper_motion"
    assert contact_coverage(tracks,center)["adequate"]
    times=trajectory_timestamps(tracks,center,10.,11.1,8,[10.1,10.2,10.3,10.8])
    assert len(times)==8 and times==sorted(set(times))
    assert set(times)<={item.timestamp for item in observations}
    assert sum(t<center for t in times)>=2 and sum(t>center for t in times)>=2


def test_native_roi_retry_maps_boxes_and_keeps_source_boundaries(monkeypatch):
    manifest=SourceManifest("directory","match",20.,[
        SourceItem("one","one",10.,0.,10.),SourceItem("two","two",10.,10.,20.)])
    class Capture:
        def __init__(self,path):
            assert path=="two"
        def set(self,prop,value): self.pos=value
        def get(self,prop): return self.pos if prop==redetection.cv2.CAP_PROP_POS_MSEC else self.pos/40+1
        def read(self): return True,np.zeros((720,1280,3),dtype=np.uint8)
        def release(self): pass
    monkeypatch.setattr(redetection.cv2,"VideoCapture",Capture)
    store=SimpleNamespace(keeper_box_at=lambda t:(500.,300.,540.,400.))
    candidate=SimpleNamespace(review_start=10.,review_end=11.)
    def predict(crop):
        assert crop.shape==(400,340,3)
        return [((10.,20.,16.,26.),.1),((1.,1.,3.,3.),.02)]
    observations,report=redetection.retry_ball_observations(manifest,store,candidate,10.2,predict)
    assert observations and len(observations)<=25
    assert all(10<=obs.timestamp<=11 for obs in observations)
    assert all(obs.box==(360.,170.,366.,176.) for obs in observations)
    assert report["observations"]==report["attempted_frames"]


def test_verification_is_independent_and_requires_agreement():
    def trial(category="save",digest="hash"):
        return {"status":"reviewed","generation":{"frame_sha256":"native","processor_audit":{
            "frames":[{"grid_thw":[1,20,20],"pixel_values_sha256":digest}]}},
            "gated":{"evidence":"visible_contact","category":category,"supported_frames":[1,2]}}
    assert "Earlier description" not in audit.structured_prompt(8,verification=True)
    assert audit.verify_agreement(trial(),trial())["evidence"]=="visible_contact"
    assert audit.verify_agreement(trial(),trial("catch"))["evidence"]=="unknown"
    assert audit.verify_agreement(trial(),trial(digest="different"))["evidence"]=="unknown"
    other=trial()
    other["gated"]["supported_frames"]=[3,4]
    assert audit.verify_agreement(trial(),other)["evidence"]=="unknown"


def test_references_are_snapshot_bound_and_score_abstentions(tmp_path):
    snapshot=[{"candidate_id":"a"},{"candidate_id":"b"}]
    path=tmp_path/"reference.json"
    data={"snapshot_sha256":audit.snapshot_hash(snapshot),"labels":[
        {"index":1,"expected":"visible_contact","expected_category":"catch"},
        {"index":2,"expected":None,"expected_category":None}]}
    path.write_text(json.dumps(data))
    assert audit.reference_labels(path,snapshot)=={1:{"expected":"visible_contact","expected_category":"catch"}}
    with pytest.raises(ValueError,match="snapshot"):
        audit.reference_labels(path,list(reversed(snapshot)))
    data["labels"][1]={"index":1,"expected":None}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="duplicate"):
        audit.reference_labels(path,snapshot)
    def result(actual,category=None):
        return {"expected":"visible_contact","expected_category":"catch","trials":{"verified":{
            "gated":{"evidence":actual,"category":category}}}}
    stats=audit.label_metrics([result("unknown"),result("visible_contact","save"),result("visible_contact","catch"),
                               result("visible_no_contact","none")],"verified")
    assert stats=={"human_label_total":4,"human_label_matches":2,"human_label_abstained":1,"human_label_wrong":1,
                   "human_category_total":4,"human_category_matches":1,"human_category_wrong":2}
