import json
from types import SimpleNamespace
import pytest
from PIL import Image

from goalkeeper_highlights import vlm_compare as compare
from goalkeeper_highlights.vlm_backend import TransformersBackend, PROFILES, input_digest
from goalkeeper_highlights.qwen_action_episodes import Episode
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.sources import SourceManifest, SourceItem
from goalkeeper_highlights.store import AnalysisStore
from goalkeeper_highlights.config import load_config
from goalkeeper_highlights.cli import parser


def test_uniform_schedule_source_safe_and_constant_stride():
    times,fps=compare.uniform_schedule(10.03,20.0,10.,25.,center=10.05)
    assert len(times)==12 and times[0]>=10.03 and times[-1]<20.
    assert all(abs(b-a-1/fps)<1e-8 for a,b in zip(times,times[1:]))
    times,fps=compare.uniform_schedule(10.,20.,10.,25.)
    assert times[-1]<20. and times[-1]>19.
    with pytest.raises(ValueError):
        compare.uniform_schedule(10.,10.05,10.,25.)


def test_native_qwen3_processor_consumes_same_frames_without_resampling():
    from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor, Qwen2VLImageProcessor, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    vocab={'[UNK]':0,'<|image_pad|>':1,'<|video_pad|>':2,'<|vision_start|>':3,'<|vision_end|>':4}
    tokenizer=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));tokenizer.pre_tokenizer=Whitespace()
    fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',extra_special_tokens=list(vocab)[1:])
    template=("{% for message in messages %}{% for item in message.content %}"
        "{% if item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
        "{% elif item.type == 'video' %}<|video_pad|>{% else %}{{item.text}}{% endif %}"
        "{% endfor %}{% endfor %}")
    processor=Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(patch_size=16,merge_size=2),
        tokenizer=fast,video_processor=Qwen3VLVideoProcessor(),chat_template=template)
    backend=object.__new__(TransformersBackend)
    backend.profile=PROFILES["qwen3-4b"];backend.processor=processor
    images=[Image.new("RGB",(100,140),(i*20,0,0)) for i in range(4)]
    _,frames=backend.prepare(images,6.25,"frames","Test")
    _,video=backend.prepare(images,6.25,"video","Test")
    assert video["represented_frames"]==4 and video["temporal_frame_count_verified"]
    assert frames["prepared_sha256"]==video["prepared_sha256"]
    assert frames["image_grid_thw"][0][1:]==video["video_grid_thw"][0][1:]
    assert frames["pixel_values"]["sha256"]!=video["pixel_values_videos"]["sha256"]
    _,high=backend.prepare(images,6.25,"video","Test",image_token_budget=1536)
    assert high["represented_frames"]==video["represented_frames"]
    assert high["visual_tokens"]>video["visual_tokens"]
    assert high["prepared_sha256"]!=video["prepared_sha256"]
    assert high["requested_image_token_budget"]==1536


def test_comparison_read_only_and_load_failure_isolated(tmp_path,monkeypatch):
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
    store.replace_candidates([candidate]);store.close()
    original=database.read_bytes()
    (output/"goalkeeper_highlights.mp4").write_bytes(b"untouched")
    monkeypatch.setattr(compare,"prepare_source_timeline",lambda *a:manifest)
    monkeypatch.setattr(compare,"prepare_ball_evidence",lambda *a:([],[Episode(14.,"test",None,"unknown",0.)],{"status":"completed"}))
    images=[Image.new("RGB",(80,100),(i*20,0,0)) for i in range(4)]
    rows=[{"frame":i,"decoder_aligned":True,"decoder_frame_index":i,"ball_track":1,
           "ball_timestamp":13+i*.1,"normalized_gap":1.,"actor":"away"} for i in range(1,5)]
    def make(*args):
        return images,{"fps":6.25,"input_sha256":input_digest(images),"rows":rows}
    monkeypatch.setattr(compare,"make_sequence",make)
    events=[]
    class Backend:
        def __init__(self,profile):
            self.name=profile.name
            events.append(("load",self.name))
            if self.name=="qwen3-8b":
                raise RuntimeError("simulated VRAM limit")
            self.load_metadata={"precision":profile.precision}
        def generate(self,images,fps,mode,prompt):
            events.append(("review",self.name,mode,input_digest(images)))
            if prompt.startswith("Locate"):
                return json.dumps({"ball_frames":[1,2,3],"keeper_frames":[1,2,3]}),{"input_sha256":input_digest(images)}
            if prompt.startswith("Inspect") and "Do not name an action" in prompt:
                return json.dumps({"actor":"none","contact_frames":[],"body_part":"none","ball_before":"elsewhere","ball_after":"elsewhere"}),{"input_sha256":input_digest(images)}
            return json.dumps({"action":"no_contact","evidence_frames":[1,2,3],"confidence":.9,
                "quality_score":.9,"description":"Ball away.","contact_frames":[],"body_part":"none",
                "ball_before":"elsewhere","ball_after":"elsewhere"}),{"input_sha256":input_digest(images)}
        def close(self):
            events.append(("close",self.name))
    monkeypatch.setattr(compare,"TransformersBackend",Backend)
    result=compare.compare_models(source,output,cfg,models=["qwen25-3b","qwen3-8b","qwen3-4b"],indices=[1])
    assert result["status"]=="completed_with_errors"
    assert result["models"]["qwen3-8b"]["status"]=="load_failed"
    assert result["models"]["qwen3-4b"]["status"]=="completed"
    assert result["models"]["qwen3-4b"]["paired_inputs"]["same_native_input"]==4
    assert result["models"]["qwen3-4b"]["summary"]["video"]["candidates"][0]["episode_decision"]["evidence"]=="visible_no_contact"
    assert len({e[3] for e in events if e[0]=="review"})==1
    assert events.index(("close","qwen25-3b"))<events.index(("load","qwen3-8b"))
    assert database.read_bytes()==original and (output/"goalkeeper_highlights.mp4").read_bytes()==b"untouched"
    assert result["production_model_changed"] is False
    assert parser().parse_args(["analyze","video","--vlm-compare","--vlm-models","qwen3-4b","--vlm-frame-count","8"]).vlm_frame_count==8


def test_unknown_overview_does_not_certify_absence():
    sequences=[{"index":1,"id":"overview","overview":True,"center":1.},
               {"index":1,"id":"local","overview":False,"center":2.}]
    result=compare.aggregate_candidates(sequences,{"local":{"video":{"gated":{"evidence":"visible_no_contact"}}}},"video",{})
    assert result[0]["episode_decision"]["evidence"]=="unknown"


def test_native_internvl_processor_preserves_video_frame_count():
    from transformers import InternVLProcessor, InternVLVideoProcessor, GotOcr2ImageProcessor, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    vocab={"[UNK]":0,"<img>":1,"</img>":2,"<IMG_CONTEXT>":3,"<video>":4}
    tokenizer=Tokenizer(WordLevel(vocab,unk_token="[UNK]"));tokenizer.pre_tokenizer=Whitespace()
    fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token="[UNK]",
        extra_special_tokens={"start_image_token":"<img>","end_image_token":"</img>",
                              "context_image_token":"<IMG_CONTEXT>","video_token":"<video>"})
    template=("{% for message in messages %}{% for item in message.content %}"
        "{% if item.type == 'image' %}<IMG_CONTEXT>{% elif item.type == 'video' %}<video>"
        "{% else %}{{item.text}}{% endif %}{% endfor %}{% endfor %}")
    processor=InternVLProcessor(image_processor=GotOcr2ImageProcessor(),tokenizer=fast,
        video_processor=InternVLVideoProcessor(),chat_template=template)
    backend=object.__new__(TransformersBackend);backend.profile=PROFILES["internvl35-8b"];backend.processor=processor
    images=[Image.new("RGB",(100,140),(i*20,0,0)) for i in range(4)]
    # Exercise the actual InternVL vision forward/pixel shuffle, not just the processor.
    from transformers import InternVLConfig, InternVLVisionConfig, InternVLForConditionalGeneration, Qwen2Config
    import torch
    vision=InternVLVisionConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                               num_attention_heads=2,image_size=(448,448))
    language=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=2)
    backend.model=InternVLForConditionalGeneration(InternVLConfig(vision_config=vision,text_config=language))
    inputs,record=backend.prepare(images,6.25,"video","Test")
    assert record["represented_frames"]==4 and record["temporal_frame_count_verified"]
    assert record["pixel_values"]["shape"][-2:]==[448,448]
    with torch.inference_mode():
        features=backend.model.get_image_features(inputs["pixel_values"])
    assert features.pooler_output.shape[:2]==(4,256)
