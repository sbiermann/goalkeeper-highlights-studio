import json
from types import SimpleNamespace
from PIL import Image

from goalkeeper_highlights import qwen_evidence_audit as audit
from goalkeeper_highlights.qwen_contact_quality import pose_proximity, fresh_agreement
from goalkeeper_highlights.qwen_action_episodes import Episode, distinct_episode, episode_decision

KEEPER=(100,50,140,150)


def row(i,t,gap,actor="keeper",y=100,distances=None):
    x=120 if gap<.1 else 140+gap*100
    return {"frame":i,"decoder_aligned":True,"decoder_frame_index":i,"ball_track":1,
            "actual_timestamp":t,"ball_timestamp":t,"contact_offset":t-2.,
            "normalized_gap":gap,"actor":actor,"keeper_box":KEEPER,"ball_box":(x-4,y-4,x+4,y+4),
            "pose_distances":distances or {}}


def verdict(action,part,before,after,contacts=(3,),frames=(1,2,3,4)):
    return audit.decode_action(json.dumps({"action":action,"evidence_frames":list(frames),
        "confidence":.95,"quality_score":.9,"description":"Visible ball.",
        "contact_frames":list(contacts),"body_part":part,"ball_before":before,"ball_after":after}),4,{},quality=True)


def test_explicit_contact_and_geometry_reject_ready_stance_false_catch():
    rows=[row(1,1.8,.5,"away"),row(2,1.9,.3,"away"),
          row(3,2.,0,y=146,distances={"hand":.7,"foot":.01}),row(4,2.1,0,y=146)]
    assert audit.plausibility_gate(verdict("catch","hand","approach","controlled"),rows)["evidence"]=="unknown"
    assert audit.plausibility_gate(verdict("catch","hand","approach","controlled",contacts=()),rows)["evidence"]=="unknown"
    assert audit.plausibility_gate(verdict("receive","foot","approach","controlled"),rows)["category"]=="receive"
    assert audit.plausibility_gate(verdict("catch","foot","approach","controlled"),rows)["evidence"]=="unknown"


def test_catch_save_and_release_require_actual_local_ball_outcome():
    arrival=[row(1,1.8,.5,"away"),row(2,1.9,.3,"away"),
             row(3,2.,0,distances={"hand":.01}),row(4,2.1,0)]
    assert audit.plausibility_gate(verdict("catch","hand","approach","controlled"),arrival)["category"]=="catch"
    assert audit.plausibility_gate(verdict("save","hand","approach","deflected"),arrival)["evidence"]=="unknown"
    assert audit.plausibility_gate(verdict("pass","foot","controlled","departure"),arrival)["evidence"]=="unknown"
    departure=[row(1,1.8,0),row(2,1.9,0),row(3,2.,0,distances={"foot":.02}),row(4,2.1,.6,"away")]
    assert audit.plausibility_gate(verdict("pass","foot","controlled","departure"),departure)["category"]=="pass"
    assert audit.plausibility_gate(verdict("catch","hand","approach","controlled"),departure)["evidence"]=="unknown"


def test_field_actor_is_not_keeper_and_needs_motion():
    rows=[row(i,1.7+i*.1,.6,"field_player") for i in range(1,5)]
    for i,r in enumerate(rows):
        r.update(actor_box=(200,50,240,150),ball_box=(210+i*15,140,218+i*15,148))
    assert audit.plausibility_gate(verdict("field_player_contact","foot","approach","departure"),rows)["actor"]=="field_player"
    assert audit.plausibility_gate(verdict("catch","hand","approach","controlled"),rows)["evidence"]=="unknown"
    for r in rows:
        r["ball_box"]=rows[0]["ball_box"]
    assert audit.plausibility_gate(verdict("field_player_contact","foot","approach","departure"),rows)["evidence"]=="unknown"


def test_pose_distance_uses_only_visible_joints():
    joints=[(0,0,0.)]*17
    joints[9]=(120,100,.9)
    joints[15]=(124,140,.9)
    assert pose_proximity((116,96,124,104),joints,100)=={"hand":0.,"foot":.36}
    joints[9]=(120,100,.2)
    assert "hand" not in pose_proximity((116,96,124,104),joints,100)


def test_fresh_context_requires_matching_contact_time_and_body_part():
    def trial(t,part="hand"):
        return {"status":"reviewed","gated":{"evidence":"visible_contact","category":"catch","actor":"keeper",
                                            "body_part":part,"contact_times":[t]}}
    assert fresh_agreement(trial(2.),trial(2.08))["category"]=="catch"
    assert fresh_agreement(trial(2.),trial(2.3))["evidence"]=="unknown"
    assert fresh_agreement(trial(2.),trial(2.,"foot"))["evidence"]=="unknown"
    candidate=SimpleNamespace(review_start=1.,review_end=4.,review_source_start=1.,review_source_end=4.)
    old=[row(i,1.8+i*.1,.1) for i in range(1,5)]
    times=audit.context_timestamps(candidate,2.,old,[2.1],8)
    assert 2.1 in times and all(1.<=t<4. for t in times)
    assert any(all(abs(t-r["actual_timestamp"])>=.035 for r in old) for t in times)


def test_order_uses_actual_contact_and_distinct_actor_phases():
    assert distinct_episode(Episode(2.,"field_player_phase",1,"field_player",1.),
                            Episode(2.4,"distinct_keeper_phase",1,"keeper",1.))
    phases=[{"center":3.,"gated":{"evidence":"visible_contact","category":"pass","contact_times":[4.]}},
            {"center":3.2,"gated":{"evidence":"visible_contact","category":"receive","contact_times":[2.9]}}]
    assert [a["action"] for a in episode_decision(phases)["actions"]]==["receive","pass"]


def test_quality_budget_no_small_crop_or_gpu_memory_throttle():
    processor=SimpleNamespace(image_processor=SimpleNamespace(patch_size=14,merge_size=2))
    assert audit.adaptive_budgets([Image.new("RGB",(80,120))]*8,processor,"cpu")["high"]==768
    assert audit.decode_action(json.dumps({"action":"catch","evidence_frames":[1,2],"confidence":1.,
        "quality_score":1.,"description":"ready"}),4,{},quality=True)["evidence"]=="unknown"
