import json
from types import SimpleNamespace

from PIL import Image

from goalkeeper_highlights import qwen_evidence_audit as audit
from goalkeeper_highlights.qwen_action_episodes import (
    Episode, action_episodes, actual_coverage, retry_centers, episode_decision)
from goalkeeper_highlights.qwen_ball_evidence import BallObservation, build_tracks, observation_at, supported, predicted_link
from goalkeeper_highlights.qwen_review import budgeted_images

KEEPER=(100.,50.,140.,150.)
FIELD=(200.,50.,240.,150.)


def obs(t,x,y=100.,others=(),confidence=.8):
    return BallObservation(t,(x-4,y-4,x+4,y+4),confidence,KEEPER,other_people=others)


def test_same_frame_association_does_not_use_neighboring_competitor():
    main=[obs(i*.04,70+i*5) for i in range(8)]
    adjacent=[obs(i*.04+.03,260+i*2) for i in range(8)]
    tracks=build_tracks(main+adjacent)
    # Competing observations outside the common timestamp tolerance do not
    # invalidate a same-frame ball at planning or actual seek.
    for t in (0.08,.12,.16):
        item,reason=observation_at(tracks,t)
        assert item is not None and abs(item.timestamp-t)<.001
        assert item.center[0]<150


def test_velocity_association_and_static_object_veto():
    moving=[obs(i*.04,40+i*10) for i in range(4)]
    forward=obs(.16,80)
    reversal=obs(.16,61)
    assert predicted_link(moving,forward)<predicted_link(moving,reversal)
    static=[obs(i*.04,115,148) for i in range(12)]
    build_tracks(static)
    assert not any(supported(x) for x in static)


def test_field_actor_before_later_keeper_action_and_control_phases():
    # Separate field-player contact and a later keeper approach / release.
    field=[obs(1+i*.08,x,others=(FIELD,)) for i,x in enumerate((180,193,201,213,218,228,248))]
    incoming=[obs(5+i*.08,x,others=(FIELD,)) for i,x in enumerate((60,70,80,90,100,110,120,125,132))]
    outgoing=[obs(9+i*.08,x,others=(FIELD,)) for i,x in enumerate((120,132,142,155,168,180,185))]
    tracks=build_tracks(field+incoming+outgoing)
    assert field[3].actor=="field_player"
    assert incoming[6].actor=="keeper"
    plans=action_episodes(tracks,1.2,0.,12.)
    assert len(plans)<=8
    assert any(p.actor=="field_player" and p.center<2 for p in plans),plans
    assert any(p.actor=="keeper" and 5<=p.center<=6 for p in plans),plans
    assert any(p.actor=="keeper" and 9<=p.center<=10 for p in plans),plans


def row(i,t,gap,actor="keeper",track=1):
    return {"frame":i,"decoder_aligned":True,"decoder_frame_index":i,"ball_track":track,
            "ball_timestamp":t,"contact_offset":t-2.,"normalized_gap":gap,"actor":actor}


def verdict(action,frames):
    raw=json.dumps({"action":action,"evidence_frames":frames,"confidence":.9,"quality_score":.9,"description":"Visible ball."})
    return audit.decode_action(raw,4,{})


def test_action_gate_uses_actor_and_temporal_direction():
    arrival=[row(1,1.8,.6,"away"),row(2,1.9,.35,"away"),row(3,2.,.04),row(4,2.1,.03)]
    release=[row(1,1.8,.02),row(2,1.9,.04),row(3,2.,.4,"away"),row(4,2.1,.6,"away")]
    assert audit.plausibility_gate(verdict("receive",[1,2,3]),arrival)["category"]=="receive"
    assert audit.plausibility_gate(verdict("pass",[1,2,3]),arrival)["evidence"]=="unknown"
    assert audit.plausibility_gate(verdict("pass",[1,2,3]),release)["evidence"]=="visible_contact"
    assert audit.plausibility_gate(verdict("save",[1,2,3]),release)["evidence"]=="unknown"
    field=[row(i,1.8+i*.1,.6,"field_player") for i in range(1,5)]
    assert audit.plausibility_gate(verdict("field_player_contact",[1,2,3]),field)["actor"]=="field_player"
    assert audit.plausibility_gate(verdict("catch",[1,2,3]),field)["evidence"]=="unknown"


def test_actual_decoded_coverage_triggers_retry_even_when_plan_adequate(monkeypatch):
    partial=[row(1,1.8,.6,"away"),row(2,2.,.04)]
    complete=[row(1,1.8,.6,"away"),row(2,1.9,.35,"away"),row(3,2.,.04),row(4,2.1,.02)]
    assert not actual_coverage(partial)["adequate"]
    assert actual_coverage(complete)["adequate"]
    track=build_tracks([obs(1.8+i*.08,80+i*9) for i in range(6)])
    images=[Image.new("RGB",(120,140))]*4
    seen=[]
    def focused(*args):
        seen.append(1)
        return images,partial if len(seen)==1 else complete
    monkeypatch.setattr(audit,"focused_sequence",focused)
    monkeypatch.setattr(audit,"contact_coverage",lambda *a:{"adequate":True})
    monkeypatch.setattr(audit,"retry_ball_observations",lambda *a,**kw:([obs(1.8+i*.08,80+i*9) for i in range(6)],{"status":"completed"}))
    candidate=SimpleNamespace(review_start=0.,review_end=8.,review_source_end=8.)
    remaining=[3]
    _,_,rows,report,_=audit.prepare_episode(None,candidate,Episode(2.,"supported_near_keeper_motion",0,"keeper",10.),
        4,None,track,None,[(2.,1.2,1.5)],remaining)
    assert report["cached_coverage"]["adequate"] and report["used"]
    assert rows==complete and remaining==[2]
    attempts=retry_centers(2.,0.,20.,16.,[])
    assert 3<=len(attempts)<=5 and attempts[1][0]>2 and attempts[1][2]>attempts[0][2]


def test_quality_budget_preserves_small_crop_visibility():
    processor=SimpleNamespace(image_processor=SimpleNamespace(patch_size=14,merge_size=2))
    small=[Image.new("RGB",(159,213))]*8
    large=[Image.new("RGB",(1920,1080))]*8
    small_plan=audit.adaptive_budgets(small,processor,"cpu")
    large_plan=audit.adaptive_budgets(large,processor,"cpu")
    assert small_plan["low"]==384 and small_plan["high"]==768
    assert large_plan["high"]*8==6144
    for images,plan in ((small,small_plan),(large,large_plan)):
        actual=budgeted_images(images,plan["high"],14,2)
        assert all(w*h<=plan["high"]*28**2 for w,h in [im.size for im in actual])


def test_chain_evaluation_and_field_player_event_not_keeper_highlight():
    def phase(t,evidence,category,actor):
        return {"center":t,"gated":{"evidence":evidence,"category":category,"actor":actor}}
    phases=[phase(1.,"visible_no_contact","none","field_player"),phase(9.,"visible_contact","catch","keeper")]
    result=episode_decision(phases)
    assert [a["action"] for a in result["actions"]]==["field_player_contact","catch"]
    assert episode_decision(phases[:1])["evidence"]=="visible_no_contact"
    ref={"index":1,"expected_actions":["field_player_contact","catch"],"episode_decision":result}
    assert audit.chain_metrics([ref])["ordered_matches"]==1
    ref["expected_actions"]=["catch","receive"]
    assert audit.chain_metrics([ref])["ordered_matches"]==0
    ref["expected_actions"]=[]
    assert audit.chain_metrics([ref])["keeper_false_positives"]==1


def test_reference_sequence_validation_and_snapshot_binding(tmp_path):
    snapshot=[{"candidate_id":"example-a"},{"candidate_id":"example-b"},{"candidate_id":"example-c"}]
    expected=[["receive","pass"],[],["field_player_contact","catch"]]
    path=tmp_path/"reference_labels.json"
    payload={"snapshot_sha256":audit.snapshot_hash(snapshot),"labels":[
        {"index":1,"expected":"visible_contact","expected_category":"pass","expected_actions":expected[0]},
        {"index":2,"expected":"visible_no_contact","expected_category":"none","expected_actions":expected[1]},
        {"index":3,"expected":"visible_contact","expected_category":"catch","expected_actions":expected[2]}]}
    path.write_text(json.dumps(payload))
    loaded=audit.reference_labels(path,snapshot)
    assert [loaded[i]["expected_actions"] for i in range(1,4)]==expected
    payload["labels"][1]["expected_actions"]=["save"]
    path.write_text(json.dumps(payload))
    import pytest
    with pytest.raises(ValueError,match="contradicts"):
        audit.reference_labels(path,snapshot)
