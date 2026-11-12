from pathlib import Path

from goalkeeper_highlights.detection import _has_real_keeper_interaction, extend_and_chain_clip_windows
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.store import AnalysisStore


def c(**kw):
    base=dict(start=0,end=10,trigger_time=5,min_normalized_distance=.2,keeper_track_id=1,
              accepted=True,identity_confidence=.75,ball_confidence=.5,contact_frames=4,event_score=.5,
              action_start=4,action_end=6,score_breakdown={})
    base.update(kw)
    return Candidate(**base)

CFG={"interaction_validation": {"enabled": True,"minimum_motion_signal":.08,"minimum_recovery_interaction_score":.45,
    "distribution_control_min_contact_frames":5,"distribution_control_min_ball_confidence":.40,
    "distribution_control_min_identity_confidence":.70,"distribution_control_min_keeper_motion":.15,
    "distribution_control_static_min_contact_frames":8,"distribution_control_static_min_ball_confidence":.65,
    "recovery_keeper_dynamics_min_motion":.75,"recovery_keeper_dynamics_min_ball_confidence":.30,
    "recovery_keeper_dynamics_min_identity_confidence":.60,"recovery_pressure_min_contact_frames":10,
    "recovery_pressure_min_ball_confidence":.50,"recovery_pressure_min_identity_confidence":.70,
    "recovery_pressure_min_event_score":.60}}


def test_clip1_style_recovery_is_not_force_promoted_without_final_interaction():
    x=c(category="recovery_keeper_interaction", recovery_candidate=True, contact_frames=4,
        ball_confidence=.579,event_score=.82,keeper_motion=0,score_breakdown={"recovery_keeper_motion":.633,"recovery_ball_motion":1.579,"recovery_approach":.61,"recovery_frames":4})
    assert not _has_real_keeper_interaction(x, CFG)
    assert x.rejection_reason == "insufficient_recovery_interaction_score"
    assert x.score_breakdown["recovery_override_guard"] == 1.0


def test_clip7_style_distribution_with_strong_static_control_is_rescued():
    x=c(category="distribution",contact_frames=8,ball_confidence=.767,identity_confidence=.761,
        keeper_motion=.038,event_score=.368)
    assert _has_real_keeper_interaction(x, CFG)
    assert x.score_breakdown["distribution_control_rescue"] == 1.0


def test_clip16_style_distribution_with_keeper_motion_is_rescued():
    x=c(category="distribution",contact_frames=5,ball_confidence=.409,identity_confidence=.741,
        keeper_motion=.174,event_score=.416)
    assert _has_real_keeper_interaction(x, CFG)
    assert x.accepted


def test_clip26_style_sustained_recovery_pressure_is_rescued():
    x=c(category="recovery_uncovered_activity",recovery_candidate=True,contact_frames=13,
        ball_confidence=.563,identity_confidence=.75,keeper_motion=0,event_score=.82)
    assert _has_real_keeper_interaction(x, CFG)
    assert x.score_breakdown["recovery_sustained_pressure_rescue"] == 1.0


def test_clip28_style_keeper_dynamics_is_rescued():
    x=c(category="recovery_uncovered_activity",recovery_candidate=True,contact_frames=1,
        ball_confidence=.359,identity_confidence=.65,keeper_motion=1.065,event_score=.637)
    assert _has_real_keeper_interaction(x, CFG)
    assert x.score_breakdown["recovery_keeper_dynamics_rescue"] == 1.0


def test_bootstrap_backfill_uses_selected_person_track(tmp_path: Path):
    store=AnalysisStore(tmp_path/'a.db')
    store.append_frames([(1,2.0,2,1,1,None),(2,4.0,2,1,1,None)])
    store.append_detections([(1,2.0,7,0,.9,0,0,10,20),(1,2.0,3,32,.8,2,2,4,4),
                             (2,4.0,8,0,.9,0,0,10,20),(2,4.0,3,32,.8,2,2,4,4)])
    assert store.backfill_keeper_track_before(track_id=7,end_timestamp=5.0)==1
    rows=store.keeper_identity_timeline()
    assert rows[0]["keeper_track_id"]==7
    assert rows[1]["keeper_track_id"] is None
    store.close()
