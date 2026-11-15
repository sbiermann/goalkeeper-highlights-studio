from types import SimpleNamespace

from goalkeeper_highlights.detection import _has_real_keeper_interaction, clamp_clip_windows_to_sources, extend_and_chain_clip_windows
from goalkeeper_highlights.models import Candidate


def candidate(**kw):
    base = dict(start=0, end=10, trigger_time=5, min_normalized_distance=.2, keeper_track_id=1,
                accepted=True, identity_confidence=.75, ball_confidence=.5, contact_frames=4,
                event_score=.5, action_start=4, action_end=6, score_breakdown={})
    base.update(kw)
    return Candidate(**base)


def test_bootstrap_recovery_rescues_v15_start_action_but_is_time_bounded():
    cfg = {"bootstrap_recovery_max_seconds": 20.0, "interaction_validation": {"enabled": True,
        "minimum_motion_signal": .08, "minimum_recovery_interaction_score": .45,
        "bootstrap_recovery_min_contact_frames": 2, "bootstrap_recovery_min_ball_confidence": .40,
        "bootstrap_recovery_min_identity_confidence": .70, "bootstrap_recovery_min_event_score": .55,
        "bootstrap_recovery_min_pass_keeper_motion": .30}}
    x = candidate(category="recovery_keeper_interaction", recovery_candidate=True, trigger_time=10.24,
        contact_frames=2, ball_confidence=.4198, identity_confidence=.75, event_score=.604,
        score_breakdown={"recovery_keeper_motion": .345, "bootstrap_recovery_candidate": 1.0})
    assert _has_real_keeper_interaction(x, cfg)
    assert x.score_breakdown["bootstrap_recovery_rescue"] == 1.0
    late = candidate(category="recovery_keeper_interaction", recovery_candidate=True, trigger_time=186.0,
        contact_frames=4, ball_confidence=.579, identity_confidence=.75, event_score=.82,
        score_breakdown={"recovery_keeper_motion": .633, "recovery_frames": 4})
    assert not _has_real_keeper_interaction(late, cfg)


def test_distribution_minimum_tail_can_cross_contiguous_camera_file_boundary():
    x = candidate(start=1561.36, end=1579.76, trigger_time=1565.36, category="distribution",
                  action_start=1565.36, action_end=1567.76, contact_frames=8)
    manifest = SimpleNamespace(files=[
        SimpleNamespace(global_start_seconds=0.0, global_end_seconds=1568.16),
        SimpleNamespace(global_start_seconds=1568.16, global_end_seconds=3036.0),
    ])
    clamp_clip_windows_to_sources([x], manifest, {"distribution_minimum_tail_seconds": 2.5})
    assert x.end == 1570.26
    assert x.clip_boundary_reason == "distribution_minimum_tail_across_source"


def test_sustained_recovery_pressure_exports_active_trailing_window():
    # Reproduce the real V15.0.1 clip-26 path: after merging the candidate no
    # longer carries the earlier rescue marker. The final interaction check must
    # restore the specific sustained-pressure marker before clip planning trims.
    x = candidate(start=2740.0, end=2795.4, trigger_time=2780.32, category="recovery_keeper_interaction",
                  recovery_candidate=True, action_start=2748.0, action_end=2786.96, contact_frames=13,
                  ball_confidence=.563, identity_confidence=.75, event_score=.82, keeper_motion=0.0,
                  score_breakdown={"recovery_frames": 2})
    result = extend_and_chain_clip_windows([x], 3036.0, {
        "default_pre_roll_seconds": 6.0,
        "default_post_roll_seconds": 7.0,
        "max_dynamic_clip_seconds": 45.0,
        "minimum_clip_seconds": 6.0,
        "recovery_pressure_active_window_seconds": 22.0,
        "recovery_pressure_active_tail_seconds": 0.04,
        "interaction_validation": {
            "enabled": True,
            "minimum_motion_signal": .08,
            "minimum_recovery_interaction_score": .45,
            "recovery_pressure_min_contact_frames": 10,
            "recovery_pressure_min_ball_confidence": .50,
            "recovery_pressure_min_identity_confidence": .70,
            "recovery_pressure_min_event_score": .60,
        },
    })
    assert result[0].score_breakdown["recovery_sustained_pressure_rescue"] == 1.0
    assert result[0].start == 2765.0
    assert result[0].end == 2787.0
    assert result[0].clip_boundary_reason == "recovery_pressure_active_window"
