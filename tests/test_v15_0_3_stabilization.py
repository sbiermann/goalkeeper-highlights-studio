from types import SimpleNamespace

import pytest

from goalkeeper_highlights.detection import (
    _has_real_keeper_interaction,
    clamp_clip_windows_to_sources,
    extend_and_chain_clip_windows,
)
from goalkeeper_highlights.models import Candidate


def c(**kw):
    base = dict(
        start=0.0,
        end=10.0,
        trigger_time=5.0,
        min_normalized_distance=0.2,
        keeper_track_id=1,
        accepted=True,
        identity_confidence=0.75,
        ball_confidence=0.5,
        contact_frames=4,
        event_score=0.5,
        action_start=4.0,
        action_end=6.0,
        score_breakdown={},
    )
    base.update(kw)
    return Candidate(**base)


def test_clip29_dynamics_only_recovery_needs_corroboration():
    x = c(
        category="recovery_uncovered_activity",
        recovery_candidate=True,
        contact_frames=1,
        ball_confidence=0.359,
        identity_confidence=0.65,
        keeper_motion=1.065,
        event_score=0.637,
        min_normalized_distance=0.382,
        possession_duration=0.0,
    )
    cfg = {
        "interaction_validation": {
            "enabled": True,
            "minimum_motion_signal": 0.08,
            "minimum_recovery_interaction_score": 0.45,
            "recovery_keeper_dynamics_min_motion": 0.75,
            "recovery_keeper_dynamics_min_ball_confidence": 0.30,
            "recovery_keeper_dynamics_min_identity_confidence": 0.60,
            "recovery_keeper_dynamics_min_contact_frames": 2,
            "recovery_keeper_dynamics_min_possession_seconds": 0.20,
            "recovery_keeper_dynamics_max_distance": 0.30,
        }
    }
    assert not _has_real_keeper_interaction(x, cfg)
    assert x.rejection_reason == "insufficient_recovery_interaction_score"


def test_unreleased_control_tail_survives_contiguous_source_boundary():
    x = c(
        candidate_id="clip-11",
        start=1561.36,
        end=1579.76,
        trigger_time=1565.36,
        category="distribution",
        action_start=1565.36,
        action_end=1567.76,
        contact_frames=8,
        score_breakdown={
            "controlled_release_detected": 0.0,
            "recovery_continuation_valid": 1.0,
        },
    )
    cfg = {
        "interaction_validation": {"enabled": False},
        "distribution_unreleased_control_tail_seconds": 6.5,
        "distribution_minimum_tail_seconds": 2.5,
    }
    planned = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert planned.end == pytest.approx(1574.26)
    manifest = SimpleNamespace(
        files=[
            SimpleNamespace(global_start_seconds=0.0, global_end_seconds=1568.16),
            SimpleNamespace(global_start_seconds=1568.16, global_end_seconds=3036.0),
        ]
    )
    clamp_clip_windows_to_sources([planned], manifest, cfg)
    assert planned.end == pytest.approx(1574.26)
    assert planned.score_breakdown["distribution_cross_source_tail_applied"] == 1.0


def test_restart_control_compaction_never_ends_before_long_observed_action():
    x = c(
        candidate_id="clip-24",
        start=2371.28,
        end=2434.04,
        trigger_time=2375.28,
        category="catch_or_control",
        action_start=2375.28,
        action_end=2423.04,
        contact_frames=428,
        possession_duration=17.36,
        score_breakdown={
            "restart_control_rescue_applied": 1.0,
            "restart_control_rescue_original_start": 2371.28,
            "restart_control_rescue_original_end": 2427.04,
        },
    )
    cfg = {
        "interaction_validation": {"enabled": False},
        "restart_control_rescue_max_clip_seconds": 18.0,
        "restart_control_rescue_action_tail_seconds": 4.0,
        "restart_control_rescue_long_possession_min_seconds": 5.0,
        "restart_control_rescue_long_contact_min_frames": 20,
    }
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.end == pytest.approx(2427.04)
    assert result.score_breakdown["restart_control_rescue_action_end_preserved"] == 1.0


def test_merged_catch_core_keeps_minimum_tail():
    x = c(
        candidate_id="clip-26",
        start=2704.36,
        end=2722.36,
        trigger_time=2708.88,
        category="catch_or_control",
        action_start=2708.88,
        action_end=2720.80,
        contact_frames=93,
        possession_duration=5.6,
        clip_boundary_reason="merged_action_core",
        merged_from=["a", "b"],
    )
    cfg = {
        "interaction_validation": {"enabled": False},
        "catch_control_merged_core_minimum_tail_seconds": 2.5,
    }
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.end >= 2723.30


def test_broad_diagnostic_recovery_focuses_strongest_diagnostic_child():
    main = c(
        candidate_id="diagnostic-recovery-0011",
        start=2144.0,
        end=2181.84,
        trigger_time=2168.0,
        category="recovery_uncovered_activity",
        recovery_candidate=True,
        action_start=2148.0,
        action_end=2177.84,
        contact_frames=8,
        merged_from=["diagnostic-recovery-0012", "diagnostic-recovery-0013", "diagnostic-recovery-0014", "raw-0031"],
    )
    children = [
        c(candidate_id="diagnostic-recovery-0012", start=2156, end=2158, action_start=2156, action_end=2158, event_score=.33, accepted=False, continuation_absorbed=True),
        c(candidate_id="diagnostic-recovery-0013", start=2162, end=2164, action_start=2162, action_end=2164, event_score=.50, accepted=False, continuation_absorbed=True),
        c(candidate_id="diagnostic-recovery-0014", start=2168, end=2170, action_start=2168, action_end=2170, event_score=.63, accepted=False, continuation_absorbed=True),
        c(candidate_id="raw-0031", start=2176.72, end=2177.84, action_start=2176.72, action_end=2177.84, event_score=.40, accepted=False, continuation_absorbed=True),
    ]
    cfg = {
        "interaction_validation": {"enabled": False},
        "diagnostic_recovery_focus_pre_seconds": 2.0,
        "diagnostic_recovery_focus_post_seconds": 4.0,
    }
    result = extend_and_chain_clip_windows([main, *children], 3036.0, cfg)
    focused = next(item for item in result if item.candidate_id == "diagnostic-recovery-0011")
    assert focused.start == pytest.approx(2166.0)
    assert focused.end == pytest.approx(2174.0)
    assert focused.clip_boundary_reason == "diagnostic_recovery_strongest_child_window"


def test_diagnostic_clearance_focuses_last_strong_control_child():
    main = c(
        candidate_id="diagnostic-recovery-0019",
        start=2830.0,
        end=2875.0,
        trigger_time=2850.32,
        category="keeper_clearance",
        recovery_candidate=True,
        action_start=2836.0,
        action_end=2866.0,
        contact_frames=158,
        merged_from=["raw-0045", "raw-0046", "raw-0047", "raw-0048"],
    )
    children = [
        c(candidate_id="raw-0045", action_start=2848.0, action_end=2848.72, contact_frames=3, accepted=False, continuation_absorbed=True),
        c(candidate_id="raw-0046", action_start=2848.0, action_end=2849.6, contact_frames=3, accepted=False, continuation_absorbed=True),
        c(candidate_id="raw-0047", action_start=2849.68, action_end=2853.68, contact_frames=34, accepted=False, continuation_absorbed=True),
        c(candidate_id="raw-0048", action_start=2856.16, action_end=2866.0, contact_frames=117, accepted=False, continuation_absorbed=True),
    ]
    cfg = {
        "interaction_validation": {"enabled": False},
        "diagnostic_clearance_focus_pre_seconds": 1.0,
        "diagnostic_clearance_focus_post_seconds": 2.0,
    }
    result = extend_and_chain_clip_windows([main, *children], 3036.0, cfg)
    focused = next(item for item in result if item.candidate_id == "diagnostic-recovery-0019")
    assert focused.start == pytest.approx(2855.16)
    assert focused.end == pytest.approx(2868.0)
    assert focused.clip_boundary_reason == "diagnostic_clearance_strongest_child_window"
