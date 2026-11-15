from types import SimpleNamespace

import pytest

from goalkeeper_highlights.detection import clamp_clip_windows_to_sources, extend_and_chain_clip_windows
from goalkeeper_highlights.models import Candidate


def c(**kw):
    base = dict(start=0.0, end=10.0, trigger_time=5.0, min_normalized_distance=0.2,
                keeper_track_id=1, accepted=True, identity_confidence=0.75, ball_confidence=0.5,
                contact_frames=4, event_score=0.5, action_start=4.0, action_end=6.0,
                score_breakdown={}, keeper_label="Keeper #1")
    base.update(kw)
    return Candidate(**base)


def test_clip11_stationary_distribution_keeps_longer_tail_across_contiguous_source():
    x = c(candidate_id="clip-11", start=1561.36, end=1579.76, trigger_time=1565.36,
          category="distribution", action_start=1565.36, action_end=1567.76, contact_frames=8,
          departure_speed=0.0, score_breakdown={"recovery_continuation_valid": 1.0, "controlled_release_detected": 0.0})
    cfg = {"distribution_minimum_tail_seconds": 2.5,
           "distribution_unreleased_stationary_control_tail_seconds": 8.5,
           "distribution_unreleased_stationary_max_departure_speed": 0.5}
    manifest = SimpleNamespace(files=[SimpleNamespace(global_start_seconds=0.0, global_end_seconds=1568.16),
                                      SimpleNamespace(global_start_seconds=1568.16, global_end_seconds=3036.0)])
    clamp_clip_windows_to_sources([x], manifest, cfg)
    assert x.end == pytest.approx(1576.26)
    assert x.score_breakdown["distribution_cross_source_stationary_control_tail"] == 1.0


def test_clip17_stationary_unreleased_control_gets_two_more_seconds():
    x = c(candidate_id="clip-17", start=1948.56, end=1957.12, trigger_time=1952.56,
          category="distribution", action_start=1952.56, action_end=1953.52, contact_frames=5,
          departure_speed=0.0, score_breakdown={"controlled_release_detected": 0.0, "recovery_continuation_valid": 1.0})
    cfg = {"interaction_validation": {"enabled": False}, "distribution_unreleased_control_tail_seconds": 6.5,
           "distribution_unreleased_stationary_control_tail_seconds": 8.5,
           "distribution_unreleased_stationary_max_departure_speed": 0.5}
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.end == pytest.approx(1962.02)


def test_clip20_strong_release_tail_gets_two_more_seconds():
    x = c(candidate_id="clip-20", start=2026.88, end=2041.04, trigger_time=2030.88,
          category="distribution", action_start=2030.88, action_end=2037.04, contact_frames=35,
          departure_speed=46.8, possession_duration=1.92, clip_end_reason="controlled_release",
          merged_from=["raw-followup"], score_breakdown={"controlled_release_detected": 1.0,
          "distribution_strong_release_tail_applied": 1.0, "controlled_release_effective_clip_end": 2041.04})
    cfg = {"interaction_validation": {"enabled": False}, "distribution_compact_release_min_departure_speed": 3.0,
           "distribution_compact_release_extra_tail_seconds": 4.5, "distribution_strong_release_extra_tail_seconds": 6.5}
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.end == pytest.approx(2047.54)


def test_clip22_diagnostic_recovery_uses_trigger_fallback_without_absorbed_children():
    x = c(candidate_id="diagnostic-recovery-0011", start=2144.0, end=2181.84, trigger_time=2168.0,
          category="recovery_uncovered_activity", recovery_candidate=True, action_start=2148.0, action_end=2177.84,
          contact_frames=8, merged_from=["diagnostic-recovery-0012", "diagnostic-recovery-0013", "diagnostic-recovery-0014", "raw-0031"])
    cfg = {"interaction_validation": {"enabled": False}, "diagnostic_recovery_focus_pre_seconds": 2.0,
           "diagnostic_recovery_focus_post_seconds": 4.0, "diagnostic_recovery_trigger_post_seconds": 6.0}
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.start == pytest.approx(2166.0)
    assert result.end == pytest.approx(2174.0)


def test_clip26_merged_control_gets_two_more_seconds():
    x = c(candidate_id="clip-26", start=2704.36, end=2722.36, trigger_time=2708.88,
          category="catch_or_control", action_start=2707.36, action_end=2720.8, contact_frames=93,
          possession_duration=5.6, clip_boundary_reason="merged_action_core", merged_from=["a", "b"],
          score_breakdown={"catch_control_merged_core_minimum_tail_applied": 1.0})
    cfg = {"interaction_validation": {"enabled": False}, "catch_control_merged_core_minimum_tail_seconds": 4.5}
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.end == pytest.approx(2725.3)


def test_clip28_clearance_uses_trigger_action_fallback_without_absorbed_children():
    x = c(candidate_id="diagnostic-recovery-0019", start=2830.0, end=2875.0, trigger_time=2850.32,
          category="keeper_clearance", recovery_candidate=True, action_start=2836.0, action_end=2866.0,
          contact_frames=158, merged_from=["raw-0045", "raw-0046", "raw-0047", "raw-0048"])
    cfg = {"interaction_validation": {"enabled": False}, "diagnostic_clearance_focus_pre_seconds": 1.0,
           "diagnostic_clearance_focus_post_seconds": 2.0, "diagnostic_clearance_trigger_start_offset_seconds": 0.5}
    result = extend_and_chain_clip_windows([x], 3036.0, cfg)[0]
    assert result.start == pytest.approx(2850.82)
    assert result.end == pytest.approx(2868.0)
