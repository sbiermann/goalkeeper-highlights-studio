import unittest
from unittest.mock import MagicMock
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.classification import calculate_routing, classify

class TestRoutingAndClassification(unittest.TestCase):
    def setUp(self):
        self.config = {
            "qwen": {
                "enabled": True,
                "model": "dummy",
                "routing": {
                    "enabled": True,
                    "high_threshold": 0.85,
                    "low_threshold": 0.15,
                    "recovery_force_medium": True,
                    "retry_enabled": True,
                    "retry_min_confidence": 0.40,
                    "retry_max_confidence": 0.70
                }
            },
            "runtime": {"verbose_console": False}
        }

    def test_routing_high(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.1, keeper_track_id=1)
        c.event_score = 0.90
        c.identity_confidence = .8
        c.ball_confidence = .7
        c.contact_frames = 3
        c.departure_speed = .3
        calculate_routing(c, self.config)
        self.assertEqual(c.routing_category, "HIGH")

    def test_routing_low(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.5, keeper_track_id=1)
        c.event_score = 0.10
        calculate_routing(c, self.config)
        self.assertEqual(c.routing_category, "LOW")

    def test_routing_medium(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.3, keeper_track_id=1)
        c.event_score = 0.50
        calculate_routing(c, self.config)
        self.assertEqual(c.routing_category, "MEDIUM")

    def test_routing_possession_bonus(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.2, keeper_track_id=1)
        c.event_score = 0.82
        c.identity_confidence = .8
        c.ball_confidence = .7
        c.contact_frames = 3
        c.possession_duration = 1.0
        calculate_routing(c, self.config)
        # 0.82 + 0.05 = 0.87 -> HIGH
        self.assertEqual(c.routing_category, "HIGH")

    def test_recovery_force_medium(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.1, keeper_track_id=1)
        c.event_score = 0.90
        c.recovery_candidate = True
        calculate_routing(c, self.config)
        self.assertEqual(c.routing_category, "MEDIUM")

    def test_classify_high_skips_qwen(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.1, keeper_track_id=1)
        c.event_score = 0.95
        c.identity_confidence = .8
        c.ball_confidence = .7
        c.contact_frames = 3
        c.departure_speed = .3
        candidates = [c]
        # We don't need a real video object because Qwen won't be called
        classify(None, candidates, self.config)
        self.assertTrue(c.accepted)
        self.assertEqual(c.category, "heuristic_high")
        self.assertEqual(c.qwen_retry_count, 0)

    def test_classify_low_skips_qwen(self):
        c = Candidate(start=0, end=5, trigger_time=2, min_normalized_distance=0.5, keeper_track_id=1)
        c.event_score = 0.05
        candidates = [c]
        classify(None, candidates, self.config)
        self.assertFalse(c.accepted)
        self.assertEqual(c.rejection_reason, "heuristic_low_score")
        self.assertEqual(c.qwen_retry_count, 0)

if __name__ == "__main__":
    unittest.main()

class TestQwenRetryDecision(unittest.TestCase):
    def setUp(self):
        self.config = {
            "qwen": {"routing": {
                "retry_enabled": True,
                "retry_min_confidence": 0.40,
                "retry_max_confidence": 0.70,
                "recovery_retry_min_confidence": 0.30,
                "short_action_motion_threshold": 0.30,
            }}
        }

    def test_uncertain_confidence_retries(self):
        from goalkeeper_highlights.classification import should_retry_qwen
        c = Candidate(0, 4, 2, 0.2, 1)
        self.assertTrue(should_retry_qwen(confidence=0.55, contact=True, parse_failed=False, candidate=c, config=self.config))

    def test_clear_confidence_does_not_retry(self):
        from goalkeeper_highlights.classification import should_retry_qwen
        c = Candidate(0, 4, 2, 0.2, 1)
        self.assertFalse(should_retry_qwen(confidence=0.92, contact=True, parse_failed=False, candidate=c, config=self.config))

    def test_parse_failure_retries(self):
        from goalkeeper_highlights.classification import should_retry_qwen
        c = Candidate(0, 4, 2, 0.2, 1)
        self.assertTrue(should_retry_qwen(confidence=0.0, contact=False, parse_failed=True, candidate=c, config=self.config))

    def test_no_retry_loop(self):
        from goalkeeper_highlights.classification import should_retry_qwen
        c = Candidate(0, 4, 2, 0.2, 1)
        c.qwen_retry_count = 1
        self.assertFalse(should_retry_qwen(confidence=0.55, contact=True, parse_failed=False, candidate=c, config=self.config))


def test_general_review_routes_rejected_recovery_and_uncertain_sweep():
    from goalkeeper_highlights.classification import needs_visual_review
    config = {"qwen": {"routing": {"review_uncertain_events": True}}}
    for offset in (0, 100, 2000):
        c = Candidate(offset, offset+10, offset+5, 0.3, 1, accepted=False,
                      recovery_candidate=True, event_score=0.4)
        assert needs_visual_review(c, config)
        calculate_routing(c, config)
        assert c.routing_category == "MEDIUM"
        c.continuation_absorbed = True
        assert not needs_visual_review(c, config)
    c = Candidate(0, 10, 5, 0.3, 1, category="sweep_or_one_on_one")
    assert needs_visual_review(c, config)
    c.departure_speed = 1.0
    assert not needs_visual_review(c, config)


def test_corner_requires_explicit_defending_evidence():
    from goalkeeper_highlights.classification import parse_visual_evidence
    assert parse_visual_evidence({"goalkeeper_contact": False, "category": "corner_kick", "defending_corner": True}) == (False, True)
    assert parse_visual_evidence({"goalkeeper_contact": "false", "category": "corner_kick", "defending_corner": "true"}) == (False, False)
    assert parse_visual_evidence({"goalkeeper_contact": False, "category": "none", "defending_corner": True}) == (False, False)


def test_compact_windows_preserve_action_and_merged_phases():
    from goalkeeper_highlights.classification import refine_compact_windows
    cfg = {"compact_action_windows": {"enabled": True}}
    for offset in (0, 100):
        c = Candidate(offset, offset+30, offset+12, 0.3, 1, category="save_or_deflection",
                      action_start=offset+10, action_end=offset+14)
        refine_compact_windows([c], cfg)
        assert (c.start, c.end) == (offset+7, offset+17)
        c.start, c.end = offset, offset+30
        c.merged_from = ["phase"]
        refine_compact_windows([c], cfg)
        assert (c.start, c.end) == (offset, offset+30)


def test_weak_continuation_does_not_prevent_compact_window():
    from goalkeeper_highlights.classification import refine_compact_windows
    cfg = {"compact_action_windows": {"enabled": True}}
    c = Candidate(0, 30, 12, 0.3, 1, category="catch_or_control",
                  action_start=10, action_end=14)
    c.score_breakdown["recovery_continuation_valid"] = 1.0
    refine_compact_windows([c], cfg)
    assert (c.start, c.end) == (7, 17)
    assert c.score_breakdown["compact_window_applied"] == 1.0
    c.start, c.end = 0, 30
    c.departure_speed = 0.8
    refine_compact_windows([c], cfg)
    assert (c.start, c.end) == (0, 30)
    assert c.score_breakdown["compact_window_reason"] == "corroborated_continuation"


def test_reclassify_cli_flag():
    from goalkeeper_highlights.cli import parser
    args = parser().parse_args(["analyze", "video.mp4", "--reclassify-only", "--qwen"])
    assert args.reclassify_only and args.qwen and not args.overwrite


def test_visual_evidence_requires_tracking_and_specific_observation():
    from goalkeeper_highlights.classification import apply_visual_decision
    data = {"goalkeeper_contact": True, "category": "save", "confidence": 0.95,
            "evidence": "visible_contact", "evidence_frames": [2]}
    c = Candidate(0, 10, 5, 0.3, 1, accepted=False)
    apply_visual_decision(c, data, {})
    assert not c.accepted
    c.identity_confidence = 0.8
    c.ball_confidence = 0.7
    c.contact_frames = 3
    c.departure_speed = 0.5
    apply_visual_decision(c, data, {}, repeated=True)
    assert not c.accepted
    apply_visual_decision(c, data, {})
    assert c.accepted
    assert c.score_breakdown["visual_decision_reason"] == "visual_contact_corroborated"


def test_action_centered_review_and_evidence_normalization():
    from goalkeeper_highlights.classification import review_timestamps, normalize_visual_evidence
    for offset in (0, 100):
        c = Candidate(offset, offset+30, offset+15, 0.3, 1)
        times = review_timestamps(c, 8)
        assert len(times) <= 8 and offset+15 in times
        assert times == sorted(times)
        assert sum(abs(t-offset-15) <= 1.5 for t in times) >= 5
    data = {"goalkeeper_contact": False, "evidence": {"visible_no_contact": True}, "evidence_frames": [2]}
    assert normalize_visual_evidence(data, 3)["evidence"] == "visible_no_contact"
    assert normalize_visual_evidence(data, 1)["evidence"] == "unknown"
    data["evidence"]["unknown"] = True
    assert normalize_visual_evidence(data, 3)["evidence"] == "unknown"


def test_compact_debug_export_preserves_originals(tmp_path):
    import zipfile
    from PIL import Image
    from goalkeeper_highlights.diagnostics import export_debug_archive
    from goalkeeper_highlights.cli import parser
    folder = tmp_path / "debug" / "qwen_inputs" / "001" / "first"
    folder.mkdir(parents=True)
    original = folder / "01.png"
    Image.new("RGB", (320, 180), "red").save(original)
    (tmp_path / "analysis.sqlite3").write_bytes(b"database")
    (tmp_path / "old.zip").write_bytes(b"old")
    (tmp_path / "clip.mp4").write_bytes(b"video")
    archive = export_debug_archive(tmp_path)
    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == {"debug/qwen_inputs/001/first/01.jpg", "analysis.sqlite3"}
        assert zf.read("analysis.sqlite3") == b"database"
        with zf.open("debug/qwen_inputs/001/first/01.jpg") as handle:
            assert Image.open(handle).size == (320, 180)
    assert original.exists()
    assert parser().parse_args(["debug-export", str(tmp_path), "--compact"]).compact


def test_split_debug_archives(tmp_path):
    import zipfile
    from goalkeeper_highlights.diagnostics import export_split_debug_archives
    folder = tmp_path / "debug" / "qwen_inputs"
    folder.mkdir(parents=True)
    (tmp_path / "debug" / "final_candidates.json").write_text("[]")
    (tmp_path / "analysis.sqlite3").write_bytes(b"database")
    for i in range(3):
        (folder / f"{i}.jpg").write_bytes(b"x" * 800)
    archives = export_split_debug_archives(tmp_path, max_image_bytes=1024)
    assert len(archives) == 5
    members = []
    for archive in archives:
        with zipfile.ZipFile(archive) as zf:
            assert zf.testzip() is None
            members.extend(zf.namelist())
        if "qwen_images" in archive.name:
            assert archive.stat().st_size <= 1024
    assert len(members) == len(set(members)) == 5
    assert (tmp_path / "analysis.sqlite3").read_bytes() == b"database"


def test_high_score_without_tracking_requires_review():
    c = Candidate(0, 5, 2, .1, 1, event_score=.95, accepted=True)
    calculate_routing(c, {"qwen": {"routing": {}}})
    assert c.routing_category == "MEDIUM"
    assert c.routing_reason == "high_requires_tracking_evidence"


def test_rejected_candidate_cannot_route_high_even_with_tracking():
    c = Candidate(0, 5, 2, .1, 1, event_score=.95, accepted=False,
                  identity_confidence=.8, ball_confidence=.7, contact_frames=3, departure_speed=.3)
    calculate_routing(c, {"qwen": {"routing": {}}})
    assert c.routing_category == "MEDIUM"
