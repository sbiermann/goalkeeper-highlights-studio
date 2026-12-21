import json
import zipfile

from goalkeeper_highlights.detection_health import DetectionHealth
from goalkeeper_highlights.diagnostics import create_debug_package
from goalkeeper_highlights.models import Box
from goalkeeper_highlights.store import AnalysisStore


def test_health_counts_trackless_objects_and_detects_confidence_gate():
    health = DetectionHealth()
    person = Box(0, 0, 10, 20, .9, 0, 1)
    ball = Box(0, 0, 4, 4, .14, 32, None)
    health.observe(0., [person, ball], .15)
    health.observe(.1, [], .15)
    report = health.summary()
    assert report["person_detections"] == report["tracked_person_detections"] == 1
    assert report["ball_detections"] == 1
    assert report["tracked_ball_detections"] == report["qualified_ball_detections"] == 0
    assert report["empty_frames"] == 1 and report["person_frame_fraction"] == .5
    assert "confidence threshold" in report["warning"]


def test_tracking_collapse_is_distinct_from_identity_failure():
    health = DetectionHealth()
    person = Box(0, 0, 10, 20, .9, 0, 1)
    for i in range(300):
        health.observe(i*.1, [person] if i < 10 else [], .15)
    report = health.summary()
    assert report["measurement_stage"] == "post_tracking_before_keeper_ball_gates"
    assert report["person_frame_fraction"] == 10/300
    assert report["empty_frames"] == 290
    assert report["longest_no_person_seconds"] > 25
    assert "Critically low person" in report["warning"]
    assert "No ball detections" in report["warning"]


def test_detection_health_is_exported_in_diagnostic_zip(tmp_path):
    store = AnalysisStore(tmp_path / "analysis.sqlite3")
    try:
        report = DetectionHealth().summary()
        store.set_state("detection_health", report)
        archive = create_debug_package(tmp_path, [], {}, {}, {"diagnostics": {}}, store)
        with zipfile.ZipFile(archive) as zf:
            assert json.loads(zf.read("debug/detection_health.json")) == report
    finally:
        store.connection.close()


def test_trackless_person_warning():
    health = DetectionHealth()
    person = Box(0, 0, 10, 20, .9, 0, None)
    for i in range(10):
        health.observe(i*.1, [person], .15)
    report = health.summary()
    assert report["person_frame_fraction"] == 1.
    assert report["tracked_person_frames"] == 0
    assert "tracking ID" in report["warning"]


def test_health_in_keeper_html(tmp_path):
    from goalkeeper_highlights.reporting import write_reports
    health = DetectionHealth()
    health.observe(0., [], .15)
    report = health.summary()
    write_reports(tmp_path, [], {}, {"detection_health": report,
                                   "identity_health": {"confirmed_fraction": 0., "reasons": {"clothing_visible_mismatch": 1}}})
    page = (tmp_path / "analysis/goalkeeper_detection.html").read_text(encoding="utf-8")
    assert "Erkennungsabdeckung" in page
    assert "Critically low person" in page
    assert "clothing_visible_mismatch: 1" in page
