from goalkeeper_highlights.identity_health import summarize_identity_health


def counters(frames=100, confirmed=80, balls=10, eligible=5):
    return {"frames": frames, "confirmed_frames": confirmed,
            "ball_frames": balls, "event_ball_frames": eligible, "reasons": {}}


def test_healthy_identity():
    assert not summarize_identity_health(counters())["warning"]


def test_critical_identity_coverage():
    health = summarize_identity_health(counters(26340, 1))
    assert health["confirmed_fraction"] == 1 / 26340
    assert "critically low" in health["warning"]


def test_no_event_ball():
    assert "event gate" in summarize_identity_health(counters(100, 80, 10, 0))["warning"]


def test_empty_analysis():
    assert "No frames" in summarize_identity_health(counters(0, 0, 0, 0))["warning"]


def test_configurable_threshold():
    assert not summarize_identity_health(counters(100, 4), .03)["warning"]
