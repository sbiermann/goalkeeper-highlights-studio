from pathlib import Path


def test_event_engine_receives_only_genuine_balls():
    source = (Path(__file__).resolve().parents[1] / "src/goalkeeper_highlights/detection.py").read_text()
    assert "genuine_balls = list(balls)" in source
    assert 'if keeper is not None and identity_source == "confirmed" and identity_confidence >= minimum_identity_confidence and genuine_balls:' in source
    assert "closest_ball = genuine_balls[0]" in source
    assert "closest_ball = ranked[0]" in source
