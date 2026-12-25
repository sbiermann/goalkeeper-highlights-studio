import json
from types import SimpleNamespace
import pytest
from goalkeeper_highlights.football_review import decode_football, football_prompt, review_windows

@pytest.mark.parametrize("category", ["A","B","C","D"])
def test_category_without_detector_contact(category):
    rows = [{"timestamp": 10., "keeper_box": None}, {"timestamp": 11., "keeper_box": None}]
    raw = json.dumps({"status":"highlight","events":[{"category":category,"first_frame":1,"last_frame":2,"description":"Observed action"}]})
    result = decode_football(raw, rows, {})
    assert result["status"] == "highlight"
    assert result["events"][0]["end"] == 11.

@pytest.mark.parametrize("status", ["none","unknown"])
def test_negative_distinct(status):
    assert decode_football(json.dumps({"status":status,"events":[]}), [], {})["status"] == status

def test_invalid_frames():
    raw = '{"status":"highlight","events":[{"category":"A","first_frame":0,"last_frame":2,"description":"shot"}]}'
    assert decode_football(raw,[{},{}],{})["status"] == "unknown"

def test_truncated_generation():
    assert decode_football('{"status":"none","events":[]}',[],{"token_limit_reached":True})["status"] == "unknown"

def test_source_boundaries():
    manifest = SimpleNamespace(total_duration_seconds=40., files=[
        SimpleNamespace(global_start_seconds=0.,global_end_seconds=20.),
        SimpleNamespace(global_start_seconds=20.,global_end_seconds=40.)])
    assert [(a,b) for _,a,b in review_windows(manifest,5.,30.)] == [(5.,17.),(14.,20.),(20.,30.)]

def test_prompt():
    assert "NOT required" in football_prompt(24)
    assert all(f"{c}:" in football_prompt(24) for c in "ABCD")
