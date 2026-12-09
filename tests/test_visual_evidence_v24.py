import pytest
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.classification import decode_visual_response, normalize_visual_evidence, review_timestamps, apply_visual_decision


@pytest.mark.parametrize("changes", [{"evidence_frames":[9]}, {"goalkeeper_contact":"true"}, {"confidence":float("nan")}, {"category":"none"}])
def test_invalid_contact(changes):
    data = dict(evidence="visible_contact", evidence_frames=[2], goalkeeper_contact=True, category="save", confidence=.9)
    data.update(changes)
    assert normalize_visual_evidence(data, 8)["evidence"] == "unknown"


def test_invalid_json_is_retryable():
    assert decode_visual_response("broken",8)["validation_errors"] == ["invalid_json"]


def test_action_boundaries_in_review():
    c = Candidate(0.,5.,10.,.1,1,action_start=8.,action_end=12.,review_start=0.,review_end=20.)
    assert {8.,10.,12.}.issubset(review_timestamps(c,8))


def test_weak_tracking_negative_evidence():
    c = Candidate(0.,10.,5.,.8,1,category="interaction")
    apply_visual_decision(c,dict(evidence="visible_no_contact",evidence_frames=[1,2],goalkeeper_contact=False,category="none",confidence=.9),{})
    assert not c.accepted
