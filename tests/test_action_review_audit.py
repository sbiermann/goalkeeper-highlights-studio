from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.diagnostics import build_action_audit


def test_audit_flags_without_mutating_candidate():
    c = Candidate(0.,5.,6.,.1,1,action_start=2.,action_end=8.)
    c.score_breakdown["visual_validation_errors"] = ["invalid_frame_references"]
    audit = build_action_audit([c])
    assert audit["flag_counts"]["invalid_export_window"] == 1
    assert audit["flag_counts"]["action_outside_export"] == 1
    assert audit["flag_counts"]["invalid_visual_evidence"] == 1
    assert c.end == 5.
