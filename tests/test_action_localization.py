from types import SimpleNamespace
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.action_localization import ActionEvidence, Signal, localize_recovery, plan_action_clips


def evidence(times):
    e = ActionEvidence([], {})
    e.signals = [Signal(t,.1,.3,.5,.9) for t in times]
    e.times = times
    return e


def test_recovery_trigger_is_contact_not_search_start():
    c = Candidate(0.,30.,5.,.1,1,recovery_candidate=True,action_start=5.,action_end=20.)
    localize_recovery(c,evidence([14.,14.2,14.4]),0.,100.)
    assert c.trigger_time == 14.
    assert c.action_start == 14.
    assert c.action_end == 14.4


def test_clip_continuation_does_not_jump_to_unrelated_activity():
    c = Candidate(0.,40.,10.,.1,1,category="diving_save",action_start=9.,action_end=11.)
    plan_action_clips([c],evidence([11.2,11.4,15.,15.2]),SimpleNamespace(files=[]),100.,{})
    assert c.action_end == 11.4
    assert c.start == 4.
    assert c.end == 17.4


def test_unlocalized_recovery_is_not_compacted():
    c = Candidate(0.,40.,10.,.1,1,recovery_candidate=True)
    plan_action_clips([c],evidence([]),SimpleNamespace(files=[]),100.,{})
    assert (c.start,c.end)==(0.,40.)
