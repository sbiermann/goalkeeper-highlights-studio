"""Model-free regression tests; no match-specific times, labels or weights."""
import json
from pathlib import Path

import pytest

from goalkeeper_highlights.math_review import (
    MotionRules, evaluate, math_review, stitch_fragments, _qwen_comparison,
)
from goalkeeper_highlights.models import Candidate
from goalkeeper_highlights.qwen_ball_evidence import BallObservation, build_tracks
from goalkeeper_highlights.store import AnalysisStore


KEEPER = (100.,100.,140.,200.)


def obs(t, x, y=190., keeper=KEEPER, other=()):
    return BallObservation(t,(x-3,y-3,x+3,y+3),.8,keeper,other_people=other)


def series(xs, y=190., other=()):
    return [obs(round(i*.04,3),x,y,other=other) for i,x in enumerate(xs)]


def review(values):
    return evaluate(values,[v.timestamp for v in values],0.,values[-1].timestamp+.04)


def test_control_release_chain_without_qwen():
    values = series([30,42,54,66,78,87,94,100,105,107,108,109,108,107,104,96,87,78,66,54,42,30])
    result = review(values)
    assert result["status"]=="motion_supported"
    assert result["actions"][0]["kind"]=="receive_and_distribute"
    assert result["actions"][0]["phases"]==["arrival","control","release"]
    assert result["actions"][0]["category"]=="C"


def test_incoming_control_no_release_not_distribution():
    values = series([30,42,54,66,78,87,94,100,105,107,108,109,108,107,106],y=150)
    result = review(values)
    assert result["actions"][0]["kind"]=="keeper_control"
    assert result["actions"][0]["category"] is None
    assert not result["actions"][0]["outgoing"]


def test_sole_shoe_and_static_object_do_not_certify_contact():
    result = review(series([120]*30))
    assert result["status"]=="unknown"
    assert result["actions"]==[]
    assert result["foot_ambiguous_observations"]==30
    assert review(series([120]*30,y=150))["status"]=="unknown"


def test_competing_player_does_not_get_credited_to_keeper():
    values = series([30,42,54,66,78,87,94,100,105,107,108,109,108,107,104,96,87,78,66,54,42,30],
                    other=((82.,105.,119.,202.),))
    assert review(values)["actions"]==[]


def test_missing_detections_is_unknown_not_negative():
    result = evaluate([], [i*.04 for i in range(50)], 0.,2.)
    assert result["status"]=="unknown"
    assert result["context_status"]=="not_evaluated"
    assert result["usable_coverage"]==0


def test_sustained_far_ball_is_only_negative_contact_evidence():
    values = series([300+i*2 for i in range(50)])
    result = review(values)
    assert result["status"]=="observed_no_contact"
    assert result["context_status"]=="not_evaluated"
    result = evaluate(values,[i*.04 for i in range(250)],0.,10.)
    assert result["status"]=="unknown"


def test_fragments_stitched_only_if_both_velocities_agree_and_unique():
    left = [obs(0.,20.),obs(.04,22.),obs(.08,24.)]
    right = [obs(.40,40.),obs(.44,42.),obs(.48,44.)]
    tracks = build_tracks(left+right)
    out,links = stitch_fragments(tracks,MotionRules())
    assert len(out)==1 and len(links)==1
    assert [x.timestamp for x in out[0]]==[x.timestamp for x in left+right]
    bad = [obs(.40,40.), obs(.44,38.),obs(.48,36.)]
    out,links = stitch_fragments(build_tracks(left+bad),MotionRules())
    assert len(out)==2 and not links
    # More than one plausible successor: retain ambiguity.
    alternative = [obs(.40,42.),obs(.44,44.),obs(.48,46.)]
    out,links = stitch_fragments([left,right,alternative],MotionRules())
    assert len(out)==3 and not links


def test_far_ball_with_competing_track_withholds_negative():
    values = series([300+i*2 for i in range(50)])
    values += series([30+i*2 for i in range(50)])
    result = evaluate(values,[i*.04 for i in range(50)],0.,2.)
    assert result["status"]=="unknown"
    assert result["competing_frames"]>0


def test_qwen_windows_must_match_source_and_snapshot():
    report = {"selections":[{"selection":1,"candidate":2,"start":1.,"end":2.}],
              "windows":[{"selection":1,"candidate":2,"source":"video.mp4","start":1.,"end":2.,
                          "variant":"baseline","decision":{"status":"none"}}]}
    assert _qwen_comparison(report,2,1.,2.,"video.mp4")["baseline"]["counts"]=={"none":1}
    with pytest.raises(ValueError):
        _qwen_comparison(report,2,1.,3.,"video.mp4")
    with pytest.raises(ValueError):
        _qwen_comparison(report,2,1.,2.,"different.mp4")


def test_read_only_offline_review_and_source_bounds(tmp_path: Path):
    path = tmp_path/"analysis.sqlite3"
    store = AnalysisStore(path)
    c = Candidate(.5,2.5,1.5,.1,1,accepted=True,category="catch_or_control",action_start=.5,action_end=2.5)
    store.set_state("preclassification_candidates",[c.as_dict()])
    store.set_state("detection_complete",True)
    store.close()
    manifest = {"total_duration_seconds":4., "files":[
        {"name":"a.mp4","path":"a.mp4","global_start_seconds":0.,"global_end_seconds":2.},
        {"name":"b.mp4","path":"b.mp4","global_start_seconds":2.,"global_end_seconds":4.}]}
    (tmp_path/"source_manifest.json").write_text(json.dumps(manifest))
    before = path.read_bytes()
    report = math_review(tmp_path,full_timeline=True)
    assert report["scenes"][0]["end"]==2.
    assert report["scenes"][0]["heuristic"]["accepted"]
    assert report["scenes"][0]["math"]["status"]=="unknown"
    assert len(report["timeline"])==2
    assert path.read_bytes()==before
    assert Path(report["report"]).is_file()
    with pytest.raises(ValueError):
        math_review(tmp_path,indices=[2])


def test_cli_subcommand_not_legacy():
    from goalkeeper_highlights.cli import _legacy_args, parser
    argv = ["math-review","cache","--indices","1","2","--full-timeline"]
    assert _legacy_args(argv)==argv
    args = parser().parse_args(argv)
    assert args.indices==[1,2] and args.full_timeline


def test_native_scan_failure_retains_cached_report(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from goalkeeper_highlights import sources, vlm_ball_search
    store = AnalysisStore(tmp_path/"analysis.sqlite3")
    store.set_state("preclassification_candidates",[Candidate(0.,2.,1.,.1,1).as_dict()])
    store.set_state("detection_complete",True)
    store.close()
    manifest = {"total_duration_seconds":2., "files":[
        {"name":"a.mp4","path":"a.mp4","global_start_seconds":0.,"global_end_seconds":2.}]}
    (tmp_path/"source_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sources,"prepare_source_timeline",lambda *a,**k:SimpleNamespace(as_dict=lambda:manifest))
    def fail(*a,**k):
        raise RuntimeError("decoder unavailable")
    monkeypatch.setattr(vlm_ball_search,"native_search",fail)
    report = math_review(tmp_path,source=tmp_path)
    assert report["status"]=="completed_with_errors"
    assert report["scenes"][0]["math"]["status"]=="unknown"
    assert report["scenes"][0]["native_search"]["status"]=="failed"
    assert Path(report["report"]).is_file()
