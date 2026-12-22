"""Source-local action hypotheses and ordered-chain audit, isolated from production."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .qwen_ball_evidence import BallObservation, choose_contact, observation_at, supported, CLOSE_GAP

MAX_EPISODES=8
MIN_PHASE_SEPARATION=1.25


@dataclass(frozen=True,slots=True)
class Episode:
    center: float
    reason: str
    track: int | None
    actor: str
    score: float


def distinct_episode(first: Episode, second: Episode) -> bool:
    # Contact by another actor, or arrival followed by release, may occur
    # within the same second. Do not suppress these distinct hypotheses.
    separate_actor=first.actor!=second.actor and "unknown" not in (first.actor,second.actor)
    separate_motion=first.reason!=second.reason and any(e.reason.startswith("control_") for e in (first,second))
    return abs(first.center-second.center)>=(.32 if separate_actor or separate_motion else MIN_PHASE_SEPARATION)


def action_episodes(tracks: list[list[BallObservation]], trigger: float, start: float,
                    end: float, *, max_episodes: int=MAX_EPISODES) -> list[Episode]:
    """Search the whole review window without consulting reference labels.

    Cluster near-keeper motion by continuous trajectory, retain distinct arrival
    and departure phases of sustained control, and retain separate field-player
    hypotheses. A hypothesis is not evidence of physical contact.
    """
    primary,reason=choose_contact(tracks,trigger,start,end)
    anchor,_=observation_at(tracks,primary)
    options=[]
    if anchor is not None and not reason.endswith("unverified"):
        options.append(Episode(primary,reason,anchor.track,anchor.actor,10.))
    for track in tracks:
        eligible=[x for x in track if start<=x.timestamp<end and supported(x)
                  and observation_at(tracks,x.timestamp)[0] is x and x.actor in ("keeper","field_player")]
        groups=[]
        for item in eligible:
            if not groups or item.timestamp-groups[-1][-1].timestamp>.45 or item.actor!=groups[-1][-1].actor:
                groups.append([item])
            else:
                groups[-1].append(item)
        for group in groups:
            if len(group)<2 and group[0].actor!="field_player":
                continue
            first,last=group[0],group[-1]
            context=[x for x in track if first.timestamp-.6<=x.timestamp<=last.timestamp+.6 and supported(x)]
            motion=max((math.dist(x.center,first.center)/first.keeper_height for x in context),default=0.)
            if motion<.10:
                continue
            score=min(2.,motion)+min(1.,len(group)/8)+(.3 if first.actor=="keeper" else 0.)
            # Sustained control has separate acquisition and release hypotheses;
            # otherwise select the strongest local proximity and motion.
            if first.actor=="keeper" and last.timestamp-first.timestamp>=.45:
                options.extend([Episode(first.timestamp,"control_arrival_hypothesis",first.track,"keeper",score),
                                Episode(last.timestamp,"control_release_hypothesis",last.track,"keeper",score)])
            else:
                if first.actor=="keeper":
                    center=min(group,key=lambda x:(x.gap,abs(x.timestamp-trigger))).timestamp
                else:
                    center=group[len(group)//2].timestamp
                options.append(Episode(center,"distinct_keeper_phase" if first.actor=="keeper" else "field_player_phase",
                                       first.track,first.actor,score))
    if not options:
        return [Episode(primary,reason,anchor.track if anchor else None,anchor.actor if anchor else "unknown",0.)]
    selected=[]
    ranked=sorted(options,key=lambda x:(-x.score,abs(x.center-trigger)))
    keepers=[x for x in options if x.actor=="keeper"]
    # Preserve distinct earlier/later keeper phases, rather than filling the
    # budget with multiple hypotheses surrounding the first event.
    extremes=([min(keepers,key=lambda x:x.center),max(keepers,key=lambda x:x.center)] if keepers else [])
    field=[x for x in ranked if x.actor=="field_player"]
    transitions=[x for x in ranked if x.reason.startswith("control_")]
    for item in [ranked[0],*field[:2],*extremes,*transitions,*ranked]:
        if all(distinct_episode(item,other) for other in selected):
            selected.append(item)
        if len(selected)>=max_episodes:
            break
    return sorted(selected,key=lambda x:x.center)


def actual_coverage(rows: list[dict[str,Any]]) -> dict[str,Any]:
    """Measure distinct decoded ball observations, not the pre-seek plan."""
    groups={}
    for row in rows:
        if row.get("decoder_aligned") and row.get("ball_track") is not None and row.get("ball_timestamp") is not None:
            groups.setdefault(row["ball_track"],{})[row["ball_timestamp"]]=row
    best=max(groups.values(),key=lambda g:(len(g),sum(r.get("actor")=="keeper" for r in g.values())),default={})
    same=list(best.values())
    before=sum(r["contact_offset"]<-.02 for r in same)
    after=sum(r["contact_offset"]>.02 for r in same)
    near=sum(r.get("normalized_gap") is not None and r["normalized_gap"]<=CLOSE_GAP and r.get("actor") not in ("field_player","ambiguous") for r in same)
    credible_away=len(same)>=3 and all(r.get("actor") in ("away","field_player") for r in same)
    adequate=(len(same)>=4 and before>=1 and after>=1 and near>=1) or credible_away
    return {"adequate":adequate,"supported":len(same),"before":before,"after":after,"near":near,
            "away_evidence":credible_away,"ambiguous":sum(r.get("ball_reason")=="competing_hypotheses" for r in rows)}


def coverage_rank(coverage: dict[str,Any]) -> tuple:
    return (coverage["adequate"],min(coverage["before"],coverage["after"]),coverage["near"],coverage["supported"],-coverage["ambiguous"])


def retry_centers(center: float,start: float,end: float,action_end: float,anchors: list[Episode]) -> list[tuple[float,float,float]]:
    """One local attempt then up to four wider source-local search windows."""
    result=[(center,1.2,1.5)]
    # Prefer distinct already detected phases; otherwise cover the remaining
    # action window using bounded distributed windows, including its later part.
    later=[x.center for x in anchors if abs(x.center-center)>1.5]
    later.sort(key=lambda t:abs(t-center),reverse=True)
    bounded_end=min(end,max(start,action_end)) if math.isfinite(action_end) and action_end>start else end
    for target in [*later,(center+bounded_end)/2,bounded_end-.5,(start+center)/2,start+.5,center]:
        target=max(start,min(math.nextafter(end,-math.inf),target))
        if all(abs(target-t)>=1.5 for t,_,_ in result) or (target==center and len(result)==1):
            result.append((target,1.2,3.0))
        if len(result)==5:
            break
    return result


def episode_decision(phases: list[dict[str,Any]]) -> dict[str,Any]:
    """Collect independently verified phases, retain unknowns and ordered actions.

    A field-player event is not a keeper highlight; no-contact in one phase is
    not sufficient to rule out contact in later phases.
    """
    def action_time(phase):
        times=phase.get("gated",{}).get("contact_times",[])
        return sorted(times)[len(times)//2] if times else phase["center"]
    ordered=sorted(phases,key=action_time)
    actions=[]
    for phase in ordered:
        verdict=phase.get("gated",{})
        if verdict.get("evidence")=="visible_contact":
            actions.append({"center":action_time(phase),"action":verdict["category"],"actor":"keeper"})
        elif verdict.get("evidence")=="visible_no_contact" and verdict.get("actor")=="field_player":
            actions.append({"center":action_time(phase),"action":"field_player_contact","actor":"field_player"})
    deduplicated=[]
    for action in actions:
        if deduplicated and action["actor"]==deduplicated[-1]["actor"] and action["action"]==deduplicated[-1]["action"] and action["center"]-deduplicated[-1]["center"]<.4:
            continue
        deduplicated.append(action)
    actions=deduplicated
    keeper=[x for x in actions if x["actor"]=="keeper"]
    if keeper:
        return {"evidence":"visible_contact","category":keeper[-1]["action"],"actions":actions,
                "status":"verified_keeper_phases"}
    if any(p.get("gated",{}).get("evidence")=="visible_corner" for p in ordered):
        return {"evidence":"visible_corner","category":"corner_kick","actions":actions,"status":"verified_corner_phase"}
    if ordered and all(p.get("gated",{}).get("evidence")=="visible_no_contact" for p in ordered):
        # Negative only for sampled phases, not a proof of absence across all
        # unsampled time. Explicitly document this limitation.
        return {"evidence":"visible_no_contact","category":"none","actions":actions,"status":"sampled_phases_no_contact"}
    return {"evidence":"unknown","category":"unknown","actions":actions,"status":"abstained"}
