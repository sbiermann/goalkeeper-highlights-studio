"""Conservative, source-local evidence from cached detections; never changes YOLO data."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

Box = tuple[float, float, float, float]
# Same association policy at planning, sampling and decoded-frame validation.
OBSERVATION_TOLERANCE = .025
CLOSE_GAP = .18


@dataclass(slots=True)
class BallObservation:
    timestamp: float
    box: Box
    confidence: float
    keeper: Box | None
    track: int = -1
    flags: list[str] = field(default_factory=list)
    other_people: tuple[Box, ...] = ()

    @property
    def center(self) -> tuple[float, float]:
        a,b,c,d = self.box
        return (a+c)/2, (b+d)/2

    @property
    def diameter(self) -> float:
        a,b,c,d = self.box
        return max(c-a,d-b)

    @property
    def keeper_height(self) -> float:
        return max(1., self.keeper[3]-self.keeper[1]) if self.keeper else max(50., self.diameter*8)

    @property
    def foot(self) -> bool:
        if self.keeper is None:
            return False
        x,y = self.center
        a,b,c,d = self.keeper
        h = self.keeper_height
        return a-.12*h <= x <= c+.12*h and d-.18*h <= y <= d+.12*h

    @property
    def gap(self) -> float | None:
        if self.keeper is None:
            return None
        x,y = self.center
        a,b,c,d = self.keeper
        return math.hypot(max(a-x,0.,x-c), max(b-y,0.,y-d))/self.keeper_height


    @property
    def closest_field_player(self) -> tuple[Box | None,float]:
        x,y=self.center
        candidates=[(math.hypot(max(a-x,0.,x-c),max(b-y,0.,y-d))/max(1.,d-b),(a,b,c,d))
                    for a,b,c,d in self.other_people]
        if not candidates:
            return None,math.inf
        gap,box=min(candidates)
        return box,gap

    @property
    def actor(self) -> str:
        """Geometric corroboration only, never proof of a player's touch."""
        if self.keeper is None:
            return "unknown"
        _,nearest=self.closest_field_player
        if nearest<=.12 and nearest+.08<self.gap:
            return "field_player"
        if self.gap<=CLOSE_GAP and nearest<=CLOSE_GAP:
            return "ambiguous"
        if self.gap<=CLOSE_GAP:
            return "keeper"
        return "away" if self.gap>.25 else "unknown"


def people_at(store: Any, timestamp: float) -> tuple[Box | None, tuple[Box,...]]:
    """Read confirmed keeper and other persons from the same cached frame."""
    row=store.connection.execute(
        """SELECT f.frame_index,f.keeper_track_id,f.keeper_identity_status,f.timestamp FROM detections d
           JOIN frames f ON d.frame_index=f.frame_index
           WHERE d.class_id=0 AND d.timestamp BETWEEN ? AND ?
           ORDER BY ABS(f.timestamp-?) LIMIT 1""",
        (timestamp-OBSERVATION_TOLERANCE,timestamp+OBSERVATION_TOLERANCE,timestamp)).fetchone()
    review = getattr(store, "review_identity", None)
    if row is None or (review is not None and row[3] != timestamp):
        return None,()
    decision = review.get(row[3]) if review is not None else None
    track = decision.track if decision else row[1] if row[2] in ("confirmed","legacy") else None
    if track is None:
        return None,()
    keeper=None;others=[]
    for person in store.connection.execute(
        "SELECT track_id,x1,y1,x2,y2 FROM detections WHERE frame_index=? AND class_id=0 ORDER BY confidence DESC,id",
        (row[0],)):
        box=tuple(map(float,person[1:]))
        if not valid_box(box):
            continue
        if person[0]==track:
            if keeper is None:
                keeper=box
        else:
            others.append(box)
    # Duplicate person predictions must not create artificial actor ambiguity.
    def duplicate(box: Box) -> bool:
        if keeper is None:
            return False
        a,b,c,d=box;x,y,z,w=keeper
        overlap=max(0.,min(c,z)-max(a,x))*max(0.,min(d,w)-max(b,y))
        return overlap/max(1.,(c-a)*(d-b)+(z-x)*(w-y)-overlap)>.7
    return keeper,tuple(box for box in others if not duplicate(box))


def valid_box(box: Box) -> bool:
    return all(map(math.isfinite, box)) and box[2]>box[0] and box[3]>box[1]


def cached_observations(store: Any, start: float, end: float, confidence: float) -> list[BallObservation]:
    """Get every ball hypothesis, not only the highest-confidence box in a frame."""
    people={}
    values = []
    for row in store.connection.execute(
        """SELECT f.frame_index,f.timestamp,d.x1,d.y1,d.x2,d.y2,d.confidence
           FROM frames f JOIN detections d ON d.frame_index=f.frame_index AND d.class_id=32
           WHERE f.timestamp>=? AND f.timestamp<? AND d.confidence>=?
           ORDER BY f.timestamp,d.confidence DESC,d.id""", (start,end,confidence)):
        box = tuple(map(float,row[2:6]))
        if valid_box(box):
            if row[0] not in people:
                people[row[0]]=people_at(store,float(row[1]))
            keeper,others=people[row[0]]
            values.append(BallObservation(float(row[1]),box,float(row[6]),keeper,other_people=others))
    return values


def displacement(a: BallObservation, b: BallObservation) -> float:
    return math.dist(a.center,b.center)


def link_distance(a: BallObservation, b: BallObservation) -> float | None:
    dt = b.timestamp-a.timestamp
    if not 0 < dt <= .24:
        return None
    # Generous perspective-aware upper bound, not a physical speed estimate.
    limit = max(12., 3*max(a.diameter,b.diameter), 8*max(a.keeper_height,b.keeper_height)*dt)
    ratio = max(a.diameter,b.diameter)/max(1.,min(a.diameter,b.diameter))
    distance = displacement(a,b)
    if distance > limit or ratio > 3.:
        return None
    return distance/limit + .15*abs(math.log(ratio))


def predicted_link(track: list[BallObservation], item: BallObservation) -> float | None:
    base=link_distance(track[-1],item)
    if base is None or len(track)<2:
        return base
    a,b=track[-2:]
    dt=b.timestamp-a.timestamp
    if not 0<dt<=.24:
        return base
    ahead=item.timestamp-b.timestamp
    px=b.center[0]+(b.center[0]-a.center[0])*ahead/dt
    py=b.center[1]+(b.center[1]-a.center[1])*ahead/dt
    residual=math.dist((px,py),item.center)
    scale=max(10.,2*max(b.diameter,item.diameter),b.keeper_height*5*ahead)
    # A contact can reverse direction. Use velocity as a soft cost rather than
    # rejecting real deflections; large jumps still fail link_distance.
    return .55*base+.45*min(3.,residual/scale)


def build_tracks(observations: list[BallObservation]) -> list[list[BallObservation]]:
    """One-to-one links within short gaps. Never bridge a large jump or a source cut."""
    tracks: list[list[BallObservation]] = []
    active: list[int] = []
    groups: dict[float,list[BallObservation]] = {}
    for item in sorted(observations,key=lambda item:(item.timestamp,-item.confidence)):
        item.track=-1
        item.flags.clear()
        groups.setdefault(item.timestamp,[]).append(item)
    for timestamp, items in groups.items():
        active = [i for i in active if timestamp-tracks[i][-1].timestamp <= .24]
        pairs = []
        for i in active:
            for j,item in enumerate(items):
                cost = predicted_link(tracks[i],item)
                if cost is not None:
                    pairs.append((cost,i,j))
        used_tracks,used_items = set(),set()
        # Avoid switching to the highest confidence alternative if a spatially
        # much more coherent hypothesis exists.
        for _,i,j in sorted(pairs):
            if i in used_tracks or j in used_items:
                continue
            tracks[i].append(items[j]);items[j].track=i
            used_tracks.add(i);used_items.add(j)
        for j,item in enumerate(items):
            if j in used_items:
                continue
            if active and not any(pair[2]==j for pair in pairs):
                item.flags.append("discontinuous_from_active_tracks")
            item.track=len(tracks);active.append(item.track);tracks.append([item])
    for track in tracks:
        if len(track)<3 or track[-1].timestamp-track[0].timestamp<.075:
            for item in track:
                item.flags.append("insufficient_temporal_support")
        # A shoe and a genuinely trapped ball may look identical. Preserve the
        # observation, but withhold evidence until off-foot trajectory supports it.
        if all(item.foot for item in track):
            for item in track:
                item.flags.append("foot_only_ambiguous")
        elif len(track)>=3:
            off=[item for item in track if not item.foot and item.keeper is not None]
            path=max(displacement(track[0],item) for item in track)
            if path < max(3.,.5*max(item.diameter for item in track)) and any(item.foot for item in track):
                for item in track:
                    item.flags.append("foot_static_ambiguous")
            # A stationary object is not proof of ball control. Keep static
            # segments only if the trajectory also shows meaningful motion.
            if track[-1].timestamp-track[0].timestamp>=.3 and path<max(3.,.35*max(item.diameter for item in track)):
                for item in track:
                    item.flags.append("stationary_object_ambiguous")
            # A large unobserved jump followed by static pixels near a keeper
            # is not a continuous arrival. This often links a moving ball to
            # a shoe/net object; do not certify the stationary suffix.
            for i,(previous,current) in enumerate(zip(track,track[1:]),1):
                if current.timestamp-previous.timestamp<=.08 or displacement(previous,current)<=max(
                        3*current.diameter,.45*current.keeper_height):
                    continue
                suffix=[x for x in track[i:] if x.timestamp-current.timestamp<=.28]
                if (len(suffix)>=3 and current.gap is not None and current.gap<=.18
                        and max(displacement(current,x) for x in suffix)<max(3.,.35*current.diameter)):
                    for x in track[i:]:
                        if displacement(current,x)>max(4.,.6*current.diameter):
                            break
                        x.flags.append("unverified_stationary_after_jump")
            if not off and any(item.foot for item in track):
                for item in track:
                    item.flags.append("foot_only_ambiguous")
    return tracks


def supported(item: BallObservation) -> bool:
    return not any(flag in item.flags for flag in (
        "insufficient_temporal_support","foot_only_ambiguous","foot_static_ambiguous","stationary_object_ambiguous","unverified_stationary_after_jump"))


def observation_at(tracks: list[list[BallObservation]], timestamp: float, tolerance: float=OBSERVATION_TOLERANCE) -> tuple[BallObservation | None,str]:
    nearest = [min(track,key=lambda item:abs(item.timestamp-timestamp)) for track in tracks]
    possible = [item for item in nearest if abs(item.timestamp-timestamp)<=tolerance and supported(item)]
    if not possible:
        return None,"no_supported_observation"
    nearest_delta=min(abs(item.timestamp-timestamp) for item in possible)
    # Do not let a conflicting detection in an adjacent video frame invalidate
    # an exact same-frame observation.
    possible=[item for item in possible if abs(item.timestamp-timestamp)<=nearest_delta+.005]
    def support_score(item: BallObservation) -> float:
        track=tracks[item.track]
        before=[x for x in track if 0<item.timestamp-x.timestamp<=.28]
        after=[x for x in track if 0<x.timestamp-item.timestamp<=.28]
        return (.25*bool(before)+.25*bool(after)+.025*min(8,len(before)+len(after))
                +.10*item.confidence)
    possible.sort(key=lambda i:(-support_score(i),abs(i.timestamp-timestamp),-i.confidence))
    best=possible[0]
    for item in possible[1:]:
        if displacement(item,best)>max(best.diameter,item.diameter) and support_score(best)-support_score(item)<.28:
            return None,"competing_hypotheses"
    return best,"supported_hypothesis"


def choose_contact(tracks: list[list[BallObservation]], trigger: float, start: float,end: float) -> tuple[float,str]:
    """Favor credible close approach/departure, not a persistent shoe box."""
    options=[]
    for track in tracks:
        for item in track:
            if not start<=item.timestamp<end or not supported(item) or item.gap is None or item.gap>.45 or item.actor in ("field_player","ambiguous"):
                continue
            unique,_=observation_at(tracks,item.timestamp,tolerance=OBSERVATION_TOLERANCE)
            if unique is not item:
                continue
            nearby=[other for other in track if 0<abs(other.timestamp-item.timestamp)<=.45 and other.gap is not None
                    and start<=other.timestamp<end]
            before=[other for other in nearby if other.timestamp<item.timestamp]
            after=[other for other in nearby if other.timestamp>item.timestamp]
            variation=max((abs(other.gap-item.gap) for other in nearby),default=0.)
            movement=max((displacement(other,item)/item.keeper_height for other in nearby),default=0.)
            if variation<.04 and movement<.08:
                continue
            # Closest plausible contact first, not the earliest high-speed
            # approach. Prefer a local minimum with temporal evidence on both
            # sides; trigger proximity only resolves otherwise similar options.
            bracketed=bool(before and after)
            approach=max((other.gap-item.gap for other in before),default=0.)
            departure=max((other.gap-item.gap for other in after),default=0.)
            score=(.25*bracketed - 2*item.gap + .35*min(.5,max(approach,0.))
                   + .25*min(.5,max(departure,0.)) + .15*min(movement,.6)
                   - .012*abs(item.timestamp-trigger))
            options.append((item.gap<=.18,score,-abs(item.timestamp-trigger),item.timestamp))
    if not options:
        return min(max(trigger,start),math.nextafter(end,-math.inf)),"heuristic_trigger_unverified"
    close,_,_,center=max(options)
    return center,"supported_near_keeper_motion" if close else "approach_only_unverified"


def trajectory_timestamps(tracks: list[list[BallObservation]], center: float, start: float,
                          end: float, count: int, fallback: list[float]) -> list[float]:
    """Reserve before/contact/after samples on one unambiguous trajectory.

    Fill missing phases with chronological context without manufacturing a
    track. The decoder still checks alignment and unique frame identity.
    """
    anchor,_=observation_at(tracks,center)
    if anchor is None:
        return fallback
    eligible=[]
    for item in tracks[anchor.track]:
        if not start<=item.timestamp<end or abs(item.timestamp-center)>.95:
            continue
        observed,_=observation_at(tracks,item.timestamp,tolerance=OBSERVATION_TOLERANCE)
        if observed is item:
            eligible.append(item.timestamp)
    selected={anchor.timestamp} if anchor.timestamp in eligible else set()
    for offset in (-.12,.12,-.28,.28,-.55,.55,-.9,.9):
        if len(selected)>=count:
            break
        side=[t for t in eligible if t not in selected and (t-center)*offset>0]
        if side:
            selected.add(min(side,key=lambda t:abs(t-center-offset)))
    for t in sorted(fallback,key=lambda t:abs(t-center)):
        if len(selected)>=count:
            break
        if start<=t<end and all(abs(t-other)>=.035 for other in selected):
            selected.add(t)
    return sorted(selected)


def contact_coverage(tracks: list[list[BallObservation]], center: float) -> dict[str,Any]:
    anchor,reason=observation_at(tracks,center)
    if anchor is None:
        return {"adequate":False,"reason":reason,"before":0,"after":0}
    samples=[item for item in tracks[anchor.track] if abs(item.timestamp-center)<=.95
             and observation_at(tracks,item.timestamp,tolerance=OBSERVATION_TOLERANCE)[0] is item]
    before=sum(item.timestamp<center for item in samples)
    after=sum(item.timestamp>center for item in samples)
    near=any(item.gap is not None and item.gap<=.18 and abs(item.timestamp-center)<=.15 for item in samples)
    adequate=near and before>=2 and after>=2
    return {"adequate":adequate,"reason":"bracketed_close_trajectory" if adequate else "insufficient_contact_coverage",
            "before":before,"after":after,"track":anchor.track,"near_keeper":near}


def track_report(tracks: list[list[BallObservation]]) -> dict[str,Any]:
    rows=[]
    for track in tracks:
        rows.append({"track":track[0].track,"start":track[0].timestamp,"end":track[-1].timestamp,
                     "observations":[{"timestamp":item.timestamp,"box":item.box,"keeper":item.keeper,
                                      "confidence":item.confidence,"gap":item.gap,"flags":item.flags,"actor":item.actor,
                                      "supported":supported(item)} for item in track]})
    return {"tracks":rows,"observations":sum(len(t) for t in tracks),
            "supported_observations":sum(supported(item) for t in tracks for item in t),
            "foot_ambiguous":sum(any(flag.startswith("foot_") for flag in item.flags) for t in tracks for item in t),
            "unlinked_jumps":sum("discontinuous_from_active_tracks" in item.flags for t in tracks for item in t)}
