"""Conservative, source-local evidence from cached detections; never changes YOLO data."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

Box = tuple[float, float, float, float]


@dataclass(slots=True)
class BallObservation:
    timestamp: float
    box: Box
    confidence: float
    keeper: Box | None
    track: int = -1
    flags: list[str] = field(default_factory=list)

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


def valid_box(box: Box) -> bool:
    return all(map(math.isfinite, box)) and box[2]>box[0] and box[3]>box[1]


def cached_observations(store: Any, start: float, end: float, confidence: float) -> list[BallObservation]:
    """Get every ball hypothesis, not only the highest-confidence box in a frame."""
    keepers = {}
    for row in store.connection.execute(
        """SELECT f.frame_index, d.x1,d.y1,d.x2,d.y2 FROM frames f
           JOIN detections d ON d.frame_index=f.frame_index AND d.class_id=0 AND d.track_id=f.keeper_track_id
           WHERE f.timestamp>=? AND f.timestamp<? AND f.keeper_identity_status IN ('confirmed','legacy')
           ORDER BY d.confidence DESC, d.id""", (start,end)):
        box = tuple(map(float,row[1:]))
        if valid_box(box):
            keepers.setdefault(row[0],box)
    values = []
    for row in store.connection.execute(
        """SELECT f.frame_index,f.timestamp,d.x1,d.y1,d.x2,d.y2,d.confidence
           FROM frames f JOIN detections d ON d.frame_index=f.frame_index AND d.class_id=32
           WHERE f.timestamp>=? AND f.timestamp<? AND d.confidence>=?
           ORDER BY f.timestamp,d.confidence DESC,d.id""", (start,end,confidence)):
        box = tuple(map(float,row[2:6]))
        if valid_box(box):
            values.append(BallObservation(float(row[1]),box,float(row[6]),keepers.get(row[0])))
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
                cost = link_distance(tracks[i][-1],item)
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
            # Off-foot motion must exceed the apparent size of the object.
            path=max(displacement(track[0],item) for item in track)
            if path < max(3.,.5*max(item.diameter for item in track)) and any(item.foot for item in track):
                for item in track:
                    item.flags.append("foot_static_ambiguous")
    return tracks


def supported(item: BallObservation) -> bool:
    return not any(flag in item.flags for flag in (
        "insufficient_temporal_support","foot_only_ambiguous","foot_static_ambiguous"))


def observation_at(tracks: list[list[BallObservation]], timestamp: float, tolerance: float=.075) -> tuple[BallObservation | None,str]:
    nearest = [min(track,key=lambda item:abs(item.timestamp-timestamp)) for track in tracks]
    possible = [item for item in nearest if abs(item.timestamp-timestamp)<=tolerance and supported(item)]
    if not possible:
        return None,"no_supported_observation"
    possible.sort(key=lambda i:(abs(i.timestamp-timestamp),-i.confidence))
    # Two distinct viable balls at the same time are ambiguous. Do not select
    # based on proximity to keeper, which would reinforce a false shoe detection.
    best=possible[0]
    if any(abs(item.timestamp-best.timestamp)<=.04 and displacement(item,best)>max(best.diameter,item.diameter)
           for item in possible[1:]):
        return None,"competing_hypotheses"
    return best,"supported_hypothesis"


def choose_contact(tracks: list[list[BallObservation]], trigger: float, start: float,end: float) -> tuple[float,str]:
    """Favor credible close approach/departure, not a persistent shoe box."""
    options=[]
    for track in tracks:
        for i,item in enumerate(track):
            if not start<=item.timestamp<end or not supported(item) or item.gap is None or item.gap>.45:
                continue
            nearby=[other for other in track if 0<abs(other.timestamp-item.timestamp)<=.35 and other.gap is not None]
            variation=max((abs(other.gap-item.gap) for other in nearby),default=0.)
            movement=max((displacement(other,item)/item.keeper_height for other in nearby),default=0.)
            if variation<.04 and movement<.08:
                continue
            score=2*min(variation,.65)+min(movement,.6)-item.gap-.025*abs(item.timestamp-trigger)
            options.append((score,-abs(item.timestamp-trigger),item.timestamp))
    if not options:
        return min(max(trigger,start),math.nextafter(end,-math.inf)),"heuristic_trigger_unverified"
    return max(options)[2],"supported_near_keeper_motion"


def track_report(tracks: list[list[BallObservation]]) -> dict[str,Any]:
    rows=[]
    for track in tracks:
        rows.append({"track":track[0].track,"start":track[0].timestamp,"end":track[-1].timestamp,
                     "observations":[{"timestamp":item.timestamp,"box":item.box,"keeper":item.keeper,
                                      "confidence":item.confidence,"gap":item.gap,"flags":item.flags,
                                      "supported":supported(item)} for item in track]})
    return {"tracks":rows,"observations":sum(len(t) for t in tracks),
            "supported_observations":sum(supported(item) for t in tracks for item in t),
            "foot_ambiguous":sum(any(flag.startswith("foot_") for flag in item.flags) for t in tracks for item in t),
            "unlinked_jumps":sum("discontinuous_from_active_tracks" in item.flags for t in tracks for item in t)}
