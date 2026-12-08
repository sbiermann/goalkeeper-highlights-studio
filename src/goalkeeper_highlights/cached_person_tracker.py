from dataclasses import replace
import math

from .keeper_appearance import _appearance_histogram, _hist_similarity


class CachedPersonTracker:
    """Source-local association independent of cached tracker IDs."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def reset(self):
        self.tracks.clear()

    def update(self, frame, boxes, timestamp):
        self.tracks = {k: v for k, v in self.tracks.items()
                       if 0 <= timestamp-v[0] <= .75}
        people = [(i, b, _appearance_histogram(frame, b))
                  for i, b in enumerate(boxes) if b.class_id == 0]
        edges = []
        for i, box, hist in people:
            for tid, (t, old, profile, velocity) in self.tracks.items():
                dt = timestamp-t
                predicted = (old.center[0]+velocity[0]*dt, old.center[1]+velocity[1]*dt)
                distance = math.dist(box.center, predicted)/max(1., old.diagonal, box.diagonal)
                similarity = _hist_similarity(profile, hist)
                if distance <= .65+2*dt and similarity >= .5:
                    edges.append((distance+.7*(1-similarity), i, tid))
        assigned, used = {}, set()
        for cost, i, tid in sorted(edges):
            if i in assigned or tid in used:
                continue
            # Ambiguous associations start new tracks instead of guessing.
            if any(other <= cost+.08 and (j == i or k == tid)
                   and (j, k) != (i, tid) for other, j, k in edges):
                continue
            assigned[i] = tid
            used.add(tid)
        result = list(boxes)
        for i, box, hist in people:
            tid = assigned.get(i)
            velocity = (0., 0.)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
            else:
                t, old, _, prior = self.tracks[tid]
                dt = timestamp-t
                if dt > 0:
                    velocity = tuple(.5*p+.5*(a-b)/dt for p,a,b in zip(prior,box.center,old.center))
            result[i] = replace(box, track_id=tid)
            self.tracks[tid] = (timestamp, result[i], hist, velocity)
        return result
