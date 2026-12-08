from __future__ import annotations

import math
from .models import Box, Candidate


class DefensiveCornerDetector:
    """Propose restarts from calibrated image regions, independently of contact.

    Regions are normalized camera coordinates. Without calibration, abstain.
    A proposal requires visual confirmation; geometry alone cannot establish
    the restart type or which team last touched the ball.
    """

    def __init__(self, cfg: dict, width: int, height: int, duration: float):
        self.cfg = cfg
        self.width, self.height, self.duration = width, height, duration
        self.stationary = None
        self.last_proposal = -math.inf

    def update(self, timestamp: float, keeper: Box | None, balls: list[Box],
               identity_confidence: float) -> list[Candidate]:
        regions = self.cfg.get("defending_corner_regions", [])
        goal = self.cfg.get("defended_goal_region")
        if not regions or not goal or keeper is None or identity_confidence < .6 or len(balls) != 1:
            self.stationary = None
            return []
        def inside(point, rect):
            x, y = point[0]/self.width, point[1]/self.height
            return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]
        if not inside(keeper.center, goal):
            self.stationary = None
            return []
        ball = balls[0]
        if ball.confidence < float(self.cfg.get("minimum_ball_confidence", .25)):
            return []
        point = ball.center
        in_corner = any(inside(point, rect) for rect in regions)
        if self.stationary is None:
            if in_corner:
                self.stationary = (timestamp, timestamp, point)
            return []
        start, last, origin = self.stationary
        if timestamp-last > float(self.cfg.get("maximum_gap_seconds", .5)):
            self.stationary = (timestamp, timestamp, point) if in_corner else None
            return []
        distance = math.hypot(point[0]-origin[0], point[1]-origin[1])/math.hypot(self.width,self.height)
        if distance <= float(self.cfg.get("stationary_radius", .015)) and in_corner:
            self.stationary = (start, timestamp, origin)
            return []
        self.stationary = None
        if last-start < float(self.cfg.get("minimum_stationary_seconds", .8)) or distance < .025:
            return []
        target = keeper.center
        if math.dist(point,target) >= math.dist(origin,target):
            return []
        if timestamp-self.last_proposal < 15:
            return []
        self.last_proposal = timestamp
        return [Candidate(start=max(0.,start-3), end=min(self.duration,timestamp+12),
                          trigger_time=timestamp, min_normalized_distance=math.dist(point,target)/keeper.diagonal,
                          keeper_track_id=keeper.track_id, accepted=False,
                          category="defending_corner_proposal", identity_confidence=identity_confidence,
                          ball_confidence=ball.confidence, event_score=.5, action_start=start,
                          action_end=timestamp, rejection_reason="corner_requires_visual_confirmation",
                          score_breakdown={"defensive_corner_geometry":1.0})]
