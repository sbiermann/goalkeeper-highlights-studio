from __future__ import annotations

import math
import cv2
import numpy as np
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
        self.auto_regions = []
        self.auto_goal = None
        self.last_calibration = -math.inf
        self.previous_geometry = None

    def calibrate(self, timestamp, frame, keeper):
        """Conservative line-intersection proposals, requiring repeat observations."""
        if keeper is None or timestamp-self.last_calibration < 1.0:
            return
        self.last_calibration = timestamp
        h,w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (30,45,30), (95,255,255))
        near_grass = cv2.dilate(grass, np.ones((9,9), np.uint8))
        white = cv2.inRange(hsv, (0,0,155), (179,75,255)) & near_grass
        lines = cv2.HoughLinesP(white, 1, np.pi/180, 55, minLineLength=max(30,int(w*.08)), maxLineGap=12)
        self.auto_regions = []
        self.auto_goal = None
        if lines is None:
            self.previous_geometry = None
            return
        raw = np.asarray(lines, dtype=float)
        if raw.ndim < 1 or raw.shape[-1] != 4 or raw.size == 0:
            self.previous_geometry = None
            return
        points = []
        segments = [line.reshape(2, 2) for line in raw.reshape(-1, 4)[:60]
                    if np.isfinite(line).all() and np.linalg.norm(line[2:] - line[:2]) > 0]
        for i,a in enumerate(segments):
            u = a[1]-a[0]
            for b in segments[i+1:]:
                v = b[1]-b[0]
                cross = u[0]*v[1]-u[1]*v[0]
                if abs(cross) < .35*np.linalg.norm(u)*np.linalg.norm(v):
                    continue
                delta = b[0]-a[0]
                t = (delta[0]*v[1]-delta[1]*v[0])/cross
                q = (delta[0]*u[1]-delta[1]*u[0])/cross
                if min(abs(t),abs(t-1),abs(q),abs(q-1)) > .12 or not (-.1 <= t <= 1.1 and -.1 <= q <= 1.1):
                    continue
                x,y = (a[0]+t*u)/[w,h]
                kx,ky = np.array(keeper.center)/[w,h]
                if .02 < x < .98 and .05 < y < .98 and abs(x-kx) > .23 and abs(y-ky) < .25:
                    points.append((float(x),float(y)))
        previous = self.previous_geometry or []
        stable = [p for p in points if any(math.dist(p,q)<.035 for q in previous)]
        self.previous_geometry = points
        self.auto_regions = [[max(0,x-.035),max(0,y-.035),min(1,x+.035),min(1,y+.035)] for x,y in stable]
        kx,ky = np.array(keeper.center)/[w,h]
        self.auto_goal = [max(0,kx-.18),max(0,ky-.15),min(1,kx+.18),min(1,ky+.15)] if stable else None

    def update(self, timestamp: float, keeper: Box | None, balls: list[Box],
               identity_confidence: float) -> list[Candidate]:
        regions = self.cfg.get("defending_corner_regions") or self.auto_regions
        goal = self.cfg.get("defended_goal_region") or self.auto_goal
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
