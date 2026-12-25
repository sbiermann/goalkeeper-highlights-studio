from __future__ import annotations

import math
from dataclasses import dataclass
import cv2
import numpy as np
from .models import Box
from .review_identity import discontinuity
from .keeper_appearance import _appearance_histogram, _hist_similarity, _shirt_contrast, clothing_scores, clothing_visibility

PERSON_CLASS = 0

def normalized_distance(ball: Box, keeper: Box) -> float:
    bx, by = ball.center
    dx = max(keeper.x1 - bx, 0.0, bx - keeper.x2)
    dy = max(keeper.y1 - by, 0.0, by - keeper.y2)
    return math.hypot(dx, dy) / keeper.diagonal


@dataclass
class KeeperMatch:
    box: Box
    confidence: float
    reidentified: bool = False


class KeeperIdentity:
    """Stable goalkeeper identity independent from ByteTrack IDs.

    Version 0.7 weighting:
      * 45% shirt-colour contrast against all other visible people
      * 30% location in a configured goal/penalty-area region
      * 15% spatial continuity
      * 10% similarity to the initially selected goalkeeper shirt

    A referee can also have a unique shirt, but normally receives a low goal-area
    score. ByteTrack IDs are treated as temporary implementation details.
    """

    def __init__(self, frame: np.ndarray, box: Box, cfg: dict, width: int, height: int, *, reference_profile: np.ndarray | None = None) -> None:
        self.cfg = cfg
        self.width = width
        self.height = height
        self.track_id = box.track_id
        self.last_box = box
        self.include_socks = reference_profile is not None and reference_profile.shape == (66, 1)
        self.reference_hist = reference_profile.copy() if reference_profile is not None else _appearance_histogram(frame, box)
        self.anchor_hist = self.reference_hist.copy() if self.reference_hist is not None else None
        self.clothing_references: list[np.ndarray] = []
        self.last_seen_timestamp = 0.0
        self.last_clothing_confirmation = 0.0
        self.last_identity_confidence = 1.0
        self.source_reset_pending = False
        self.velocity = (0.0, 0.0)
        self.observation_timestamp = 0.0
        self.pending_track_id: int | None = None
        self.pending_count = 0
        self.pending_box: Box | None = None
        self.pending_timestamp = -999.0
        self.provisional_match: KeeperMatch | None = None
        self.last_ranked_candidates: list[dict[str, float | int | None]] = []
        self.last_switch_timestamp = -999.0
        self.stable_identity_id = 1
        # Never turn an unconfirmed candidate into a goalkeeper observation.
        self.last_match_reason = "initial"

    def _rect_score(self, box: Box, rect: list[float]) -> float:
        x1, y1, x2, y2 = rect
        cx, cy = box.center[0]/self.width, box.center[1]/self.height
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return 1.0
        dx = max(x1-cx, 0.0, cx-x2)
        dy = max(y1-cy, 0.0, cy-y2)
        return math.exp(-math.hypot(dx, dy)/max(float(self.cfg.get("goal_region_falloff", 0.20)), .01))

    def _goal_area_score(self, box: Box) -> float:
        regions = self.cfg.get("goal_regions") or [self.cfg.get("goal_roi", [0, 0, 1, 1])]
        score = max(self._rect_score(box, list(region)) for region in regions)
        # The referee usually remains around the central corridor rather than either goal.
        cx, cy = box.center[0]/self.width, box.center[1]/self.height
        central = self.cfg.get("referee_exclusion_region", [0.15, 0.35, 0.85, 0.65])
        if central[0] <= cx <= central[2] and central[1] <= cy <= central[3]:
            score *= float(self.cfg.get("referee_central_penalty", 0.35))
        return score

    def _continuity_score(self, box: Box) -> float:
        last_cx, last_cy = self.last_box.center
        cx, cy = box.center
        gap = max(0.0, self.observation_timestamp - self.last_seen_timestamp)
        horizon = min(gap, 0.5)
        last_cx += self.velocity[0] * horizon
        last_cy += self.velocity[1] * horizon
        scale = max(self.last_box.diagonal*float(self.cfg.get("reid_position_scale", 4.0)), 1.0)
        return math.exp(-math.hypot(cx-last_cx, cy-last_cy)/(scale*(1+min(gap, 2.0))))

    def _is_long_loss(self, timestamp: float) -> bool:
        return (not self.source_reset_pending and
                timestamp - max(self.last_seen_timestamp, self.last_switch_timestamp)
                > float(self.cfg.get("reid_long_loss_seconds", 3.0)))

    def _descriptor(self, frame, box):
        if self.include_socks:
            return _appearance_histogram(frame, box, include_socks=True)
        return _appearance_histogram(frame, box)

    def _clothing_reference_scores(self, current: np.ndarray | None, visible: tuple[bool, bool, bool]) -> tuple[float, float, float]:
        # Compare whole observed outfits against coherent snapshots, never
        # construct a match by combining unrelated garments from different shots.
        scores = [clothing_scores(ref, current) for ref in [self.anchor_hist, *self.clothing_references]]
        return max(scores, key=lambda score: min((v for v, seen in zip(score, visible) if seen), default=0.))

    def _learn_clothing_reference(self, frame: np.ndarray, box: Box, components: dict[str, float]) -> None:
        if not self.include_socks or not components["clothing_visible"]:
            return
        if box.confidence < .55 or components["continuity"] < .90:
            return
        current = self._descriptor(frame, box)
        # Admission is anchored permanently to the manually selected outfit.
        # Neither grace frames nor provisional/rejected tracks can train it.
        anchor_min = max(float(self.cfg.get("clothing_min_part_similarity", .55)),
                         float(self.cfg.get("clothing_reference_admission_min", .55)))
        if current is None or min(clothing_scores(self.anchor_hist, current)) < anchor_min:
            return
        capacity = max(0, int(self.cfg.get("clothing_reference_count", 6)) - 1)
        if not capacity:
            return
        if any(min(clothing_scores(ref, current)) >= .97 for ref in [self.anchor_hist, *self.clothing_references]):
            return
        self.clothing_references.append(current.copy())
        self.clothing_references[:] = self.clothing_references[-capacity:]

    def _score_all(self, frame: np.ndarray, persons: list[Box]) -> list[tuple[float, Box, dict[str, float]]]:
        descriptors = [self._descriptor(frame, p) for p in persons]
        scored = []
        for index, box in enumerate(persons):
            peers = descriptors[:index] + descriptors[index+1:]
            contrast = _shirt_contrast(descriptors[index], peers)
            goal_area = self._goal_area_score(box)
            continuity = self._continuity_score(box)
            reference = min(_hist_similarity(self.reference_hist, descriptors[index]),
                            _hist_similarity(self.anchor_hist, descriptors[index]))
            visibility = (True, True, True)
            if self.include_socks:
                visibility = clothing_visibility(frame, box, persons, minimum_height=int(self.cfg.get("clothing_minimum_height", 48)))
                if descriptors[index] is None:
                    visibility = (False, False, False)
                clothing = self._clothing_reference_scores(descriptors[index], visibility)
                reference = min((value for value, seen in zip(clothing, visibility) if seen), default=0.)
            else:
                clothing = (reference, reference, reference)
            visible = all(visibility)
            w_contrast = float(self.cfg.get("reid_shirt_contrast_weight", 0.20))
            w_goal = float(self.cfg.get("reid_goal_area_weight", 0.25))
            w_continuity = float(self.cfg.get("reid_continuity_weight", 0.30))
            w_reference = float(self.cfg.get("reid_reference_weight", 0.25))
            if self._is_long_loss(self.observation_timestamp):
                w_reference += w_continuity * .8
                w_continuity *= .2
            weight_sum = max(0.001, w_contrast + w_goal + w_continuity + w_reference)
            score = (w_contrast*contrast + w_goal*goal_area + w_continuity*continuity + w_reference*reference) / weight_sum
            if self.include_socks:
                # Clothing is primary; location and motion only rank plausible matches.
                score = .85 * reference + .15 * continuity
            scored.append((score, box, {
                "trikot_similarity": clothing[0],
                "hose_similarity": clothing[1],
                "stutzen_similarity": clothing[2],
                "clothing_visible": float(visible),
                "trikot_visible": float(visibility[0]),
                "hose_visible": float(visibility[1]),
                "stutzen_visible": float(visibility[2]),
                "clothing_reference_count": float(1 + len(self.clothing_references)) if self.include_socks else 0.,
                "shirt_contrast": contrast,
                "goal_area": goal_area,
                "continuity": continuity,
                "reference_colour": reference,
            }))
        return sorted(scored, key=lambda item: item[0], reverse=True)

    def match(self, frame: np.ndarray, persons: list[Box], timestamp: float, balls: list[Box] | None = None) -> KeeperMatch | None:
        self.observation_timestamp = timestamp
        self.provisional_match = None
        if not persons:
            self.last_ranked_candidates = []
            self.last_match_reason = "no_persons"
            self.pending_track_id, self.pending_count = None, 0
            return None
        scored = self._score_all(frame, persons)
        # Snapshot scores for focused diagnostics. Does not affect matching.
        self.last_ranked_candidates = [
            {"track_id": item[1].track_id, "score": round(float(item[0]), 5),
             **{key: round(float(value), 5) for key, value in item[2].items()}}
            for item in scored[:3]
        ]
        # Do not let an impossible handover defeat an observed continuous
        # track. Retain the normal clothing checks and source-reset behavior.
        elapsed = timestamp - self.last_seen_timestamp
        if self.track_id is not None and not self.source_reset_pending and 0 < elapsed <= .6:
            plausible = [item for item in scored if not discontinuity(self.last_box, item[1], elapsed)]
            if not plausible:
                self.pending_track_id, self.pending_count = None, 0
                self.last_match_reason = discontinuity(self.last_box, scored[0][1], elapsed)
                return None
            scored = plausible
        if self.include_socks:
            threshold = float(self.cfg.get("clothing_min_part_similarity", .55))
            eligible = [item for item in scored if item[2]["clothing_visible"] and item[2]["reference_colour"] >= threshold]
            if not eligible:
                # A confirmed track may survive a bounded, mild fluctuation in
                # ONE garment or missing visibility. No new identity is ever
                # confirmed from partial evidence. A clear visible mismatch,
                # plausible rival or source cut ends the grace immediately.
                existing = next((item for item in scored if self.track_id is not None and item[1].track_id == self.track_id), None)
                self.pending_track_id, self.pending_count = None, 0
                if existing is not None:
                    _, box, evidence = existing
                    visible_scores = [evidence[f"{part}_similarity"] for part in ("trikot", "hose", "stutzen")
                                      if evidence[f"{part}_visible"]]
                    unknown = len(visible_scores) < 3
                    failures = [v for v in visible_scores if v < threshold]
                    mild = (not unknown and len(failures) == 1
                            and failures[0] >= float(self.cfg.get("clothing_fluctuation_min_similarity", .40)))
                    grace = float(self.cfg.get("clothing_unknown_grace_seconds", 5.) if unknown
                                  else self.cfg.get("clothing_fluctuation_grace_seconds", .75))
                    # No fully eligible rival exists in this branch.
                    if (((unknown and not failures) or mild) and not self.source_reset_pending
                            and evidence["continuity"] >= float(self.cfg.get("clothing_grace_min_continuity", .90))
                            and 0 <= timestamp - self.last_seen_timestamp <= grace
                            and 0 <= timestamp - self.last_clothing_confirmation <= grace):
                        self._observe_position(box, timestamp)
                        self.last_match_reason = "clothing_unknown_existing_track" if unknown else "clothing_fluctuation_existing_track"
                        # Continuity preserves an established identity, but never
                        # trains the appearance model or confirms a new track.
                        if len(visible_scores) >= 2 and not failures:
                            self.last_clothing_confirmation = timestamp
                        confidence = min(self.last_identity_confidence, .60 if visible_scores else .50)
                        return KeeperMatch(box, confidence, False)
                    self.last_match_reason = "clothing_visible_mismatch" if failures else "clothing_visibility_unknown"
                else:
                    self.last_match_reason = ("clothing_visibility_unknown" if any(not item[2]["clothing_visible"] for item in scored)
                                              else "clothing_visible_mismatch")
                return None
            scored = eligible
        score, best, components = scored[0]
        exact = next((item for item in scored if self.track_id is not None and item[1].track_id == self.track_id), None)
        # Keep the exact track if it remains plausible and is not clearly beaten.
        long_loss = self._is_long_loss(timestamp)
        if exact is not None and not long_loss:
            exact_score, exact_box, exact_components = exact
            margin = float(self.cfg.get("reid_switch_margin", 0.08))
            if (exact_score >= float(self.cfg.get("reid_keep_confidence", 0.50))
                    and exact_components["reference_colour"] >= float(self.cfg.get("reid_existing_min_reference_similarity", 0.50))
                    and score-exact_score < margin):
                self._observe_position(exact_box, timestamp)
                self.last_clothing_confirmation = timestamp
                self._learn_clothing_reference(frame, exact_box, exact_components)
                current = self._descriptor(frame, exact_box) if not self.include_socks else None
                if (current is not None and exact_box.confidence >= 0.55
                        and exact_components['reference_colour'] >= 0.80 and exact_components['continuity'] >= 0.80):
                    self.reference_hist = current if self.reference_hist is None else cv2.addWeighted(self.reference_hist, .97, current, .03, 0)
                self.pending_track_id, self.pending_count = None, 0
                self.last_match_reason = "existing_track"
                self.last_identity_confidence = exact_score
                return KeeperMatch(exact_box, exact_score, False)
        minimum_score = float(self.cfg.get("reid_min_confidence", 0.62))
        if self.include_socks:
            minimum_score = .85 * float(self.cfg.get("clothing_min_part_similarity", .55))
        if score < minimum_score:
            self.pending_track_id, self.pending_count = None, 0
            self.last_match_reason = "low_confidence"
            return None
        # V16.0.3: During a pending handover, a nearly tied alternate player
        # must not reset the confirmation streak if the prior candidate is still
        # visible and independently matches appearance AND continuity. Never
        # accept the provisional candidate as a confirmed keeper here.
        margin = float(self.cfg.get("reid_new_track_min_margin", 0.06))
        if len(scored) > 1 and score - scored[1][0] < margin:
            pending = next((item for item in scored if item[1].track_id == self.pending_track_id), None)
            min_reference = float(self.cfg.get("reid_new_track_min_reference_similarity", 0.50))
            min_continuity = float(self.cfg.get("reid_pending_hysteresis_min_continuity", 0.80))
            max_deficit = float(self.cfg.get("reid_pending_hysteresis_max_score_deficit", 0.025))
            # Identical/overlapping detections are not independent evidence.
            # Keep the old ambiguity guard in that case (V16 regression).
            rival_separation = (
                math.hypot(best.center[0] - pending[1].center[0], best.center[1] - pending[1].center[1])
                / max(pending[1].diagonal, 1.0)
                if pending is not None else 0.0
            )
            # V16.0.10: An already pending identity may survive a close score tie
            # when an independently detected ball is much closer to that player
            # than to any rival. This only preserves the confirmation streak;
            # it NEVER confirms a keeper early or bypasses appearance checks.
            # Require repeated pending evidence and strong visual agreement to
            # avoid the broad identity regression seen in V16.0.5.
            ball_assisted_pending = False
            if (bool(self.cfg.get("reid_ball_assisted_pending_enabled", True))
                    and pending is not None and self.pending_count >= 2
                    and balls and score - pending[0] <= float(self.cfg.get("reid_ball_pending_max_score_deficit", 0.02))
                    and pending[0] >= float(self.cfg.get("reid_ball_pending_min_score", 0.72))
                    and pending[2]["reference_colour"] >= float(self.cfg.get("reid_ball_pending_min_reference", 0.70))
                    and pending[2]["continuity"] >= float(self.cfg.get("reid_ball_pending_min_continuity", 0.90))):
                # One unambiguous, real ball; synthetic observations are excluded
                # by the caller. Compare the *same* ball against every rival.
                if len(balls) == 1:
                    pending_distance = normalized_distance(balls[0], pending[1])
                    rival_distances = [normalized_distance(balls[0], item[1]) for item in scored
                                       if item[1].track_id != pending[1].track_id]
                    if (pending_distance <= float(self.cfg.get("reid_ball_pending_max_distance", 0.65))
                            and rival_distances
                            and min(rival_distances) - pending_distance >= float(self.cfg.get("reid_ball_pending_min_separation", 0.55))):
                        ball_assisted_pending = True
            if (bool(self.cfg.get("reid_pending_hysteresis_enabled", True))
                    and pending is not None and self.pending_count > 0
                    and rival_separation >= float(self.cfg.get("reid_pending_hysteresis_min_rival_separation", 0.50))
                    and score - pending[0] <= max_deficit
                    and pending[0] >= float(self.cfg.get("reid_min_confidence", 0.62))
                    and pending[2]["reference_colour"] >= min_reference
                    and pending[2]["continuity"] >= min_continuity):
                score, best, components = pending
                self.last_match_reason = "pending_hysteresis"
            elif ball_assisted_pending:
                score, best, components = pending
                self.last_match_reason = "pending_ball_hysteresis"
            else:
                self.pending_track_id, self.pending_count = None, 0
                self.last_match_reason = "ambiguous_candidates"
                return None
        # Appearance must agree with the original keeper, rather than relying
        # entirely on proximity or being the only player near the goal.
        if components["reference_colour"] < float(self.cfg.get("reid_new_track_min_reference_similarity", 0.50)):
            self.pending_track_id, self.pending_count = None, 0
            self.last_match_reason = "appearance_mismatch"
            return None
        if best.track_id is None:
            self.pending_track_id, self.pending_count = None, 0
            self.last_match_reason = "missing_track_id"
            return None
        required = max(1, int(self.cfg.get("reid_confirmation_frames", 4)))
        if long_loss:
            if components["reference_colour"] < float(self.cfg.get("clothing_min_part_similarity", .55) if self.include_socks else self.cfg.get("reid_long_loss_min_reference", .75)):
                self.pending_track_id, self.pending_count = None, 0
                self.last_match_reason = "long_loss_appearance_mismatch"
                return None
            required = max(required, int(self.cfg.get("reid_long_loss_confirmation_frames", 6)))
        cooldown = float(self.cfg.get("reid_switch_cooldown_seconds", .8))
        consistent = (self.pending_box is not None
                      and 0 <= timestamp-self.pending_timestamp <= 1.0
                      and math.dist(best.center, self.pending_box.center) <= 2 * max(best.diagonal, self.pending_box.diagonal))
        if best.track_id == self.pending_track_id and (not (long_loss or self.include_socks) or consistent):
            self.pending_count += 1
        else:
            self.pending_track_id, self.pending_count = best.track_id, 1
        self.pending_box, self.pending_timestamp = best, timestamp
        confirmed = self.pending_count >= required and timestamp-self.last_switch_timestamp >= cooldown
        if confirmed:
            old_track = self.track_id
            self.track_id = best.track_id
            self._observe_position(best, timestamp)
            self.last_clothing_confirmation = timestamp
            self.last_switch_timestamp = timestamp
            if not long_loss:
                self._learn_clothing_reference(frame, best, components)
            # V16.0.4: the appearance reference must follow a *confirmed* handover.
            # Otherwise it stays tied to the initial camera view, and genuine
            # keeper tracks can progressively fail the reference-colour gate.
            # Never update it from a pending or rejected player.
            current_hist = self._descriptor(frame, best) if not self.include_socks else None
            if (current_hist is not None and best.confidence >= 0.55
                    and not long_loss and components['reference_colour'] >= 0.80 and components['continuity'] >= 0.80):
                if self.reference_hist is None:
                    self.reference_hist = current_hist
                else:
                    self.reference_hist = cv2.addWeighted(self.reference_hist, .90, current_hist, .10, 0)
            self.pending_track_id, self.pending_count = None, 0
            self.last_match_reason = "confirmed_reidentification"
            self.last_identity_confidence = score
            return KeeperMatch(best, score, old_track != best.track_id)
        # Previously this returned `best` despite the pending identity not
        # being confirmed. Its ball interactions could generate false events.
        self.last_match_reason = "pending_confirmation"
        # V16.0.1: retain the observation separately from the confirmed identity.
        # The pipeline may use it for ball-interaction evidence, but it must not
        # mutate the stable identity or count as a completed re-identification.
        if self.pending_count >= max(1, int(self.cfg.get("reid_provisional_min_frames", 2))):
            self.provisional_match = KeeperMatch(best, score, False)
        return None

    def _observe_position(self, box: Box, timestamp: float) -> None:
        dt = timestamp - self.last_seen_timestamp
        if 0 < dt <= 1.0:
            vx = (box.center[0]-self.last_box.center[0])/dt
            vy = (box.center[1]-self.last_box.center[1])/dt
            self.velocity = (.6*self.velocity[0]+.4*vx, .6*self.velocity[1]+.4*vy)
        else:
            self.velocity = (0.0, 0.0)
        self.last_box = box
        self.last_seen_timestamp = timestamp
        self.source_reset_pending = False

    def reset_tracking_state_for_new_source(self) -> None:
        """Reset source-local tracking continuity while keeping semantic identity."""
        self.track_id = None
        self.source_reset_pending = True
        self.last_clothing_confirmation = -999.0
        self.velocity = (0.0, 0.0)
        self.last_box = Box(0.0, 0.0, float(self.width), float(self.height), 1.0, PERSON_CLASS, None)
        self.pending_track_id = None
        self.pending_count = 0
        self.provisional_match = None
        self.last_ranked_candidates = []
        self.last_switch_timestamp = -999.0
        self.pending_box = None
        self.pending_timestamp = -999.0
        self.last_match_reason = "new_source"

