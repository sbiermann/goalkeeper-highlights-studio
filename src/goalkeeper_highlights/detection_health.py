"""Non-invasive coverage metrics over the objects returned by tracking."""
from __future__ import annotations

from dataclasses import dataclass
from .models import Box


@dataclass
class DetectionHealth:
    frames: int = 0
    person_detections: int = 0
    tracked_person_detections: int = 0
    ball_detections: int = 0
    tracked_ball_detections: int = 0
    qualified_ball_detections: int = 0
    person_frames: int = 0
    tracked_person_frames: int = 0
    ball_frames: int = 0
    qualified_ball_frames: int = 0
    empty_frames: int = 0
    longest_no_person_seconds: float = 0.
    _no_person_since: float | None = None

    def observe(self, timestamp: float, boxes: list[Box], minimum_ball_confidence: float) -> None:
        persons = [box for box in boxes if box.class_id == 0]
        balls = [box for box in boxes if box.class_id == 32]
        qualified = sum(box.confidence >= minimum_ball_confidence for box in balls)
        self.frames += 1
        self.person_detections += len(persons)
        tracked_persons = sum(box.track_id is not None for box in persons)
        self.tracked_person_detections += tracked_persons
        self.tracked_person_frames += int(bool(tracked_persons))
        self.ball_detections += len(balls)
        self.tracked_ball_detections += sum(box.track_id is not None for box in balls)
        self.qualified_ball_detections += qualified
        self.person_frames += int(bool(persons))
        self.ball_frames += int(bool(balls))
        self.qualified_ball_frames += int(bool(qualified))
        self.empty_frames += int(not boxes)
        if persons:
            self._no_person_since = None
        else:
            if self._no_person_since is None:
                self._no_person_since = timestamp
            self.longest_no_person_seconds = max(self.longest_no_person_seconds, timestamp-self._no_person_since)

    def summary(self, *, minimum_person_fraction: float = .10, max_no_person_seconds: float = 15.) -> dict:
        fraction = self.person_frames / self.frames if self.frames else 0.
        warnings = []
        if not self.frames:
            warnings.append("No frames processed.")
        elif fraction < minimum_person_fraction or not self.person_frames:
            warnings.append("Critically low person detection coverage; inspect tracking before trusting highlights.")
        if self.person_frames and self.tracked_person_frames / self.person_frames < minimum_person_fraction:
            warnings.append("Few person detections have a tracking ID; inspect tracker association.")
        if self.frames and self.longest_no_person_seconds >= max_no_person_seconds:
            warnings.append("Sustained gap without person detections; inspect tracking/source.")
        if self.frames and not self.ball_detections:
            warnings.append("No ball detections returned by tracking; highlights may be incomplete.")
        elif self.ball_detections and not self.qualified_ball_detections:
            warnings.append("No ball detection reached the configured confidence threshold.")
        return {
            "measurement_stage": "post_tracking_before_keeper_ball_gates",
            "frames": self.frames,
            "total_person_ball_detections": self.person_detections + self.ball_detections,
            "person_detections": self.person_detections,
            "tracked_person_detections": self.tracked_person_detections,
            "ball_detections": self.ball_detections,
            "tracked_ball_detections": self.tracked_ball_detections,
            "qualified_ball_detections": self.qualified_ball_detections,
            "person_frames": self.person_frames,
            "tracked_person_frames": self.tracked_person_frames,
            "ball_frames": self.ball_frames,
            "qualified_ball_frames": self.qualified_ball_frames,
            "empty_frames": self.empty_frames,
            "person_frame_fraction": fraction,
            "ball_frame_fraction": self.ball_frames / self.frames if self.frames else 0.,
            "mean_persons_per_frame": self.person_detections / self.frames if self.frames else 0.,
            "longest_no_person_seconds": self.longest_no_person_seconds,
            "minimum_person_fraction": minimum_person_fraction,
            "max_no_person_seconds": max_no_person_seconds,
            "warning": " ".join(warnings),
        }
