"""Per-camera normalized image geometry. Airborne points are projections only."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Point = tuple[float, float]
ORDER = ("unten links", "unten rechts", "oben rechts", "oben links")
STEPS = [f"{name}: {corner}" for name in ("Tor", "Strafraum", "Torraum") for corner in ORDER] + [
    "Elfmeterpunkt",
    "Eckbereich links (S zum Ueberspringen)",
    "Eckbereich rechts (S zum Ueberspringen)",
]


@dataclass
class Pitch:
    goal: np.ndarray
    area: np.ndarray
    small: np.ndarray
    spot: Point
    corners: list[Point]

    @classmethod
    def load(cls, points: list, width: int, height: int) -> Pitch:
        if len(points) != 15 or width <= 0 or height <= 0:
            raise ValueError("Invalid pitch calibration")

        def xy(p):
            x, y = p
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Calibration coordinates must be normalized")
            return x * width, y * height

        shapes = []
        for i in (0, 4, 8):
            poly = np.float32([xy(p) for p in points[i : i + 4]])
            if (
                not cv2.isContourConvex(poly)
                or cv2.contourArea(poly) < width * height * 0.0001
                or poly[0, 0] >= poly[1, 0]
                or poly[3, 0] >= poly[2, 0]
                or poly[:2, 1].mean() <= poly[2:, 1].mean()
            ):
                raise ValueError("Mark each zone bottom left, bottom right, top right, top left")
            shapes.append(poly)
        pitch = cls(*shapes, xy(points[12]), [xy(p) for p in points[13:] if p is not None])
        if not pitch.inside(pitch.area, pitch.spot):
            raise ValueError("Penalty spot must be inside penalty area")
        return pitch

    @property
    def width(self) -> float:
        return float(self.goal[1, 0] - self.goal[0, 0])

    @staticmethod
    def inside(poly: np.ndarray, p: Point) -> bool:
        return cv2.pointPolygonTest(poly, tuple(map(float, p)), False) >= 0

    def depth(self, p: Point) -> float:
        # Projected ground depth relative to the penalty area; not a 3D distance.
        front = self.area[:2, 1].mean()
        return float((front - p[1]) / (front - self.area[2:, 1].mean()))

    def draw(self, frame: np.ndarray) -> None:
        for poly, color in zip(
            (self.goal, self.area, self.small), ((0, 200, 255), (255, 200, 100), (240, 120, 240))
        ):
            cv2.polylines(frame, [np.int32(poly)], True, color, 2)
        for p in [self.spot, *self.corners]:
            cv2.circle(frame, tuple(map(round, p)), round(0.035 * self.width), (0, 210, 255), 2)


def mark(frame: np.ndarray, name: str, previous: list | None) -> list:
    title = "Spielfeld kalibrieren"
    points = []
    h, w = frame.shape[:2]
    scale = min(1280 / w, 720 / h, 1.0)
    base = cv2.resize(frame, None, fx=scale, fy=scale)
    h, w = base.shape[:2]

    def click(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(STEPS):
            points.append([x / w, y / h])

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    try:
        error = ""
        while True:
            view = base.copy()
            for i, p in enumerate(points):
                if p is not None:
                    cv2.circle(view, (round(w * p[0]), round(h * p[1])), 4, (0, 255, 255), -1)
            for i in (0, 4, 8):
                if len(points) >= i + 4:
                    cv2.polylines(
                        view, [np.int32(np.array(points[i : i + 4]) * [w, h])], True, (0, 255, 255), 1
                    )
            prompt = STEPS[len(points)] if len(points) < 15 else "Enter: speichern"
            for j, line in enumerate(
                [
                    f"{name} | {prompt}",
                    "Z: zurueck   R: neu   Esc: abbrechen"
                    + ("   K: vorherige Kamera kopieren" if previous else ""),
                    error,
                ]
            ):
                cv2.putText(view, line, (10, 25 + 23 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4)
                cv2.putText(
                    view, line, (10, 25 + 23 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1
                )
            cv2.imshow(title, view)
            key = cv2.waitKey(35) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration cancelled")
            if key in (ord("z"), 8) and points:
                points.pop()
            if key == ord("r"):
                points.clear()
            if key == ord("k") and previous:
                points[:] = previous
            if key == ord("s") and 13 <= len(points) < 15:
                points.append(None)
            if key in (10, 13) and len(points) == 15:
                try:
                    Pitch.load(points, w, h)
                    return points
                except ValueError as exc:
                    error = str(exc)
    finally:
        cv2.destroyAllWindows()


def calibration(output: Path, manifest: dict, store, renew: bool) -> dict[str, Pitch]:
    file = output / "pitch_calibration.json"
    width, height = store.connection.execute("SELECT width,height FROM videos WHERE id=1").fetchone()
    if renew:
        profiles = {}
        previous = None
        for item in manifest["files"]:
            cap = cv2.VideoCapture(item["path"])
            try:
                ok, frame = cap.read()
                if not ok or frame.shape[:2] != (height, width):
                    raise ValueError("Cannot calibrate source at cached resolution")
                previous = mark(frame, item["name"], previous)
                profiles[item["path"]] = previous
            finally:
                cap.release()
        tmp = file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"manifest": manifest, "profiles": profiles}, indent=2), encoding="utf-8"
        )
        tmp.replace(file)
    if not file.exists():
        raise ValueError("Run --calibrate --source VIDEO once before --four-categories")
    data = json.loads(file.read_text(encoding="utf-8"))
    if data["manifest"] != manifest:
        raise ValueError("Camera timeline changed. Repeat --calibrate")
    return {f["path"]: Pitch.load(data["profiles"][f["path"]], width, height) for f in manifest["files"]}
