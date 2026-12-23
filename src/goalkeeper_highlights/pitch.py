"""Per-camera normalized image geometry. Airborne points are projections only."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Point = tuple[float, float]
COLORS = ((0, 230, 255), (255, 115, 25), (55, 215, 65))
STEPS = [
    "Tor: linker Pfosten am Boden",
    "Tor: Mitte der weissen Torlinie am Boden",
    "Tor: rechter Pfosten am Boden",
    "Tor: Latte links",
    "Tor: Lattenmitte",
    "Tor: Latte rechts",
    *[
        f"{name}: {hint}"
        for name in ("Strafraum (16-m-Raum)", "5-m-Raum")
        for hint in (
            "Vorderlinie links",
            "Vorderlinie Mitte",
            "Vorderlinie rechts",
            "linke Seitenlinie Richtung Kamera (S falls unsichtbar)",
            "rechte Seitenlinie Richtung Kamera (S falls unsichtbar)",
        )
    ],
    "Elfmeterpunkt",
    "Eckbereich links (S falls unsichtbar)",
    "Eckbereich rechts (S falls unsichtbar)",
]
OPTIONAL = {9, 10, 14, 15, 17, 18}


def curve(points: list, width: int, height: int) -> np.ndarray:
    """Piecewise sampled parabola in image space, including each clicked point."""
    anchors = np.asarray(points, dtype=float) * [width, height]
    x, y = anchors.T
    if np.min(np.diff(x)) < width * 0.025:
        raise ValueError("Linie von links ueber die Mitte nach rechts markieren")
    if min(np.diff(x)) < 0.15 * (x[2] - x[0]):
        raise ValueError("Mittleren Punkt naeher an die Linienmitte setzen")
    xs = np.r_[np.linspace(x[0], x[1], 33), np.linspace(x[1], x[2], 33)[1:]]
    return np.float32(np.column_stack((xs, np.polyval(np.polyfit(x, y, 2), xs))))


def at(line: np.ndarray, x):
    """Continue the measured curvature only up to the image boundary."""
    return np.interp(x, line[:, 0], line[:, 1])


def field_lines(points: list, w: int, h: int) -> tuple[list, list]:
    """Build the same sampled contours for clicks, exported overlays and tests."""
    shapes, lines = [], []
    if len(points) < 6:
        return shapes, lines
    bottom = curve(points[:3], w, h)
    bar = curve(points[3:6], w, h)
    if np.any(bottom[:, 1] - bar[:, 1] < h * 0.04):
        raise ValueError("Latte muss oberhalb der Torlinie liegen")
    shapes.append(np.vstack([bottom, bar[::-1]]))
    # Extend the fitted ground line past the posts to both image borders.
    anchors = np.asarray(points[:3]) * [w, h]
    xs = np.unique(np.r_[np.linspace(0, w, 129), bottom[:, 0]])
    ground = np.float32(np.column_stack((xs, np.polyval(np.polyfit(*anchors.T, 2), xs))))
    lines.extend([ground, bar])
    for offset in (6, 11):
        if len(points) < offset + 3:
            break
        front = curve(points[offset : offset + 3], w, h)
        if np.any(at(ground, front[:, 0]) - front[:, 1] < h * 0.005):
            raise ValueError("Vorderlinie muss oberhalb der Torlinie liegen")
        if offset == 11 and np.any(front[:, 1] <= at(lines[2], front[:, 0])):
            raise ValueError("5-m-Raum muss naeher zur Kamera als Strafraum liegen")
        lines.append(front)
        sides = []
        for j, (edge, start) in enumerate(((0, front[0]), (w, front[-1]))):
            idx = offset + 3 + j
            anchor = points[idx] if idx < len(points) else None
            if anchor is None:
                # The actual near corner is off screen. Clip to the visible
                # field at the border, without inventing a world coordinate.
                sides.append(np.array([[edge, start[1]], [edge, at(ground, edge)]]))
                continue
            x, y = np.asarray(anchor) * [w, h]
            if (
                y <= start[1] + h * 0.005
                or y > at(ground, x) + 0.02 * h
                or (x - start[0]) * (edge - start[0]) < 0
            ):
                raise ValueError("Seitenpunkt weiter unten und nach aussen setzen oder S")
            # Intersect the ray with the measured ground curve or image border.
            ys = np.linspace(start[1], h, 512)
            xx = np.clip(start[0] + (x - start[0]) * (ys - start[1]) / (y - start[1]), 0, w)
            hits = np.flatnonzero((ys >= at(ground, xx)) | (xx == edge))
            k = hits[0] if len(hits) else len(ys) - 1
            sides.append(np.array([[xx[k], min(ys[k], at(ground, xx[k]))], [xx[k], at(ground, xx[k])]]))
        left, right = sides
        base = ground[(ground[:, 0] > left[-1, 0]) & (ground[:, 0] < right[-1, 0])]
        shapes.append(np.float32(np.vstack([front, right, base[::-1], left[::-1]])))
    return shapes, lines


def paint(frame: np.ndarray, shapes: list) -> None:
    for poly, color in zip(shapes, COLORS):
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.int32(poly)], color)
        cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
    for poly, color in zip(shapes, COLORS):
        cv2.polylines(frame, [np.int32(poly)], True, color, 2)


@dataclass
class Pitch:
    goal: np.ndarray
    area: np.ndarray
    small: np.ndarray
    spot: Point
    corners: list[Point]
    lines: list[np.ndarray] | None = None

    @classmethod
    def load(cls, points: list | dict, width: int, height: int) -> Pitch:
        wide = isinstance(points, dict)
        if wide:
            if points.get("model") != "wide-v1":
                raise ValueError("Unknown camera geometry")
            points = points["points"]
        if len(points) != (len(STEPS) if wide else 15) or width <= 0 or height <= 0:
            raise ValueError("Invalid pitch calibration")

        def xy(p):
            x, y = p
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Calibration coordinates must be normalized")
            return x * width, y * height

        if wide:
            for i, point in enumerate(points):
                if point is None and i in OPTIONAL:
                    continue
                if point is None:
                    raise ValueError("Fehlender Pflichtpunkt")
                xy(point)
            shapes, lines = field_lines(points, width, height)
            pitch = cls(
                *shapes,
                xy(points[16]),
                [xy(p) for p in points[17:] if p is not None],
                lines,
            )
            if not pitch.inside(pitch.area, pitch.spot) or pitch.inside(pitch.small, pitch.spot):
                raise ValueError("Elfmeterpunkt zwischen 16-m-Raum und 5-m-Raum markieren")
            return pitch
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
        left, right = self.posts
        return float(right - left)

    @property
    def posts(self) -> tuple[float, float]:
        return float(self.goal[0, 0]), float(self.goal[64 if self.lines else 1, 0])

    def woodwork_distance(self, point: Point) -> float:
        # The open polyline excludes the ground line.
        rail = self.goal[64:] if self.lines else self.goal[1:]
        rail = np.vstack([rail, self.goal[0]]).astype(float)
        v = np.diff(rail, axis=0)
        delta = np.subtract(point, rail[:-1])
        u = np.clip(np.sum(delta * v, axis=1) / np.maximum(1e-9, np.sum(v * v, axis=1)), 0, 1)
        return float(np.min(np.linalg.norm(delta - u[:, None] * v, axis=1)))

    @staticmethod
    def inside(poly: np.ndarray, p: Point) -> bool:
        return cv2.pointPolygonTest(poly, tuple(map(float, p)), False) >= 0

    def depth(self, p: Point) -> float:
        # Projected ground depth relative to the penalty area; not a 3D distance.
        if self.lines:
            ground, _, front, small = self.lines
            x, y = p
            # Locally rectify projected depth using all three measured curves.
            near, mid, far = (float(at(line, x)) for line in (ground, small, front))
            if far < mid < near:
                if y >= mid:
                    return (near - y) / (near - mid) / 3
                return 1 / 3 + 2 / 3 * (mid - y) / (mid - far)
            return (near - y) / max(1.0, near - far)
        front = self.area[:2, 1].mean()
        return float((front - p[1]) / (front - self.area[2:, 1].mean()))

    def draw(self, frame: np.ndarray) -> None:
        paint(frame, [self.goal, self.area, self.small])
        for p in [self.spot, *self.corners]:
            cv2.circle(frame, tuple(map(round, p)), round(0.035 * self.width), (0, 210, 255), 2)


def work_area():
    """Primary Windows desktop excluding the taskbar, in window coordinates."""
    if sys.platform == "win32":
        import ctypes
        from ctypes.wintypes import RECT

        rect = RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    return 0, 0, 1366, 768


def calibration_layout(width, height, area):
    _, _, sw, sh = area
    row = max(26, min(44, round(sh / 30)))
    # Reserve window borders and caption as well as a fixed three-line footer.
    scale = min((sw - 32) / width, (sh - 64 - 3 * row) / height)
    return max(1, round(width * scale)), max(1, round(height * scale)), row


def calibration_panel(view, row, name, n, hint, error, can_copy):
    h, w = view.shape[:2]
    canvas = cv2.copyMakeBorder(view, 0, 3 * row, 0, 0, cv2.BORDER_CONSTANT, value=(32, 25, 19))
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text, line, color, size, weight=1):
        scale = row * size / 34
        length = cv2.getTextSize(text, font, scale, weight)[0][0]
        scale *= min(1, (w - 32) / max(1, length))
        (length, height), _ = cv2.getTextSize(text, font, scale, weight)
        y = h + row * line + (row + height) // 2
        cv2.putText(canvas, text, (16, y), font, scale, color, weight, cv2.LINE_AA)
        return length

    prompt = STEPS[n] if n < len(STEPS) else "Enter: Kalibrierung speichern"
    length = label(f"{min(n + 1, len(STEPS))}/{len(STEPS)}    {prompt}", 0, (255, 255, 255), 0.88, 2)
    scale = row * 0.62 / 34
    (tw, th), _ = cv2.getTextSize(name, font, scale, 1)
    if length + tw + 64 <= w:
        cv2.putText(
            canvas, name, (w - tw - 16, h + (row + th) // 2), font, scale, (210, 204, 194), 1, cv2.LINE_AA
        )
    if error:
        label("Erneut klicken: " + error, 1, (110, 165, 255), 0.72, 2)
    else:
        label(hint or "Gelb: Tor     Blau: Strafraum     Gruen: 5-m-Raum", 1, (240, 230, 215), 0.72)
    keys = "Z: zurueck     R: neu     Esc: abbrechen"
    if n in OPTIONAL:
        keys += "     S: ueberspringen"
    if can_copy:
        keys += "     K: Kamera kopieren"
    label(keys, 2, (220, 210, 195), 0.68)
    return canvas


def mark(frame: np.ndarray, name: str, previous: dict | None) -> dict:
    title = "Spielfeld kalibrieren"
    points = []
    h, w = frame.shape[:2]
    area = work_area()
    w, h, row = calibration_layout(w, h, area)
    base = cv2.resize(frame, (w, h))

    cursor = None
    error = ""

    def validate(candidate):
        n = len(candidate)
        if n >= 17:
            Pitch.load(
                {"model": "wide-v1", "points": candidate + [None] * (len(STEPS) - n)},
                w,
                h,
            )
        else:
            _, lines = field_lines(candidate, w, h)
            if 7 <= n <= 9 or 12 <= n <= 14:
                x, y = np.asarray(candidate[-1]) * [w, h]
                if y >= at(lines[0], x) - h * 0.005:
                    raise ValueError("Weiter oben im Bild markieren, vor der Torlinie auf dem Feld")
                if n >= 12 and y <= at(lines[2], x):
                    raise ValueError("5-m-Raum im Bild unterhalb der blauen Vorderlinie markieren")
            for start in (0, 3, 6, 11):
                if n == start + 2 and candidate[-1][0] - candidate[-2][0] < 0.025:
                    raise ValueError("Mitte weiter rechts als den linken Punkt setzen")
                if n == start + 3:
                    curve(candidate[start:n], w, h)

    def click(event, x, y, flags, data):
        nonlocal cursor, error
        if not (0 <= x < w and 0 <= y < h) or len(points) >= len(STEPS):
            return
        cursor = [x / w, y / h]
        if event == cv2.EVENT_LBUTTONDOWN:
            try:
                validate(points + [cursor])
            except ValueError as exc:
                error = str(exc)
                return
            points.append(cursor)
            cursor = None
            error = ""

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, click)
    position_window = sys.platform == "win32"
    try:
        while True:
            view = base.copy()
            n = len(points)
            preview = points
            if cursor is not None and n < len(STEPS):
                try:
                    validate(points + [cursor])
                    preview = points + [cursor]
                except ValueError:
                    pass
            shapes, _ = field_lines(preview, w, h)
            paint(view, shapes)
            # Show each unfinished line before its polygon can be filled.
            for start, color in zip((0, 3, 6, 11), (COLORS[0], *COLORS)):
                line = preview[start : start + 3]
                if len(line) == 2 or (len(line) == 3 and (n < start + 3 or n < 6)):
                    path = curve(line, w, h) if len(line) == 3 else np.asarray(line) * [w, h]
                    cv2.polylines(view, [np.int32(path)], False, color, 3)
            if cursor is not None:
                marker = (0, 0, 255) if preview is points else (255, 255, 255)
                cv2.circle(view, (round(w * cursor[0]), round(h * cursor[1])), 8, marker, 2)
            for i, p in enumerate(points):
                if p is not None:
                    color = COLORS[0 if i < 6 else 1 if i < 11 else 2] if i < 16 else (255, 255, 255)
                    cv2.circle(view, (round(w * p[0]), round(h * p[1])), 4, color, -1)
            hint = ""
            if 11 <= n <= 13:
                hint = "Gruen: Vorderlinie zwischen Torlinie und Elfmeterpunkt"
            if 6 <= n <= 8:
                hint = "Blau: Vorderlinie hinter dem Elfmeterpunkt in Richtung Mittelfeld"
            canvas = calibration_panel(view, row, name, n, hint, error, bool(previous))
            cv2.imshow(title, canvas)
            if position_window:
                left, top, sw, sh = area
                cv2.moveWindow(title, left + (sw - w) // 2 - 8, top + (sh - canvas.shape[0] - 48) // 2)
                position_window = False
            key = cv2.waitKey(35) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration cancelled")
            if (
                key in (ord("z"), 8, ord("r"))
                or (key == ord("k") and previous)
                or (key == ord("s") and len(points) in OPTIONAL)
            ):
                cursor, error = None, ""
            if key in (ord("z"), 8) and points:
                points.pop()
            if key == ord("r"):
                points.clear()
            if key == ord("k") and previous:
                try:
                    validate(previous["points"])
                    points[:] = previous["points"]
                except ValueError as exc:
                    error = str(exc)
            if key == ord("s") and len(points) in OPTIONAL:
                points.append(None)
            if key in (10, 13) and len(points) == len(STEPS) and not error:
                profile = {"model": "wide-v1", "points": points}
                Pitch.load(profile, w, h)
                return profile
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
            json.dumps({"manifest": manifest, "profiles": profiles}, indent=2),
            encoding="utf-8",
        )
        tmp.replace(file)
    if not file.exists():
        raise ValueError("Run --calibrate --source VIDEO once before --four-categories")
    data = json.loads(file.read_text(encoding="utf-8"))
    if data["manifest"] != manifest:
        raise ValueError("Camera timeline changed. Repeat --calibrate")
    return {f["path"]: Pitch.load(data["profiles"][f["path"]], width, height) for f in manifest["files"]}
