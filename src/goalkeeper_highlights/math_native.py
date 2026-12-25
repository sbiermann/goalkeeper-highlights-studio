"""Reusable source-specific measurements and diagnostic overlays."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .qwen_ball_evidence import BallObservation, people_at


class Camera:
    """Robust translation from background features for fixed-camera recordings."""

    def __init__(self):
        self.previous = None
        self.offset = np.zeros(2)
        self.samples = []
        self.failures = 0

    def observe(self, stamp: float, actual: float, frame: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, 640 / gray.shape[1])
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
        if self.previous is not None:
            pts = cv2.goodFeaturesToTrack(self.previous, 240, 0.015, 8)
            valid = False
            if pts is not None and len(pts) >= 12:
                new, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, pts, None)
                if new is not None:
                    delta = (new - pts).reshape(-1, 2)[ok.ravel() == 1]
                    if len(delta) >= 12:
                        shift = np.median(delta, axis=0)
                        inliers = np.linalg.norm(delta - shift, axis=1) < 1.5
                        if inliers.mean() >= 0.6 and np.linalg.norm(shift) < 40:
                            self.offset += shift / scale
                            valid = True
            if not valid:
                self.failures += 1
        self.previous = gray
        self.samples.append((stamp, actual, *self.offset.tolist()))


def _key(source, times: list[float], checkpoint: str) -> str:
    path = Path(source.path)
    model = Path(checkpoint)
    stat = path.stat()
    model_id = None
    if model.is_file():
        with model.open("rb") as stream:
            model_id = hashlib.file_digest(stream, "sha256").hexdigest()
    data = [
        "tiles-v1-fp32-06-camera1",
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        source.global_start_seconds,
        times,
        checkpoint,
        model_id,
    ]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def measurements(output, manifest, candidate, store, detector, times, refresh, progress):
    from .vlm_ball_search import native_search

    source, _ = manifest.locate(candidate.trigger_time)
    # A missing source must be diagnosed by the decoder, not a stale cache.
    folder = output / "debug" / "math_ball_cache"
    folder.mkdir(parents=True, exist_ok=True)
    file = (
        folder / (_key(source, times, detector.checkpoint) + ".json.gz")
        if Path(source.path).is_file()
        else None
    )
    payload = None
    if file and file.is_file() and not refresh:
        try:
            with gzip.open(file, "rt", encoding="utf-8") as stream:
                raw = json.load(stream)
            if (
                raw["key"] == file.stem
                and [r[0] for r in raw["samples"]] == times
                and isinstance(raw["balls"], list)
            ):
                payload = raw
        except (OSError, ValueError, EOFError, KeyError, TypeError, IndexError):
            pass
    hit = payload is not None
    if not hit:
        camera = Camera()
        extra, diag = native_search(
            manifest,
            candidate,
            store,
            detector,
            times,
            set(),
            progress=progress,
            on_frame=camera.observe,
        )
        payload = {
            "samples": camera.samples,
            "failures": camera.failures,
            "diagnostics": diag,
            "balls": [(x.timestamp, x.box, x.confidence) for x in extra],
        }
        if times and diag["decoded"] == len(times) and file:
            # First invocation may have downloaded the checkpoint.
            file = folder / (_key(source, times, detector.checkpoint) + ".json.gz")
            payload["key"] = file.stem
            with NamedTemporaryFile(dir=folder, delete=False) as f:
                tmp = Path(f.name)
            try:
                with gzip.open(tmp, "wt", encoding="utf-8") as stream:
                    json.dump(payload, stream, allow_nan=False)
                tmp.replace(file)
            finally:
                tmp.unlink(missing_ok=True)
    diag = dict(
        payload["diagnostics"],
        cache_hit=hit,
        camera_failures=payload["failures"],
        cache_file=str(file) if file and file.exists() else None,
    )
    shifts = {t: (dx, dy) for t, actual, dx, dy in payload["samples"]}
    align = {actual: t for t, actual, dx, dy in payload["samples"]}
    values = []
    people = {}
    for actual, box, confidence in payload["balls"]:
        stamp = align[actual]
        if stamp not in people:
            people[stamp] = people_at(store, stamp)
        keeper, others = people[stamp]
        values.append(BallObservation(stamp, tuple(box), confidence, keeper, other_people=others))
    return values, diag, shifts


def render(path: Path, source, times, values, result, store, *, pitch=None, football=None, scores=None) -> None:
    """Silent MP4 at source FPS. Overlays only on time-aligned decoded frames."""
    from bisect import bisect_left

    cap = cv2.VideoCapture(str(source.path))
    writer = None
    count = 0
    by_time = defaultdict(list)
    for x in values:
        by_time[x.timestamp].append(x)
    reasons = defaultdict(list)
    if football:
        result=football["motion"]
        for row in football["filter"]["discarded"]:
            reasons[row["time"]].append(row)
    chosen = {row["time"]: row for row in result["path"]}
    trail = deque()
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or not times:
            raise ValueError("Missing video, frame times or FPS")
        cap.set(cv2.CAP_PROP_POS_MSEC, (times[0] - source.global_start_seconds) * 1000)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + source.global_start_seconds
            if not math.isfinite(t) or t > times[-1] + 0.5 / fps:
                break
            if writer is None:
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0])
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot create diagnostic MP4")
            i = bisect_left(times, t)
            stamp = min(times[max(0, i - 1) : i + 1], key=lambda v: abs(v - t))
            if pitch is not None:
                pitch.draw(frame)
                kinds = sorted({e["category"]+" "+e["kind"] for e in football["events"]
                                if e["start"]-.4<=t<=e["end"]+.6})
                cv2.putText(frame," | ".join(kinds) or "A/B/C/D: ?",(12,60),
                            cv2.FONT_HERSHEY_SIMPLEX,.7,(0,220,255),2)
                for r in reasons[stamp]:
                    cv2.putText(frame,r["reason"],tuple(map(round,r["center"])),
                                cv2.FONT_HERSHEY_SIMPLEX,.42,(0,150,255),1)
            label = "unobserved"
            if abs(stamp - t) <= min(0.025, 0.51 / fps):
                keeper, _ = people_at(store, stamp)
                if keeper:
                    a, b, c, d = map(round, keeper)
                    cv2.rectangle(frame, (a, b), (c, d), (255, 190, 20), 2)
                for x in by_time[stamp]:
                    cv2.circle(frame, tuple(map(round, x.center)), 8, (20, 30, 235), 2)
                row = chosen.get(stamp)
                if row:
                    pos = tuple(map(round, row["center"]))
                    if trail and (trail[-1][1] != row["segment"] or t - trail[-1][0] > 0.16):
                        trail.clear()
                    trail.append((t, row["segment"], pos))
                    while trail and t - trail[0][0] > 0.75:
                        trail.popleft()
                    cv2.polylines(frame, [np.int32([p for _, _, p in trail])], False, (40, 220, 60), 2)
                    cv2.circle(frame, pos, 9, (40, 220, 60), 3)
                    label = row["phase"]
            cv2.putText(
                frame,
                f"{t:.2f}s  {label}  | green: path  red: other  blue: Keeper #1",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if scores is not None:
                decision = getattr(store, "review_identity", {}).get(stamp)
                if decision and abs(stamp - t) <= min(0.025, 0.51 / fps):
                    track = decision.track if decision.track is not None else "?"
                    confidence = f"{decision.confidence:.0%}" if decision.confidence is not None else "?"
                    raw = decision.original if decision.original is not None else "?"
                    detail = f"TW Track {track}  |  zuvor {raw}  |  Konfidenz {confidence}  |  {decision.reason}"
                    scale = min(.68, (frame.shape[1]-24) / max(1, cv2.getTextSize(
                        detail, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
                    cv2.rectangle(frame, (0, 68), (frame.shape[1], 100), (20, 20, 20), -1)
                    cv2.putText(frame, detail, (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                                scale, (255, 220, 100), 1, cv2.LINE_AA)
                _, danger, keeper, situation, total = scores[stamp]
                y = frame.shape[0]-70
                cv2.rectangle(frame,(0,y),(frame.shape[1],y+70),(20,20,20),-1)
                cv2.putText(frame,f"Score {total}   Gefahr {danger}   TW {keeper}   Situation {situation}",
                            (10,y+23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
                reason = (football or {}).get("selection_reason", "")
                if reason and frame.shape[1] >= 900:
                    cv2.putText(frame,reason,(10,y+47),cv2.FONT_HERSHEY_SIMPLEX,.56,(220,220,220),1)
                history = times[max(0,i-100):i+1]
                line = [(max(10, frame.shape[1]-520)+j*5,y+65-int(scores[v][4]*.34)) for j,v in enumerate(history)]
                if len(line)>1:
                    cv2.polylines(frame,[np.int32(line)],False,(50,220,230),2)
            writer.write(frame)
            count += 1
        if not count or t < times[-1] - 0.6 / fps:
            raise RuntimeError("Incomplete diagnostic video")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
