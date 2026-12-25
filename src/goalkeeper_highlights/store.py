from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .models import Candidate


class AnalysisStore:
    """SQLite is the canonical analysis format.

    Raw detections, processed frames, candidates, profiling samples and pipeline
    state are stored independently. Expensive detection can therefore be reused.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path
        self.connection = (sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                           if read_only else sqlite3.connect(path))
        self._recovery_cache = None
        self._recovery_cache_changes = -1
        self.recovery_cache_hits = 0
        self.recovery_cache_misses = 0
        self.connection.row_factory = sqlite3.Row
        if not read_only:
            self._create_schema()
        else:
            self.connection.execute("PRAGMA query_only=ON")

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE IF NOT EXISTS state (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS videos (
              id INTEGER PRIMARY KEY CHECK(id=1),
              path TEXT NOT NULL,
              duration REAL NOT NULL,
              fps REAL,
              width INTEGER,
              height INTEGER,
              frame_count INTEGER,
              decoder TEXT,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS frames (
              frame_index INTEGER PRIMARY KEY,
              timestamp REAL NOT NULL,
              processed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              detection_count INTEGER NOT NULL DEFAULT 0,
              person_count INTEGER NOT NULL DEFAULT 0,
              ball_count INTEGER NOT NULL DEFAULT 0,
              keeper_track_id INTEGER
            );
            CREATE TABLE IF NOT EXISTS candidates (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS detections (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              frame_index INTEGER NOT NULL,
              timestamp REAL NOT NULL,
              track_id INTEGER,
              class_id INTEGER NOT NULL,
              confidence REAL NOT NULL,
              x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_detections_time ON detections(timestamp);
            CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(track_id);
            CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_index);
            CREATE TABLE IF NOT EXISTS profiling_samples (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              wall_seconds REAL NOT NULL,
              video_seconds REAL NOT NULL,
              frame_index INTEGER NOT NULL,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS benchmarks (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              name TEXT NOT NULL,
              payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
              id TEXT PRIMARY KEY,
              status TEXT NOT NULL,
              progress REAL NOT NULL DEFAULT 0,
              message TEXT NOT NULL DEFAULT '',
              payload TEXT NOT NULL DEFAULT '{}',
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(frames)")}
        for name, definition in (
            ("keeper_identity_status", "TEXT NOT NULL DEFAULT 'legacy'"),
            ("keeper_identity_confidence", "REAL"),
            ("keeper_identity_reason", "TEXT"),
            ("keeper_logical_id", "INTEGER"),
        ):
            if name not in columns:
                self.connection.execute(f"ALTER TABLE frames ADD COLUMN {name} {definition}")
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def set_state(self, key: str, value: object) -> None:
        self.connection.execute(
            "INSERT INTO state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )
        self.connection.commit()

    def get_state(self, key: str, default: object = None) -> object:
        row = self.connection.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def save_video(self, *, path: Path, duration: float, fps: float, width: int, height: int, frame_count: int, decoder: str) -> None:
        self.connection.execute(
            """INSERT INTO videos(id,path,duration,fps,width,height,frame_count,decoder)
               VALUES(1,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET path=excluded.path,duration=excluded.duration,
               fps=excluded.fps,width=excluded.width,height=excluded.height,
               frame_count=excluded.frame_count,decoder=excluded.decoder""",
            (str(path), duration, fps, width, height, frame_count, decoder),
        )
        self.connection.commit()

    def replace_candidates(self, candidates: list[Candidate]) -> None:
        with self.connection:
            self.connection.execute("DELETE FROM candidates")
            self.connection.executemany(
                "INSERT INTO candidates(payload) VALUES(?)",
                [(json.dumps(c.as_dict(), ensure_ascii=False),) for c in candidates],
            )

    def load_candidates(self) -> list[Candidate]:
        rows = self.connection.execute("SELECT payload FROM candidates ORDER BY id").fetchall()
        return [Candidate(**json.loads(row[0])) for row in rows]

    def cached_detection_frames(self):
        from .models import Box
        rows = self.connection.execute(
            "SELECT f.frame_index,f.timestamp,f.detection_count,d.x1,d.y1,d.x2,d.y2,d.confidence,d.class_id,d.track_id "
            "FROM frames f LEFT JOIN detections d ON d.frame_index=f.frame_index ORDER BY f.frame_index,d.id"
        )
        from itertools import groupby
        for (index,timestamp,count), group in groupby(rows, lambda row: tuple(row[:3])):
            boxes = [Box(*row[3:]) for row in group if row[3] is not None]
            if len(boxes) != count:
                raise ValueError(f"Incomplete cached detections at frame {index}")
            yield index,timestamp,boxes

    def update_cached_person_ids(self, frame_index, boxes):
        rows = self.connection.execute(
            "SELECT id FROM detections WHERE frame_index=? AND class_id=0 ORDER BY id",
            (frame_index,)).fetchall()
        people = [b for b in boxes if b.class_id == 0]
        if len(rows) != len(people):
            raise ValueError("Cached person count mismatch")
        self.connection.executemany("UPDATE detections SET track_id=? WHERE id=?",
                                    [(b.track_id, row[0]) for b, row in zip(people, rows)])

    def append_detections(self, rows: Iterable[tuple]) -> None:
        self.connection.executemany(
            "INSERT INTO detections(frame_index,timestamp,track_id,class_id,confidence,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.connection.commit()

    def append_frames(self, rows: Iterable[tuple]) -> None:
        self.connection.executemany(
            """INSERT INTO frames(frame_index,timestamp,detection_count,person_count,ball_count,keeper_track_id,keeper_identity_status,keeper_identity_confidence,keeper_identity_reason,keeper_logical_id)
               VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(frame_index) DO UPDATE SET
               timestamp=excluded.timestamp,detection_count=excluded.detection_count,
               person_count=excluded.person_count,ball_count=excluded.ball_count,
               keeper_track_id=excluded.keeper_track_id,
               keeper_identity_status=excluded.keeper_identity_status,
               keeper_identity_confidence=excluded.keeper_identity_confidence,
               keeper_identity_reason=excluded.keeper_identity_reason,
               keeper_logical_id=excluded.keeper_logical_id""",
            (tuple(row) + ('legacy', None, None, None) if len(row) == 6 else row for row in rows),
        )
        self.connection.commit()

    def append_profile_sample(self, payload: dict[str, Any]) -> None:
        self.connection.execute(
            "INSERT INTO profiling_samples(wall_seconds,video_seconds,frame_index,payload) VALUES(?,?,?,?)",
            (payload["wall_seconds"], payload["video_seconds"], payload["frame_index"], json.dumps(payload, ensure_ascii=False)),
        )
        self.connection.commit()

    def save_benchmark(self, name: str, payload: dict[str, Any]) -> None:
        self.connection.execute("INSERT INTO benchmarks(name,payload) VALUES(?,?)", (name, json.dumps(payload, ensure_ascii=False)))
        self.connection.commit()


    def backfill_keeper_track_before(self, *, track_id: int, end_timestamp: float) -> int:
        """Attach the bootstrap-selected keeper track to stored early frames.

        During automatic bootstrap the detector already stores person/ball detections,
        but ``frames.keeper_track_id`` is still empty.  Backfilling only frames where
        the selected person track actually exists lets the normal recovery passes
        inspect actions that happened before keeper identity was locked.
        """
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE frames
                   SET keeper_track_id=?, keeper_identity_status='backfilled'
                 WHERE timestamp <= ?
                   AND keeper_track_id IS NULL
                   AND EXISTS (
                       SELECT 1 FROM detections d
                        WHERE d.frame_index=frames.frame_index
                          AND d.class_id=0
                          AND d.track_id=?
                   )
                """,
                (int(track_id), float(end_timestamp), int(track_id)),
            )
        return max(0, int(cursor.rowcount or 0))

    def ball_box_at(self, timestamp: float, minimum_confidence: float = .25):
        row = self.connection.execute(
            """SELECT x1,y1,x2,y2 FROM detections WHERE class_id=32 AND confidence >= ?
               AND timestamp BETWEEN ? AND ? ORDER BY ABS(timestamp-?), confidence DESC LIMIT 1""",
            (minimum_confidence, timestamp-0.10, timestamp+0.10, timestamp),
        ).fetchone()
        return tuple(row) if row else None

    def keeper_box_at(self, timestamp: float):
        row = self.connection.execute(
            """SELECT d.x1,d.y1,d.x2,d.y2 FROM frames f
               JOIN detections d ON d.frame_index=f.frame_index AND d.track_id=f.keeper_track_id AND d.class_id=0
               WHERE f.timestamp BETWEEN ? AND ? AND f.keeper_identity_status IN ('confirmed','legacy')
               ORDER BY ABS(f.timestamp-?), d.confidence DESC LIMIT 1""",
            (timestamp-0.15, timestamp+0.15, timestamp),
        ).fetchone()
        return tuple(row) if row else None

    def recovery_observations(self) -> list[dict[str, Any]]:
        """Cache the observation snapshot until SQLite reports a write."""
        changes = self.connection.total_changes
        if self._recovery_cache is not None and self._recovery_cache_changes == changes:
            self.recovery_cache_hits += 1
            return [dict(row) for row in self._recovery_cache]
        self.recovery_cache_misses += 1
        rows = self.connection.execute(
            """
            SELECT f.frame_index, f.timestamp, f.keeper_track_id,
                   k.x1 AS kx1, k.y1 AS ky1, k.x2 AS kx2, k.y2 AS ky2,
                   b.confidence AS ball_confidence, b.x1 AS bx1, b.y1 AS by1, b.x2 AS bx2, b.y2 AS by2
            FROM frames f
            JOIN detections k ON k.frame_index=f.frame_index AND k.class_id=0 AND k.track_id=f.keeper_track_id
            JOIN detections b ON b.frame_index=f.frame_index AND b.class_id=32
            WHERE f.keeper_identity_status IN ('confirmed','legacy')
            ORDER BY f.timestamp, b.confidence DESC
            """
        ).fetchall()
        self._recovery_cache = [dict(row) for row in rows]
        self._recovery_cache_changes = changes
        return [dict(row) for row in self._recovery_cache]

    def keeper_identity_timeline(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT frame_index,timestamp,keeper_track_id,person_count,ball_count,keeper_identity_status,keeper_identity_confidence,keeper_identity_reason,keeper_logical_id FROM frames ORDER BY timestamp"
        ).fetchall()
        return [dict(row) for row in rows]

    def ball_detection_gaps(self, minimum_gap_seconds: float = 0.5) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT timestamp,ball_count FROM frames ORDER BY timestamp"
        ).fetchall()
        gaps: list[dict[str, Any]] = []
        start = None
        last = None
        for row in rows:
            ts = float(row["timestamp"])
            if int(row["ball_count"]) == 0:
                if start is None:
                    start = ts
                last = ts
            elif start is not None and last is not None:
                if last - start >= minimum_gap_seconds:
                    gaps.append({"start": start, "end": last, "duration": last-start})
                start = last = None
        if start is not None and last is not None and last-start >= minimum_gap_seconds:
            gaps.append({"start": start, "end": last, "duration": last-start})
        return gaps

    def checkpoint(self) -> None:
        """Flush the WAL so the database can be copied into a debug package."""
        self.connection.commit()
        self.connection.execute("PRAGMA wal_checkpoint(FULL)").fetchall()

    def upsert_job(self, job_id: str, status: str, progress: float, message: str, payload: dict | None = None) -> None:
        self.connection.execute(
            """
            INSERT INTO jobs(id,status,progress,message,payload) VALUES(?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
              status=excluded.status, progress=excluded.progress, message=excluded.message,
              payload=excluded.payload, updated_at=CURRENT_TIMESTAMP
            """,
            (job_id, status, progress, message, json.dumps(payload or {}, ensure_ascii=False)),
        )
        self.connection.commit()
