"""On-disk reference library (SQLite).

Stores, per voice, every enrolled clip with its preprocessed path, usability metrics,
speaker embedding, and an `active` flag. The *active* clips are the ones fed to XTTS as
conditioning; inactive clips are retained (so a decision can be revisited) but excluded.

Embeddings are stored as raw float32 bytes.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import LIBRARY_DB

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    voice_id   TEXT NOT NULL,
    filename   TEXT NOT NULL,
    path       TEXT NOT NULL,
    duration_s REAL,
    usability  REAL,
    snr_db     REAL,
    embedding  BLOB,
    active     INTEGER NOT NULL DEFAULT 1,
    added_at   REAL NOT NULL,
    UNIQUE(voice_id, filename)
);
CREATE INDEX IF NOT EXISTS idx_clips_voice ON clips(voice_id);
"""


@dataclass
class ClipRow:
    id: int
    voice_id: str
    filename: str
    path: str
    duration_s: float
    usability: float
    snr_db: float
    embedding: np.ndarray | None
    active: bool
    added_at: float


def _to_blob(arr: np.ndarray | None) -> bytes | None:
    return np.asarray(arr, dtype=np.float32).tobytes() if arr is not None else None


def _from_blob(blob: bytes | None) -> np.ndarray | None:
    return np.frombuffer(blob, dtype=np.float32).copy() if blob else None


class Library:
    def __init__(self, db_path: str | Path = LIBRARY_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Library":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- writes --------------------------------------------------------------
    def add_clip(self, voice_id: str, path: str | Path, duration_s: float,
                 usability: float, snr_db: float, embedding: np.ndarray | None,
                 active: bool = True) -> int:
        path = Path(path)
        cur = self._conn.execute(
            """INSERT INTO clips
               (voice_id, filename, path, duration_s, usability, snr_db,
                embedding, active, added_at)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(voice_id, filename) DO UPDATE SET
                 path=excluded.path, duration_s=excluded.duration_s,
                 usability=excluded.usability, snr_db=excluded.snr_db,
                 embedding=excluded.embedding, active=excluded.active""",
            (voice_id, path.name, str(path), duration_s, usability, snr_db,
             _to_blob(embedding), int(active), time.time()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def set_active(self, voice_id: str, filename: str, active: bool) -> None:
        self._conn.execute(
            "UPDATE clips SET active=? WHERE voice_id=? AND filename=?",
            (int(active), voice_id, filename),
        )
        self._conn.commit()

    # --- reads ---------------------------------------------------------------
    def _rows(self, voice_id: str, active_only: bool) -> list[ClipRow]:
        q = "SELECT * FROM clips WHERE voice_id=?"
        if active_only:
            q += " AND active=1"
        q += " ORDER BY added_at"
        rows = self._conn.execute(q, (voice_id,)).fetchall()
        return [
            ClipRow(
                id=r["id"], voice_id=r["voice_id"], filename=r["filename"],
                path=r["path"], duration_s=r["duration_s"], usability=r["usability"],
                snr_db=r["snr_db"], embedding=_from_blob(r["embedding"]),
                active=bool(r["active"]), added_at=r["added_at"],
            )
            for r in rows
        ]

    def clips(self, voice_id: str, active_only: bool = False) -> list[ClipRow]:
        return self._rows(voice_id, active_only)

    def active_paths(self, voice_id: str) -> list[str]:
        return [r.path for r in self._rows(voice_id, active_only=True)]

    def centroid(self, voice_id: str, active_only: bool = True) -> np.ndarray | None:
        embeds = [r.embedding for r in self._rows(voice_id, active_only) if r.embedding is not None]
        if not embeds:
            return None
        m = np.mean(np.stack(embeds), axis=0)
        n = np.linalg.norm(m)
        return m / n if n > 0 else m

    def voices(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT voice_id FROM clips ORDER BY voice_id"
        ).fetchall()
        return [r["voice_id"] for r in rows]
