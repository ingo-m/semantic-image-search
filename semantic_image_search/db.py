"""SQLite storage for image metadata and embeddings."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,      -- relative to the photo root
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    taken_ts REAL,                  -- EXIF capture time, else file mtime (unix s)
    model TEXT,                     -- model that produced the embedding
    embedding BLOB                  -- float16, L2-normalised
);
CREATE TABLE IF NOT EXISTS failures (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    error TEXT
);
"""


@dataclass
class ImageRow:
    path: str
    mtime_ns: int
    size: int
    width: int
    height: int
    taken_ts: float
    model: str
    embedding: np.ndarray


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # The timeout lets a second writer (CLI and server re-index) wait its turn.
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def resolve_photo_root(conn: sqlite3.Connection, configured: Path | None) -> Path:
    """The photo folder of this index: the stored one, else the configured one.

    An index belongs to one photo folder, so asking for a different one fails.
    """
    stored = get_meta(conn, "photo_root")
    if configured is None:
        if stored is None:
            raise SystemExit(
                "No photo folder set. Index one first, e.g.: "
                "python -m semantic_image_search --root ~/Pictures index"
            )
        return Path(stored)
    root = configured.resolve()
    if stored is not None and Path(stored) != root:
        raise SystemExit(
            f"The index in this data folder belongs to {stored}, not {root}. "
            "Use another data folder (SIS_DATA_DIR) or delete the old one."
        )
    return root


def indexed_files(conn: sqlite3.Connection) -> dict[str, tuple[int, int, str | None]]:
    """Map of relative path -> (mtime_ns, size, model) for embedded images."""
    rows = conn.execute(
        "SELECT path, mtime_ns, size, model FROM images WHERE embedding IS NOT NULL"
    )
    return {p: (m, s, model) for p, m, s, model in rows}


def failed_files(conn: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    rows = conn.execute("SELECT path, mtime_ns, size FROM failures")
    return {p: (m, s) for p, m, s in rows}


def upsert_images(conn: sqlite3.Connection, rows: list[ImageRow]) -> None:
    conn.executemany(
        "INSERT INTO images "
        "(path, mtime_ns, size, width, height, taken_ts, model, embedding) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(path) DO UPDATE SET "
        "mtime_ns = excluded.mtime_ns, size = excluded.size, "
        "width = excluded.width, height = excluded.height, "
        "taken_ts = excluded.taken_ts, model = excluded.model, "
        "embedding = excluded.embedding",
        [
            (
                r.path,
                r.mtime_ns,
                r.size,
                r.width,
                r.height,
                r.taken_ts,
                r.model,
                np.ascontiguousarray(r.embedding, dtype=np.float16).tobytes(),
            )
            for r in rows
        ],
    )
    conn.executemany("DELETE FROM failures WHERE path = ?", [(r.path,) for r in rows])


def record_failures(
    conn: sqlite3.Connection, failures: list[tuple[str, int, int, str]]
) -> None:
    conn.executemany(
        "INSERT INTO failures (path, mtime_ns, size, error) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(path) DO UPDATE SET mtime_ns = excluded.mtime_ns, "
        "size = excluded.size, error = excluded.error",
        failures,
    )
    # A file that used to load but is now broken should not keep a stale entry.
    conn.executemany("DELETE FROM images WHERE path = ?", [(f[0],) for f in failures])


def delete_paths(conn: sqlite3.Connection, paths: list[str]) -> None:
    conn.executemany("DELETE FROM images WHERE path = ?", [(p,) for p in paths])
    conn.executemany("DELETE FROM failures WHERE path = ?", [(p,) for p in paths])


@dataclass
class LoadedIndex:
    ids: np.ndarray  # int64 (N,)
    paths: list[str]
    mtime_ns: np.ndarray  # int64 (N,)
    width: np.ndarray  # int32 (N,)
    height: np.ndarray  # int32 (N,)
    taken_ts: np.ndarray  # float64 (N,)
    embeddings: np.ndarray  # float16 (N, D)


def load_index(conn: sqlite3.Connection, model: str) -> LoadedIndex:
    rows = conn.execute(
        "SELECT id, path, mtime_ns, width, height, taken_ts, embedding FROM images "
        "WHERE embedding IS NOT NULL AND model = ? ORDER BY id",
        (model,),
    ).fetchall()
    if not rows:
        return LoadedIndex(
            ids=np.zeros(0, np.int64),
            paths=[],
            mtime_ns=np.zeros(0, np.int64),
            width=np.zeros(0, np.int32),
            height=np.zeros(0, np.int32),
            taken_ts=np.zeros(0, np.float64),
            embeddings=np.zeros((0, 0), np.float16),
        )
    ids, paths, mtimes, widths, heights, taken, blobs = zip(*rows)
    emb = np.frombuffer(b"".join(blobs), dtype=np.float16).reshape(len(rows), -1)
    return LoadedIndex(
        ids=np.asarray(ids, np.int64),
        paths=list(paths),
        mtime_ns=np.asarray(mtimes, np.int64),
        width=np.asarray([w or 0 for w in widths], np.int32),
        height=np.asarray([h or 0 for h in heights], np.int32),
        taken_ts=np.asarray([t or 0.0 for t in taken], np.float64),
        embeddings=emb,
    )
