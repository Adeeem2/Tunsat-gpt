"""SQLite-backed frontier/state plus append-only JSONL output."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id   TEXT PRIMARY KEY,
    url         TEXT NOT NULL,
    forum_id    TEXT,
    title       TEXT,
    lastmod     TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',
    attempts    INTEGER NOT NULL DEFAULT 0,
    post_count  INTEGER,
    fetched_at  TEXT,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_threads_status ON threads(status, attempts);
CREATE INDEX IF NOT EXISTS idx_threads_forum  ON threads(forum_id);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

ThreadRow = tuple[str, str, str | None, str | None, str | None]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: str | Path, threads_out: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.threads_out = Path(threads_out) if threads_out is not None else None

        self._write = sqlite3.connect(self.db_path, check_same_thread=False)
        self._write.execute("PRAGMA journal_mode=WAL")
        self._write.execute("PRAGMA synchronous=NORMAL")
        self._write.executescript(SCHEMA)
        self._write.commit()

        self._read = sqlite3.connect(self.db_path, check_same_thread=False)
        self._read.execute("PRAGMA query_only=ON")

        self._io_lock = threading.Lock()
        self._fh = None
        if self.threads_out is not None:
            self.threads_out.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.threads_out, "a", encoding="utf-8", newline="\n")

    # ------------------------------------------------------------------ frontier
    def add_threads(self, rows: Iterable[ThreadRow]) -> int:
        """Insert/refresh frontier rows. Returns the number of rows submitted."""
        rows = list(rows)
        if not rows:
            return 0
        with self._write:
            self._write.executemany(
                """
                INSERT INTO threads (thread_id, url, forum_id, title, lastmod)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    forum_id = COALESCE(threads.forum_id, excluded.forum_id),
                    title    = COALESCE(threads.title,    excluded.title),
                    lastmod  = COALESCE(threads.lastmod,  excluded.lastmod)
                """,
                rows,
            )
        return len(rows)

    def iter_pending(
        self,
        *,
        limit: int | None = None,
        forum_ids: list[str] | None = None,
        max_attempts: int = 3,
        batch: int = 500,
    ) -> Iterator[tuple[str, str, str | None]]:
        sql = (
            "SELECT thread_id, url, forum_id FROM threads "
            "WHERE status IN ('pending','retry') AND attempts < ?"
        )
        params: list[Any] = [max_attempts]
        if forum_ids:
            placeholders = ",".join("?" for _ in forum_ids)
            sql += f" AND forum_id IN ({placeholders})"
            params.extend(forum_ids)
        sql += " ORDER BY attempts, CAST(thread_id AS INTEGER)"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)

        cursor = self._read.execute(sql, params)
        while True:
            rows = cursor.fetchmany(batch)
            if not rows:
                break
            for thread_id, url, forum_id in rows:
                yield thread_id, url.strip().lstrip("\ufeff"), forum_id

    # ------------------------------------------------------------------ status
    def mark_done(self, thread_id: str, post_count: int, forum_id: str | None = None) -> None:
        with self._write:
            self._write.execute(
                """
                UPDATE threads
                   SET status='done', attempts=attempts+1, post_count=?,
                       fetched_at=?, error=NULL,
                       forum_id=COALESCE(forum_id, ?)
                 WHERE thread_id=?
                """,
                (post_count, utcnow(), forum_id, thread_id),
            )

    def mark_skipped(self, thread_id: str, reason: str) -> None:
        with self._write:
            self._write.execute(
                """
                UPDATE threads
                   SET status='skipped', attempts=attempts+1,
                       fetched_at=?, error=?
                 WHERE thread_id=?
                """,
                (utcnow(), reason[:500], thread_id),
            )

    def mark_error(self, thread_id: str, error: str, max_attempts: int) -> None:
        with self._write:
            row = self._write.execute(
                "SELECT attempts FROM threads WHERE thread_id=?", (thread_id,)
            ).fetchone()
            attempts = (row[0] if row else 0) + 1
            status = "error" if attempts >= max_attempts else "retry"
            self._write.execute(
                """
                UPDATE threads
                   SET status=?, attempts=?, fetched_at=?, error=?
                 WHERE thread_id=?
                """,
                (status, attempts, utcnow(), error[:2000], thread_id),
            )

    # ------------------------------------------------------------------ output
    def write_thread(self, doc: dict[str, Any]) -> None:
        if self._fh is None:
            raise RuntimeError("Store was opened without a threads output file")
        line = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        with self._io_lock:
            self._fh.write(line)
            self._fh.write("\n")
            self._fh.flush()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str) -> str | None:
        row = self._read.execute(
            "SELECT value FROM meta WHERE key=?", (key,)
        ).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._write:
            self._write.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def iter_meta(self, prefix: str) -> Iterator[tuple[str, str]]:
        """Yield ``(key, value)`` pairs whose key starts with ``prefix``."""
        cursor = self._read.execute(
            "SELECT key, value FROM meta WHERE key LIKE ? ORDER BY key",
            (prefix + "%",),
        )
        for key, value in cursor:
            yield key, value

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        by_status = dict(
            self._read.execute(
                "SELECT status, COUNT(*) FROM threads GROUP BY status"
            ).fetchall()
        )
        done_posts = self._read.execute(
            "SELECT COALESCE(SUM(post_count),0) FROM threads WHERE status='done'"
        ).fetchone()[0]
        forums = self._read.execute(
            "SELECT COUNT(DISTINCT forum_id) FROM threads WHERE forum_id IS NOT NULL"
        ).fetchone()[0]
        return {
            "by_status": by_status,
            "total": sum(by_status.values()),
            "done_posts": done_posts,
            "forums": forums,
        }

    def count_pending(
        self, *, forum_ids: list[str] | None = None, max_attempts: int = 3
    ) -> int:
        sql = "SELECT COUNT(*) FROM threads WHERE status IN ('pending','retry') AND attempts < ?"
        params: list[Any] = [max_attempts]
        if forum_ids:
            placeholders = ",".join("?" for _ in forum_ids)
            sql += f" AND forum_id IN ({placeholders})"
            params.extend(forum_ids)
        return int(self._read.execute(sql, params).fetchone()[0])

    def close(self) -> None:
        with self._io_lock:
            if self._fh is not None:
                self._fh.close()
        self._read.close()
        self._write.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
