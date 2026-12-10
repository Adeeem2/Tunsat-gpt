"""Turn scraped threads.jsonl into fine-tuning friendly JSONL or SQLite."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SQLITE_SCHEMA = """
CREATE TABLE threads (
    thread_id   TEXT PRIMARY KEY,
    url         TEXT,
    title       TEXT,
    forum_id    TEXT,
    forum_name  TEXT,
    author      TEXT,
    created_at  TEXT,
    scraped_at  TEXT,
    page_count  INTEGER,
    post_count  INTEGER
);
CREATE TABLE posts (
    thread_id   TEXT NOT NULL,
    post_id     TEXT NOT NULL,
    post_number INTEGER,
    author      TEXT,
    user_id     TEXT,
    posted_at   TEXT,
    text        TEXT NOT NULL,
    reactions   INTEGER,
    PRIMARY KEY (thread_id, post_id)
);
"""


def _render_text(doc: dict[str, Any], posts: list[dict[str, Any]], include_authors: bool) -> str:
    title = (doc.get("title") or "").strip()
    if include_authors:
        body = "\n\n".join(
            f"[{p.get('author') or '?'}]: {p['text']}" for p in posts
        )
    else:
        body = "\n\n".join(p["text"] for p in posts)
    return f"{title}\n\n{body}".strip()


def export(
    input_path: str | Path,
    output_path: str | Path,
    *,
    fmt: str = "text",
    min_posts: int = 1,
    min_chars: int = 0,
    max_chars: int = 0,
    include_authors: bool = True,
    include_meta: bool = False,
) -> dict[str, int]:
    """Deduplicate by thread_id and write text or chat examples."""
    if fmt not in ("text", "chat"):
        raise ValueError(f"Unsupported format: {fmt}")

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {"written": 0, "skipped": 0, "duplicates": 0}
    seen: set[str] = set()

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped"] += 1
                continue

            thread_id = str(doc.get("thread_id") or "")
            if not thread_id:
                stats["skipped"] += 1
                continue
            if thread_id in seen:
                stats["duplicates"] += 1
                continue
            seen.add(thread_id)

            posts = [p for p in doc.get("posts", []) if p.get("text")]
            if len(posts) < min_posts:
                stats["skipped"] += 1
                continue

            if fmt == "text":
                text = _render_text(doc, posts, include_authors)
                if len(text) < min_chars:
                    stats["skipped"] += 1
                    continue
                if max_chars:
                    text = text[:max_chars].rstrip()
                record: dict[str, Any] = {"id": thread_id, "text": text}
            else:
                question = (doc.get("title") or "").strip()
                answers = [p["text"] for p in posts[1:]] or [posts[0]["text"]]
                answer = "\n\n".join(answers)
                if not question or not answer:
                    stats["skipped"] += 1
                    continue
                if len(question) + len(answer) < min_chars:
                    stats["skipped"] += 1
                    continue
                if max_chars:
                    answer = answer[:max_chars].rstrip()
                record = {
                    "id": thread_id,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                }

            if include_meta:
                record["meta"] = {
                    key: doc.get(key)
                    for key in (
                        "url",
                        "forum_id",
                        "forum_name",
                        "author",
                        "created_at",
                        "post_count",
                    )
                }

            fout.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            fout.write("\n")
            stats["written"] += 1

    return stats


def export_sqlite(
    input_path: str | Path, output_path: str | Path, *, batch_size: int = 5000
) -> dict[str, int]:
    """Build a queryable corpus DB with one row per thread and one per post.

    The file is rebuilt atomically, so an interrupted export never leaves a
    half-written database behind.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    stats = {"threads": 0, "posts": 0, "skipped": 0, "duplicates": 0}
    seen: set[str] = set()

    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(SQLITE_SCHEMA)

        thread_rows: list[tuple[Any, ...]] = []
        post_rows: list[tuple[Any, ...]] = []

        def flush() -> None:
            if thread_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO threads VALUES (?,?,?,?,?,?,?,?,?,?)",
                    thread_rows,
                )
                thread_rows.clear()
            if post_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO posts VALUES (?,?,?,?,?,?,?,?)",
                    post_rows,
                )
                post_rows.clear()

        with input_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    stats["skipped"] += 1
                    continue

                thread_id = str(doc.get("thread_id") or "")
                if not thread_id:
                    stats["skipped"] += 1
                    continue
                if thread_id in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(thread_id)

                posts = [p for p in doc.get("posts", []) if p.get("text")]
                thread_rows.append(
                    (
                        thread_id,
                        doc.get("url"),
                        doc.get("title"),
                        doc.get("forum_id"),
                        doc.get("forum_name"),
                        doc.get("author"),
                        doc.get("created_at"),
                        doc.get("scraped_at"),
                        doc.get("page_count"),
                        len(posts),
                    )
                )
                for index, post in enumerate(posts, start=1):
                    post_rows.append(
                        (
                            thread_id,
                            str(post.get("post_id") or f"{thread_id}-{index}"),
                            post.get("post_number"),
                            post.get("author"),
                            post.get("user_id"),
                            post.get("posted_at"),
                            post["text"],
                            post.get("reactions"),
                        )
                    )

                stats["threads"] += 1
                stats["posts"] += len(posts)
                if len(post_rows) >= batch_size:
                    flush()

        flush()
        conn.execute("CREATE INDEX idx_posts_thread ON posts(thread_id)")
        conn.execute("CREATE INDEX idx_threads_forum ON threads(forum_id)")
        try:
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS posts_fts USING fts5("
                "text, content='posts', content_rowid='rowid')"
            )
            conn.execute("INSERT INTO posts_fts(posts_fts) VALUES('rebuild')")
        except sqlite3.OperationalError as exc:  # FTS5 not compiled in
            log.warning("FTS5 unavailable; skipping full-text index (%s)", exc)
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_path, output_path)
    return stats
