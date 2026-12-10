"""Thread crawling with a bounded worker pool and resume-safe bookkeeping."""

from __future__ import annotations

import logging
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from .fetcher import BlockedError, Fetcher, NotFoundError
from .parsers import LoginRequired, ParseError, parse_thread_page
from .store import Store, utcnow

log = logging.getLogger(__name__)


def scrape_thread(
    fetcher: Fetcher,
    url: str,
    *,
    max_pages: int = 0,
    keep_quotes: bool = False,
) -> dict[str, Any]:
    """Fetch every page of one thread and return a serialisable document."""
    next_url: str | None = url
    page_count = 0
    meta: dict[str, Any] | None = None
    posts: list[dict[str, Any]] = []
    seen_posts: set[str] = set()

    while next_url:
        if max_pages and page_count >= max_pages:
            break
        response = fetcher.get(next_url)
        page = parse_thread_page(
            response.content, next_url, keep_quotes=keep_quotes
        )
        page_count += 1

        if meta is None:
            meta = {
                key: page[key]
                for key in (
                    "thread_id",
                    "url",
                    "title",
                    "forum_id",
                    "forum_name",
                    "author",
                    "created_at",
                )
            }

        for post in page["posts"]:
            post_id = post.get("post_id")
            if post_id and post_id in seen_posts:
                continue
            if post_id:
                seen_posts.add(post_id)
            posts.append(post)

        next_url = page.get("next_url")

    if meta is None:
        raise ParseError(f"No pages fetched for {url}")

    meta["page_count"] = page_count
    meta["post_count"] = len(posts)
    meta["posts"] = posts
    meta["scraped_at"] = utcnow()
    return meta


def run_scrape(
    fetcher: Fetcher,
    store: Store,
    *,
    limit: int | None = None,
    concurrency: int = 3,
    max_pages: int = 0,
    min_posts: int = 1,
    min_chars: int = 0,
    keep_quotes: bool = False,
    forum_ids: list[str] | None = None,
    max_attempts: int = 3,
    progress_every: int = 20,
) -> dict[str, int]:
    """Crawl pending threads from the store, writing JSONL as we go."""
    pending = store.count_pending(forum_ids=forum_ids, max_attempts=max_attempts)
    if limit is not None:
        pending = min(pending, limit)
    log.info("Pending threads to crawl: %d", pending)

    stats = {"done": 0, "skipped": 0, "error": 0, "posts": 0}
    rows_iter = store.iter_pending(
        limit=limit, forum_ids=forum_ids, max_attempts=max_attempts
    )

    def handle(future: Future, thread_id: str, url: str, forum_id: str | None) -> None:
        post_count = 0
        try:
            doc = future.result()
        except NotFoundError:
            store.mark_skipped(thread_id, "404 not found")
            stats["skipped"] += 1
        except LoginRequired:
            store.mark_skipped(thread_id, "login required")
            stats["skipped"] += 1
        except BlockedError as exc:
            store.mark_skipped(thread_id, str(exc))
            stats["skipped"] += 1
        except Exception as exc:  # noqa: BLE001 - keep the crawl alive
            store.mark_error(thread_id, f"{type(exc).__name__}: {exc}", max_attempts)
            stats["error"] += 1
            log.warning("Failed thread %s (%s): %s", thread_id, url, exc)
        else:
            post_count = doc["post_count"]
            char_count = sum(len(p["text"]) for p in doc["posts"])
            if post_count < min_posts or char_count < min_chars:
                store.mark_skipped(
                    thread_id,
                    f"filtered: posts={post_count} chars={char_count}",
                )
                stats["skipped"] += 1
            else:
                if doc.get("forum_id") is None:
                    doc["forum_id"] = forum_id
                store.write_thread(doc)
                store.mark_done(thread_id, post_count, doc.get("forum_id"))
                stats["done"] += 1
                stats["posts"] += post_count

        processed = stats["done"] + stats["skipped"] + stats["error"]
        if processed % max(1, progress_every) == 0 or processed >= pending:
            log.info(
                "progress: done=%d skipped=%d errors=%d posts=%d (%d/%d)",
                stats["done"],
                stats["skipped"],
                stats["error"],
                stats["posts"],
                processed,
                pending,
            )
        else:
            log.debug("done thread %s with %d posts", thread_id, post_count)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        inflight: dict[Future, tuple[str, str, str | None]] = {}

        def submit_next() -> bool:
            try:
                row = next(rows_iter)
            except StopIteration:
                return False
            future = pool.submit(
                scrape_thread,
                fetcher,
                row[1],
                max_pages=max_pages,
                keep_quotes=keep_quotes,
            )
            inflight[future] = (row[0], row[1], row[2])
            return True

        while len(inflight) < max(1, concurrency) and submit_next():
            pass

        while inflight:
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for future in done:
                thread_id, url, forum_id = inflight.pop(future)
                handle(future, thread_id, url, forum_id)
                submit_next()

    return stats
