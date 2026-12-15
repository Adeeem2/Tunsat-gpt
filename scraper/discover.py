"""Discovery: fill the thread frontier from sitemaps, forum listings, or files."""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from .config import BASE_URL
from .fetcher import BlockedError, FetchError, Fetcher, NotFoundError
from .parsers import (
    LoginRequired,
    ParseError,
    extract_forum_id,
    extract_thread_id,
    parse_forum_page,
    parse_forum_node,
    parse_sitemap,
)
from .store import Store

log = logging.getLogger(__name__)


def parse_page_spec(spec: str | None) -> list[int] | None:
    """Parse '1-50', '1,3,7' or '12' into a sorted list of page numbers."""
    if not spec:
        return None
    pages: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start, end = chunk.split("-", 1)
            a, b = int(start), int(end)
            if a > b:
                a, b = b, a
            pages.extend(range(a, b + 1))
        else:
            pages.append(int(chunk))
    result = sorted({p for p in pages if p > 0})
    if not result:
        raise ValueError(f"Invalid page spec: {spec!r}")
    return result


def normalize_forum_base(spec: str) -> tuple[str | None, str]:
    """Return (forum_id, base_url) for a numeric id, path, or full URL."""
    spec = spec.strip()
    if spec.isdigit():
        base = urljoin(BASE_URL, f"forums/{spec}/")
    elif spec.startswith("http://") or spec.startswith("https://"):
        base = spec
    else:
        base = urljoin(BASE_URL, spec.lstrip("/"))

    base = base.split("#", 1)[0]
    base = re.sub(r"/page-\d+/?$", "/", base)
    if not base.endswith("/"):
        base += "/"
    return extract_forum_id(base), base


def _page_url(base: str, page: int) -> str:
    if page <= 1:
        return base
    return base.rstrip("/") + f"/page-{page}"


# --------------------------------------------------------------------------- sitemap
def discover_sitemap(
    fetcher: Fetcher,
    store: Store,
    *,
    parts: list[int] | None = None,
    resume: bool = True,
) -> int:
    """Stream XenForo sitemaps and queue every thread URL found."""
    index_url = urljoin(BASE_URL, "sitemap.php")
    response = fetcher.get(index_url)
    kind, entries = parse_sitemap(response.content)

    if kind == "urlset":
        part_urls = [index_url]
    else:
        part_urls = [entry["loc"] for entry in entries if entry.get("loc")]

    if parts:
        selected = [
            (i, url) for i, url in enumerate(part_urls, start=1) if i in parts
        ]
    else:
        selected = list(enumerate(part_urls, start=1))

    cursor = store.get_meta("sitemap_cursor") if resume else None
    if cursor and not parts:
        urls = [url for _, url in selected]
        if cursor in urls:
            skip_to = urls.index(cursor) + 1
            selected = selected[skip_to:]
            log.info("Resuming sitemap discovery after %s", cursor)

    total_added = 0
    for position, (number, part_url) in enumerate(selected):
        try:
            response = fetcher.get(part_url)
            _, entries = parse_sitemap(response.content)
        except (FetchError, ParseError) as exc:
            log.warning("Skipping sitemap part %s: %s", part_url, exc)
            continue
        rows = []
        for entry in entries:
            loc = entry.get("loc")
            if not loc:
                continue
            thread_id = extract_thread_id(loc)
            if thread_id:
                rows.append((thread_id, loc, None, None, entry.get("lastmod")))
        added = store.add_threads(rows)
        total_added += added
        store.set_meta("sitemap_cursor", part_url)
        log.info(
            "sitemap %d/%d (%s): %d thread URLs",
            position + 1,
            len(selected),
            part_url.rsplit("/", 1)[-1],
            len(rows),
        )
    return total_added


# --------------------------------------------------------------------------- forums
def _fetch_forum_page(fetcher: Fetcher, base: str, page: int) -> tuple[str, Any]:
    """Fetch and parse a single forum listing page (runs in a worker thread).

    Returns ``(status, payload)`` where ``status`` is one of ``ok``,
    ``not_found``, ``blocked``, ``error``, ``ended``, ``login`` or
    ``parse_error``. Only the main thread touches the store, so SQLite writes
    stay serialized.
    """
    url = _page_url(base, page)
    try:
        response = fetcher.get(url)
    except NotFoundError:
        return "not_found", url
    except BlockedError as exc:
        return "blocked", exc
    except FetchError as exc:
        return "error", exc

    # XenForo redirects out-of-range pages back to page 1.
    if page > 1:
        match = re.search(r"/page-(\d+)", response.url or "")
        if not match or int(match.group(1)) != page:
            return "ended", url

    try:
        data = parse_forum_page(response.content, url)
    except LoginRequired:
        return "login", url
    except ParseError as exc:
        return "parse_error", exc
    return "ok", data


def _walk_forum(
    fetcher: Fetcher,
    store: Store,
    *,
    base: str,
    forum_id: str | None,
    start_page: int,
    pages: list[int] | None,
    max_pages: int,
    concurrency: int,
) -> int:
    """Walk one forum's listing pages, ``concurrency`` requests at a time.

    Pages are fetched in blocks but handled strictly in ascending order, so the
    resume cursor advances exactly as before and a single failed page stops the
    walk without skipping ahead.
    """
    explicit = pages is not None
    workers = max(1, concurrency)
    total_added = 0

    next_page = start_page
    index = 0
    # In full mode the last page is learned from the pagination widget on the
    # first page we see; in explicit mode it is simply the last requested page.
    known_last: int | None = max(pages) if explicit else None
    empty_streak = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            # ---------------------------------------------------------- build block
            hit_cap = False
            if explicit:
                assert pages is not None
                block = pages[index : index + workers]
                index += len(block)
                if not block:
                    break
            else:
                block = []
                page = next_page
                while len(block) < workers:
                    if known_last is not None and page > known_last:
                        break
                    if max_pages and page > max_pages:
                        hit_cap = True
                        break
                    block.append(page)
                    page += 1
                if not block:
                    if hit_cap:
                        log.info("Reached --max-pages=%d", max_pages)
                    break

            futures = [
                pool.submit(_fetch_forum_page, fetcher, base, page) for page in block
            ]
            results = [future.result() for future in futures]

            # --------------------------------------------------------- handle block
            stop = False
            for page, (kind, payload) in zip(block, results):
                if stop:
                    break

                if kind == "not_found":
                    log.info("Forum page not found, stopping: %s", _page_url(base, page))
                    if not explicit and forum_id:
                        store.set_meta(f"forum_done:{forum_id}", "1")
                    stop = True
                    break
                if kind == "blocked":
                    log.warning(
                        "Forum %s is blocked for guests: %s", forum_id or "?", payload
                    )
                    stop = True
                    break
                if kind == "error":
                    log.warning(
                        "Stopping forum %s after fetch error: %s",
                        forum_id or "?",
                        payload,
                    )
                    stop = True
                    break
                if kind == "ended":
                    log.info("Forum %s ended before page %d", forum_id or "?", page)
                    if not explicit and forum_id:
                        store.set_meta(f"forum_done:{forum_id}", "1")
                    stop = True
                    break
                if kind == "login":
                    log.warning("Forum %s requires login; skipping", forum_id or "?")
                    stop = True
                    break
                if kind == "parse_error":
                    log.warning("Stopping forum %s: %s", forum_id or "?", payload)
                    stop = True
                    break

                data = payload
                rows = [
                    (
                        item["thread_id"],
                        item["url"],
                        forum_id,
                        item.get("title"),
                        item.get("lastmod"),
                    )
                    for item in data["threads"]
                ]
                total_added += store.add_threads(rows)
                log.info(
                    "forum %s page %d: %d threads (next=%s)",
                    forum_id or "?",
                    page,
                    len(rows),
                    "yes" if data.get("next_url") else "no",
                )

                if not explicit and forum_id:
                    store.set_meta(f"forum_cursor:{forum_id}", str(page))

                if not explicit and known_last is None and page == start_page:
                    last = int(data.get("last_page") or page)
                    if data.get("next_url") and last > page:
                        known_last = last
                        log.debug(
                            "Forum %s has %d listing pages", forum_id or "?", last
                        )

                # Some forums are fully hidden from guests yet still advertise a
                # "next page" link on every page. Bail out after a few empty
                # pages instead of walking thousands of them.
                if not rows:
                    empty_streak += 1
                    if empty_streak >= 3:
                        log.info(
                            "Forum %s returned %d empty pages in a row; marking done",
                            forum_id or "?",
                            empty_streak,
                        )
                        if not explicit and forum_id:
                            store.set_meta(f"forum_done:{forum_id}", "1")
                        stop = True
                        break
                else:
                    empty_streak = 0

                if not data.get("next_url"):
                    if not explicit and forum_id:
                        store.set_meta(f"forum_done:{forum_id}", "1")
                    stop = True
                    break

            if stop:
                break
            if explicit:
                if index >= len(pages):  # type: ignore[arg-type]
                    break
            else:
                if hit_cap:
                    log.info("Reached --max-pages=%d", max_pages)
                    break
                next_page = block[-1] + 1

    return total_added


def discover_forums(
    fetcher: Fetcher,
    store: Store,
    specs: list[str],
    *,
    pages: list[int] | None = None,
    max_pages: int = 0,
    resume: bool = True,
    concurrency: int = 8,
) -> int:
    """Queue threads from one or more forum display pages.

    Full crawls record a per-forum cursor and a done flag in the state DB, so an
    interrupted discovery run resumes where it stopped instead of starting over.
    Listing pages are fetched concurrently inside this single process; the store
    is only written from the main thread.
    """
    total_added = 0
    for spec in specs:
        forum_id, base = normalize_forum_base(spec)

        if pages is None and resume and forum_id:
            if store.get_meta(f"forum_done:{forum_id}") == "1":
                log.info("Forum %s already fully discovered; skipping", forum_id)
                continue

        log.info("Discovering forum %s -> %s", forum_id or "?", base)

        start_page = pages[0] if pages else 1
        if pages is None and resume and forum_id:
            cursor = store.get_meta(f"forum_cursor:{forum_id}")
            if cursor and cursor.isdigit():
                start_page = int(cursor) + 1
                log.info("Resuming forum %s at page %d", forum_id, start_page)

        total_added += _walk_forum(
            fetcher,
            store,
            base=base,
            forum_id=forum_id,
            start_page=start_page,
            pages=pages,
            max_pages=max_pages,
            concurrency=concurrency,
        )
    return total_added


# --------------------------------------------------------------------------- whole site
def _site_meta_forums(store: Store) -> dict[str, str]:
    """Forums already recorded by a previous forum-tree walk."""
    forums: dict[str, str] = {}
    for key, value in store.iter_meta("site_forum:"):
        forum_id = key.split(":", 1)[1]
        if forum_id:
            forums[forum_id] = value
    return forums


def _write_forum_index(
    store: Store, forums: dict[str, str], out_path: str | Path
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(sorted(forums, key=int)) + "\n",
        encoding="utf-8",
    )

    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["forum_id", "name", "url"])
        for forum_id in sorted(forums, key=int):
            writer.writerow(
                [
                    forum_id,
                    forums[forum_id],
                    store.get_meta(f"site_forum_url:{forum_id}") or "",
                ]
            )


def _discover_site_tree(
    fetcher: Fetcher,
    store: Store,
    *,
    depth: int = 4,
    max_forums: int = 0,
    max_tree_pages: int = 8000,
    refresh: bool = False,
    resume: bool = True,
    out_path: str | Path = "data/all_forums.txt",
) -> dict[str, str]:
    """Breadth-first walk of the forum index, returning ``{forum_id: name}``.

    XenForo links may or may not carry the numeric id, so every candidate page is
    fetched once; the id is then read from ``html[data-container-key="node-<id>"]``.
    Progress is persisted in ``meta`` after every few pages, which makes the walk
    resumable even though it is small compared with thread discovery.
    """
    if not refresh and store.get_meta("site_tree_done") == "1":
        forums = _site_meta_forums(store)
        if forums:
            _write_forum_index(store, forums, out_path)
            log.info(
                "Forum tree already enumerated (%d forums); skipping", len(forums)
            )
            return forums

    forums: dict[str, str] = _site_meta_forums(store) if resume else {}
    store.set_meta("site_tree_done", "0")

    queue: deque[tuple[str, int]] = deque()
    raw_queue = store.get_meta("site_tree_queue") if resume else None
    if raw_queue:
        try:
            for url, level in json.loads(raw_queue):
                queue.append((str(url), int(level)))
        except (TypeError, ValueError):
            queue.clear()
    if not queue:
        queue.append((BASE_URL, 0))

    queued: set[str] = set()
    pages = 0
    completed = True

    def persist_queue() -> None:
        store.set_meta(
            "site_tree_queue",
            json.dumps([[u, lvl] for u, lvl in queue], ensure_ascii=False),
        )

    while queue:
        url, level = queue.popleft()
        if url in queued:
            continue
        queued.add(url)

        pages += 1
        if max_tree_pages and pages > max_tree_pages:
            log.warning(
                "Stopping the forum-tree walk after %d pages; rerun to continue",
                max_tree_pages,
            )
            completed = False
            persist_queue()
            break

        try:
            response = fetcher.get(url)
        except NotFoundError:
            log.debug("Not a forum page (404): %s", url)
            continue
        except (BlockedError, FetchError) as exc:
            log.warning("Skipping forum-tree page %s: %s", url, exc)
            continue

        try:
            node = parse_forum_node(response.content, response.url or url)
        except LoginRequired:
            log.debug("Login required for %s; skipping", url)
            continue
        except ParseError as exc:
            log.debug("Not a forum page %s: %s", url, exc)
            continue

        forum_id = node.get("forum_id")
        if forum_id:
            name = node.get("name") or str(forum_id)
            if forum_id not in forums:
                log.info("Forum %s: %s", forum_id, name)
            forums[str(forum_id)] = name
            store.set_meta(f"site_forum:{forum_id}", name)
            store.set_meta(f"site_forum_url:{forum_id}", node.get("url") or url)

        if level < depth:
            for child in node.get("children") or []:
                child_url = child.get("url")
                if not child_url or child_url in queued:
                    continue
                queue.append((child_url, level + 1))

        if max_forums and len(forums) >= max_forums:
            log.info("Reached --max-forums=%d", max_forums)
            completed = False
            persist_queue()
            break

        if pages % 5 == 0:
            persist_queue()
            log.info(
                "Forum tree: %d pages, %d forums, %d queued",
                pages,
                len(forums),
                len(queue),
            )

    _write_forum_index(store, forums, out_path)
    if completed:
        store.set_meta("site_tree_queue", "[]")
        store.set_meta("site_tree_done", "1")
    log.info("Forum tree walk finished: %d forums from %d pages", len(forums), pages)
    return forums


def discover_site(
    fetcher: Fetcher,
    store: Store,
    *,
    concurrency: int = 8,
    max_forums: int = 0,
    max_pages: int = 0,
    depth: int = 4,
    max_tree_pages: int = 8000,
    refresh: bool = False,
    with_sitemap: bool = False,
    resume: bool = True,
    out_path: str | Path = "data/all_forums.txt",
) -> int:
    """Discover every forum on the site, then every thread in each forum.

    The forum tree is enumerated first (``data/all_forums.txt`` + ``.csv``), then
    each forum is walked with the same resumable per-forum cursor as
    ``discover forum``. ``with_sitemap`` additionally queues any thread that the
    sitemaps know about but the listings do not link (useful for archives).
    """
    forums = _discover_site_tree(
        fetcher,
        store,
        depth=depth,
        max_forums=max_forums,
        max_tree_pages=max_tree_pages,
        refresh=refresh,
        resume=resume,
        out_path=out_path,
    )
    if not forums:
        log.warning("No forums found; nothing to discover")
        return 0

    specs = sorted(forums, key=int)
    log.info("Discovering thread listings in %d forums", len(specs))
    total_added = discover_forums(
        fetcher,
        store,
        specs,
        pages=None,
        max_pages=max_pages,
        resume=resume,
        concurrency=concurrency,
    )

    if with_sitemap:
        log.info("Also queueing thread URLs from the sitemap index")
        total_added += discover_sitemap(fetcher, store, resume=resume)

    return total_added


# --------------------------------------------------------------------------- files
def discover_urls(store: Store, path: str | Path) -> tuple[int, list[str]]:
    """Queue thread URLs from a text file; return (added, forum_specs_found)."""
    rows = []
    forums: list[str] = []
    seen: set[str] = set()
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip().lstrip("\ufeff").strip()
        if not line or line.startswith("#"):
            continue
        if "/threads/" in line:
            thread_id = extract_thread_id(line)
            if thread_id and thread_id not in seen:
                seen.add(thread_id)
                rows.append((thread_id, line, None, None, None))
        elif "/forums/" in line:
            forums.append(line)
        else:
            log.debug("Ignoring unrecognised URL: %s", line)
    added = store.add_threads(rows)
    return added, forums
