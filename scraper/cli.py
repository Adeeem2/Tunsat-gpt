"""Command line interface: ``python -m scraper <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .config import (
    AI_TRAINING_NOTICE,
    DEFAULT_DB,
    DEFAULT_THREADS_OUT,
    DEFAULT_USER_AGENT,
)
from .crawl import run_scrape
from .discover import (
    discover_forums,
    discover_site,
    discover_sitemap,
    discover_urls,
    parse_page_spec,
)
from .export import export, export_sqlite
from .fetcher import Fetcher
from .parsers import extract_forum_id
from .store import Store

log = logging.getLogger("scraper")


def _add_network_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite state file")
    parser.add_argument(
        "--threads-out",
        default=DEFAULT_THREADS_OUT,
        help="Append-only JSONL output for scraped threads",
    )
    parser.add_argument(
        "--user-agent",
        default=DEFAULT_USER_AGENT,
        help="HTTP User-Agent (please include a real contact)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="Minimum seconds between any two requests (default: 0.8)",
    )
    parser.add_argument("--jitter", type=float, default=0.4, help="Random extra delay")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument(
        "--no-robots",
        action="store_true",
        help="Do not fetch/obey robots.txt (not recommended)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scraper",
        description="Polite, resumable scraper for the tunisia-sat XenForo forums.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ discover
    discover = commands.add_parser("discover", help="Queue thread URLs")
    sources = discover.add_subparsers(dest="source", required=True)

    sitemap = sources.add_parser("sitemap", help="Use the forum sitemap index")
    _add_network_args(sitemap)
    sitemap.add_argument("--parts", help="Sitemap parts, e.g. 1-10 (default: all)")
    sitemap.add_argument(
        "--no-resume", action="store_true", help="Ignore the stored sitemap cursor"
    )

    forum = sources.add_parser("forum", help="Walk forum display pages")
    _add_network_args(forum)
    forum.add_argument(
        "--forum",
        action="append",
        metavar="ID_OR_URL",
        help="Forum id (e.g. 91) or URL; repeat for several forums",
    )
    forum.add_argument(
        "--forums-file",
        help="Text file with one forum id/URL per line (blank and # lines ignored)",
    )
    forum.add_argument("--pages", help="Pages to fetch, e.g. 1-50 (default: all)")
    forum.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Safety cap when crawling all pages (0 = no cap)",
    )
    forum.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore per-forum discovery cursors and start each forum from page 1",
    )
    forum.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Forum listing pages fetched in parallel (default: 8)",
    )

    site = sources.add_parser(
        "site", help="Walk the whole forum tree and discover every thread"
    )
    _add_network_args(site)
    site.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Forum listing pages fetched in parallel (default: 8)",
    )
    site.add_argument(
        "--depth",
        type=int,
        default=4,
        help="Maximum sub-forum depth to follow from the forum index (default: 4)",
    )
    site.add_argument(
        "--max-forums",
        type=int,
        default=0,
        help="Stop the forum-tree walk after N forums (0 = all)",
    )
    site.add_argument(
        "--max-tree-pages",
        type=int,
        default=8000,
        help="Safety cap on forum-tree pages fetched (default: 8000)",
    )
    site.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Per-forum listing page cap (0 = all)",
    )
    site.add_argument(
        "--with-sitemap",
        action="store_true",
        help="Also queue thread URLs from the sitemap index",
    )
    site.add_argument(
        "--refresh-tree",
        action="store_true",
        help="Re-enumerate the forum tree even if it was already completed",
    )
    site.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore stored forum-tree progress and per-forum cursors",
    )
    site.add_argument(
        "--forums-out",
        default="data/all_forums.txt",
        help="Where to write the discovered forum ids (and a .csv next to it)",
    )

    urls = sources.add_parser("urls", help="Read thread URLs from a text file")
    _add_network_args(urls)
    urls.add_argument("file")

    # ------------------------------------------------------------------ scrape
    scrape = commands.add_parser("scrape", help="Download queued threads")
    _add_network_args(scrape)
    scrape.add_argument("--limit", type=int, default=None, help="Max threads this run")
    scrape.add_argument("--concurrency", type=int, default=3)
    scrape.add_argument(
        "--max-pages-per-thread",
        type=int,
        default=0,
        help="Stop a thread after N pages (0 = all)",
    )
    scrape.add_argument("--min-posts", type=int, default=1)
    scrape.add_argument("--min-chars", type=int, default=0)
    scrape.add_argument(
        "--forum",
        action="append",
        metavar="ID",
        help="Only scrape threads discovered from these forum ids",
    )
    scrape.add_argument(
        "--keep-quotes",
        action="store_true",
        help="Keep quoted replies (they are removed by default)",
    )
    scrape.add_argument("--max-attempts", type=int, default=3)
    scrape.add_argument("--progress-every", type=int, default=20)

    # ------------------------------------------------------------------ export
    exporter = commands.add_parser("export", help="Build fine-tuning JSONL")
    exporter.add_argument("--input", default=DEFAULT_THREADS_OUT)
    exporter.add_argument("--out", default=None)
    exporter.add_argument(
        "--format", choices=["text", "chat", "sqlite"], default="text"
    )
    exporter.add_argument("--min-posts", type=int, default=1)
    exporter.add_argument("--min-chars", type=int, default=0)
    exporter.add_argument(
        "--max-chars", type=int, default=0, help="Truncate each example (0 = no cap)"
    )
    exporter.add_argument(
        "--no-authors",
        action="store_true",
        help="Do not prefix posts with their author name",
    )
    exporter.add_argument("--with-meta", action="store_true")

    # ------------------------------------------------------------------ stats
    stats = commands.add_parser("stats", help="Show frontier/output statistics")
    stats.add_argument("--db", default=DEFAULT_DB)

    return parser


def _make_fetcher(args: argparse.Namespace) -> Fetcher:
    return Fetcher(
        user_agent=args.user_agent,
        delay=args.delay,
        jitter=args.jitter,
        timeout=args.timeout,
        retries=args.retries,
        respect_robots=not args.no_robots,
    )


def _forum_filter(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    result = []
    for value in values:
        if value.strip().isdigit():
            result.append(value.strip())
        else:
            forum_id = extract_forum_id(value)
            if forum_id:
                result.append(forum_id)
    return result or None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Make Arabic titles/snippets safe on Windows consoles and pipes.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "export":
        if args.format == "sqlite":
            out = args.out or "data/export/corpus.sqlite3"
            stats = export_sqlite(args.input, out)
            log.info(
                "Wrote %d threads and %d posts to %s (%d skipped, %d duplicates)",
                stats["threads"],
                stats["posts"],
                out,
                stats["skipped"],
                stats["duplicates"],
            )
            return 0

        out = args.out or f"data/export/{args.format}.jsonl"
        stats = export(
            args.input,
            out,
            fmt=args.format,
            min_posts=args.min_posts,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            include_authors=not args.no_authors,
            include_meta=args.with_meta,
        )
        log.info(
            "Wrote %d examples to %s (%d skipped, %d duplicates)",
            stats["written"],
            out,
            stats["skipped"],
            stats["duplicates"],
        )
        return 0

    if args.command == "stats":
        with Store(args.db) as store:
            info = store.stats()
        log.info("Threads by status: %s", info["by_status"])
        log.info(
            "Total=%d done_posts=%d forums=%d",
            info["total"],
            info["done_posts"],
            info["forums"],
        )
        return 0

    store = Store(
        args.db,
        args.threads_out if args.command == "scrape" else None,
    )
    fetcher = _make_fetcher(args)

    try:
        if args.command == "discover":
            if args.source == "sitemap":
                added = discover_sitemap(
                    fetcher,
                    store,
                    parts=parse_page_spec(args.parts),
                    resume=not args.no_resume,
                )
                log.info("Queued %d thread URLs from sitemaps", added)
            elif args.source == "forum":
                specs = list(args.forum or [])
                if args.forums_file:
                    for raw in Path(args.forums_file).read_text(
                        encoding="utf-8-sig"
                    ).splitlines():
                        line = raw.strip()
                        if line and not line.startswith("#"):
                            specs.append(line)
                if not specs:
                    log.error("No forums given; use --forum or --forums-file")
                    return 2
                added = discover_forums(
                    fetcher,
                    store,
                    specs,
                    pages=parse_page_spec(args.pages),
                    max_pages=args.max_pages,
                    resume=not args.no_resume,
                    concurrency=args.concurrency,
                )
                log.info("Queued %d thread URLs from forum listings", added)
            elif args.source == "site":
                added = discover_site(
                    fetcher,
                    store,
                    concurrency=args.concurrency,
                    max_forums=args.max_forums,
                    max_pages=args.max_pages,
                    depth=args.depth,
                    max_tree_pages=args.max_tree_pages,
                    refresh=args.refresh_tree,
                    with_sitemap=args.with_sitemap,
                    resume=not args.no_resume,
                    out_path=args.forums_out,
                )
                log.info("Queued %d thread URLs from the whole site", added)
            elif args.source == "urls":
                added, forums = discover_urls(store, args.file)
                log.info("Queued %d thread URLs from %s", added, args.file)
                if forums:
                    log.warning(
                        "Ignored %d forum URLs; use `discover forum --forum ...`",
                        len(forums),
                    )
        elif args.command == "scrape":
            log.warning(AI_TRAINING_NOTICE)
            stats = run_scrape(
                fetcher,
                store,
                limit=args.limit,
                concurrency=args.concurrency,
                max_pages=args.max_pages_per_thread,
                min_posts=args.min_posts,
                min_chars=args.min_chars,
                keep_quotes=args.keep_quotes,
                forum_ids=_forum_filter(args.forum),
                max_attempts=args.max_attempts,
                progress_every=args.progress_every,
            )
            log.info("Scrape finished: %s", stats)
    except KeyboardInterrupt:
        log.warning("Interrupted. State is saved; run the same command to resume.")
        return 130
    finally:
        fetcher.close()
        store.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
