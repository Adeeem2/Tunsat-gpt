#!/usr/bin/env python3
"""Scrape one tunisia-sat thread and print it in tunGPT training format.

Examples
--------
    py tools/fetch_thread.py https://www.tunisia-sat.com/forums/threads/4533936/

    # save the full thread as JSON (UTF-8, safe on Windows)
    py tools/fetch_thread.py <url> --json thread.json

    # treat the last post as the "answer" and build a prompt from the rest
    py tools/fetch_thread.py <url> --holdout 1

    # write only the prompt, ready for training/sample.py
    py tools/fetch_thread.py <url> --holdout 1 --prompt-out prompt.txt

    # only print the prompt, no readable thread
    py tools/fetch_thread.py <url> --prompt-only

The prompt matches ``tools/build_lm_corpus.py`` / ``training/sample.py``::

    <|thread|> forum=<forum> title=<title>
    <|post|> <post 1>
    <|post|> <post 2>
    <|post|>

The trailing ``<|post|>`` is the model's turn.  Posts keep their internal
newlines, exactly like the corpus.

Notes
-----
* Quotes inside replies are stripped by default (same as training data);
  pass ``--keep-quotes`` to keep them.
* The site's robots.txt declares ``Content-Signal: ai-train=no``.  Use this
  only with permission from the site owner.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scraper.config import AI_TRAINING_NOTICE, DEFAULT_USER_AGENT  # noqa: E402
from scraper.crawl import scrape_thread  # noqa: E402
from scraper.fetcher import (  # noqa: E402
    BlockedError,
    FetchError,
    Fetcher,
    NotFoundError,
)
from scraper.parsers import LoginRequired, ParseError  # noqa: E402


# --------------------------------------------------------------------------- prompt
def make_thread_prompt(
    forum: str,
    title: str,
    posts: list[str],
    *,
    holdout: int = 0,
) -> tuple[str, list[str]]:
    """Build the training-format prompt and return ``(prompt, held_out_posts)``.

    ``holdout`` removes the last N posts from the prompt so the model has to
    generate them; they are returned separately for comparison.
    """
    holdout = max(0, min(holdout, len(posts)))
    visible = posts[: len(posts) - holdout] if holdout else posts
    held_out = posts[len(posts) - holdout :] if holdout else []

    header = f"<|thread|> forum={forum}"
    if title:
        header += f" title={title}"

    lines = [header]
    lines.extend(f"<|post|> {post.strip()}" for post in visible)
    lines.append("<|post|>")
    return "\n".join(lines), held_out


# --------------------------------------------------------------------------- output
def render_thread(doc: dict) -> str:
    forum = doc.get("forum_name") or doc.get("forum_id") or "?"
    lines = [
        f"Thread {doc.get('thread_id')}: {doc.get('title') or '(untitled)'}",
        f"Forum:  {forum}",
        f"Author: {doc.get('author') or '?'}  |  Created: {doc.get('created_at') or '?'}",
        f"Posts:  {doc.get('post_count', len(doc.get('posts', [])))}"
        f"  |  Pages: {doc.get('page_count', 1)}",
        "",
    ]
    for index, post in enumerate(doc.get("posts", []), start=1):
        lines.append(
            f"[{index}] {post.get('author') or '?'} ({post.get('posted_at') or '?'})"
        )
        lines.append(post.get("text", "").strip())
        lines.append("")
    return "\n".join(lines).rstrip()


def _write(path: str, text: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/fetch_thread.py",
        description="Scrape one tunisia-sat thread into tunGPT training format.",
    )
    parser.add_argument("url", help="Thread URL, e.g. .../forums/threads/4533936/")
    parser.add_argument("--json", metavar="PATH", help="Write the full thread + prompt as JSON")
    parser.add_argument("--text", metavar="PATH", help="Write the readable thread + prompt as text")
    parser.add_argument(
        "--prompt-out",
        metavar="PATH",
        help="Write only the prompt (use with training/sample.py --prompt-file)",
    )
    parser.add_argument(
        "--holdout",
        type=int,
        default=0,
        metavar="N",
        help="Remove the last N posts from the prompt (for testing the model)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Stop after N thread pages (0 = all)",
    )
    parser.add_argument(
        "--keep-quotes",
        action="store_true",
        help="Keep quoted replies (stripped by default, like the corpus)",
    )
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="Print only the prompt, not the readable thread",
    )
    parser.add_argument(
        "--user-agent",
        default=DEFAULT_USER_AGENT,
        help="HTTP User-Agent (please use a real contact)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.8,
        help="Minimum seconds between requests (default: 0.8)",
    )
    parser.add_argument(
        "--no-robots",
        action="store_true",
        help="Do not fetch/obey robots.txt (not recommended)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass

    args = build_parser().parse_args(argv)
    print(AI_TRAINING_NOTICE, file=sys.stderr)

    fetcher = Fetcher(
        user_agent=args.user_agent,
        delay=args.delay,
        respect_robots=not args.no_robots,
    )
    try:
        doc = scrape_thread(
            fetcher,
            args.url,
            max_pages=args.max_pages,
            keep_quotes=args.keep_quotes,
        )
    except NotFoundError:
        print(f"Thread not found (404): {args.url}", file=sys.stderr)
        return 1
    except LoginRequired:
        print("This thread requires a login; guests cannot read it.", file=sys.stderr)
        return 1
    except BlockedError as exc:
        print(f"Blocked: {exc}", file=sys.stderr)
        return 1
    except ParseError as exc:
        print(f"Could not parse the thread: {exc}", file=sys.stderr)
        return 1
    except FetchError as exc:
        print(f"Fetch failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    finally:
        fetcher.close()

    forum = (
        (doc.get("forum_name") or doc.get("forum_id") or "forum")
        .replace("|", "/")
        .replace("\n", " ")
    )
    title = (doc.get("title") or "").replace("\n", " ").strip()
    posts = [post.get("text", "") for post in doc.get("posts", [])]

    prompt, held_out = make_thread_prompt(
        forum, title, posts, holdout=args.holdout
    )

    readable = render_thread(doc)
    if not args.prompt_only:
        print(readable)
        print()
        print("=" * 80)
        print("PROMPT (training format)")
        print("=" * 80)
    print(prompt)

    if held_out:
        print()
        print("=" * 80)
        print(f"HELD OUT (last {len(held_out)} post(s), not in the prompt)")
        print("=" * 80)
        for index, text in enumerate(held_out, start=1):
            print(f"[held {index}] {text.strip()}")

    if args.prompt_out:
        _write(args.prompt_out, prompt + "\n")
        print(f"Wrote prompt: {args.prompt_out}", file=sys.stderr)

    if args.json:
        payload = dict(doc)
        payload["forum"] = forum
        payload["prompt"] = prompt
        payload["held_out"] = held_out
        _write(args.json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        print(f"\nWrote JSON: {args.json}", file=sys.stderr)

    if args.text:
        parts = [readable, "", "=" * 80, "PROMPT (training format)", "=" * 80, prompt]
        if held_out:
            parts += [
                "",
                "=" * 80,
                f"HELD OUT (last {len(held_out)} post(s))",
                "=" * 80,
            ]
            parts += [f"[held {i}] {text.strip()}" for i, text in enumerate(held_out, 1)]
        _write(args.text, "\n".join(parts).rstrip() + "\n")
        print(f"Wrote text: {args.text}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
