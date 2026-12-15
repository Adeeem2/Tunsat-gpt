#!/usr/bin/env python3
"""Build a GPT-4chan-style continued-pretraining corpus from ``data/threads.jsonl``.

What this script does
---------------------
1. Streams the (possibly corrupt) append-only JSONL twice:
   pass 1 indexes the richest copy of every thread, pass 2 only parses that copy.
   This removes the duplicate / half-written lines left by earlier overlapping
   crawler runs without loading 2 GB of text into memory.
2. Drops announcements, link dumps, very short threads and pure spam.
3. Keeps **Arabic-script posts** and **Arabizi posts** (Latin-script Derja such
   as ``3aslema``, ``n7eb``, ``bech``). Pure French / English / other Latin
   posts are dropped.
4. Removes author information completely (no usernames, no per-post author
   markers) and scrubs common PII (URLs, e-mails, phone numbers, @handles).
5. Renders each thread with the markers the training script expects::

       <|thread|> forum=<forum> title=<title>
       <|post|> first post
       <|post|> second post
       <|end|>

6. Writes ``train.jsonl`` / ``val.jsonl`` plus ``meta.json`` with counts.
   The split is deterministic-hash based by default; ``--val-after`` adds a
   time-based hold-out (threads created on/after that date go to validation).

Only the Python standard library is required, so it runs anywhere.

Usage
-----
    python tools/build_lm_corpus.py
    python tools/build_lm_corpus.py --limit-threads 500 --out-dir data/lm_smoke
    python tools/build_lm_corpus.py --val-ratio 0.01 --val-after 2025-01-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

log = logging.getLogger("build_lm_corpus")

# --------------------------------------------------------------------------- text
# Arabic script blocks (Arabic, Arabic Supplement/Extended, presentation forms).
ARABIC_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
)

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Tunisian numbers are 8 digits and normally start with 2/4/5/9. Also catch
# international +216 forms. Long digit runs are treated as identifiers.
PHONE_RE = re.compile(r"(?<!\w)(?:\+?216[\s.\-]?)?[2459]\d{7}(?!\w)")
LONG_NUM_RE = re.compile(r"(?<!\w)\d{9,}(?!\w)")
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.]{3,}")
CONTROL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\ufeff]")
SPACE_RE = re.compile(r"[ \t\u00a0]+")
MARKER_RE = re.compile(r"<\|(?:thread|post|end)\|>")

TOKEN_RE = re.compile(r"[A-Za-z0-9]{3,}")

# Latin tokens that contain 3/5/7/9 but are not Arabizi.
TECH_TOKEN_RE = re.compile(
    r"^(?:"
    r"mp[34]|ps[345]|xbox\d*|gta\d*|note\d+|iphone\d+|galaxy\d+|android\d+"
    r"|windows\d*|office\d+|i[3579]|w[3579]|hd\d+|fhd|uhd|[248]k|[2345]g"
    r"|\d{3,4}[pi]|hevc|x26[45]|usb[23]|pcie?\d*|ddr[345]|rtx\d*|gtx\d*"
    r"|covid\d*|h26[45]|fps\d*|dx\d+|p[345]|x[1-9]|v[1-9]|b[1-9]"
    r")$",
    re.IGNORECASE,
)

# Clear Derja function words that are spelled in Latin script. These catch
# Arabizi posts that happen not to use the digit letters.
DERJA_WORDS = {
    "3aslema",
    "aslema",
    "barcha",
    "barsha",
    "bech",
    "bch",
    "brabi",
    "chnowa",
    "chneya",
    "chwaya",
    "famma",
    "fama",
    "hakka",
    "haka",
    "kifech",
    "kifach",
    "khouya",
    "labes",
    "lebes",
    "makach",
    "mekach",
    "mouch",
    "mouche",
    "mrigel",
    "mrigla",
    "n7eb",
    "najjem",
    "najam",
    "sahbi",
    "t7eb",
    "tawa",
    "tawwa",
    "theb",
    "wa9t",
    "we9t",
    "yasser",
    "yezi",
    "yezzi",
    "zedma",
    "3aych",
    "3ichek",
    "3lech",
    "3lach",
    "9al",
    "9alet",
    "5ou",
}

ANNOUNCEMENT_RE = re.compile(
    r"^\s*(?:"
    r"إعلان|اعلان|مثبت|مثبّت|هام|تنبيه|تنويه|قوانين|قانون|تعليمات"
    r"|announcement|announcements|sticky|important|rules|read\s*me"
    r")\b",
    re.IGNORECASE,
)

# Titles that are pure navigation / maintenance noise.
NOISE_TITLE_RE = re.compile(
    r"^(?:إعلان|اعلان|مثبت|تنبيه|index|forum|منتدى)\s*[:：]?\s*$", re.IGNORECASE
)

MIN_LETTERS = 5


def is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    for low, high in ARABIC_RANGES:
        if low <= cp <= high:
            return True
    return False


def clean_text(value: Any) -> str:
    """Normalize one post/title string, drop control chars and squeeze spaces."""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\u0640", "")  # tatweel
    text = CONTROL_RE.sub("", text)
    text = MARKER_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = SPACE_RE.sub(" ", text)
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def scrub_pii(text: str) -> str:
    """Remove URLs, e-mails, phone numbers and @handles."""
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)
    text = LONG_NUM_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def script_profile(text: str) -> tuple[int, int, int]:
    """Return ``(arabic_letters, latin_letters, letters)``."""
    arabic = latin = letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        if is_arabic_char(ch):
            arabic += 1
        elif ch.isascii():
            latin += 1
    return arabic, latin, letters


def arabizi_hits(text: str) -> int:
    """Count Latin tokens that look like Arabizi rather than tech/French."""
    hits = 0
    for token in TOKEN_RE.findall(text):
        if token.isdigit():
            continue
        if not any(ch in "3579" for ch in token):
            continue
        if TECH_TOKEN_RE.match(token):
            continue
        hits += 1
    return hits


def derja_word_hits(text: str) -> int:
    return sum(1 for token in TOKEN_RE.findall(text) if token.lower() in DERJA_WORDS)


def classify(text: str, arabic_ratio: float, arabizi_min: int) -> str:
    """Bucket a cleaned post: arabic | arabizi | latin | mixed | noise."""
    arabic, latin, letters = script_profile(text)
    if letters < MIN_LETTERS:
        return "noise"
    ratio = arabic / letters
    if ratio >= arabic_ratio:
        return "arabic"
    if ratio > 0.0 and arabic >= 8 and ratio >= arabic_ratio * 0.6:
        # Arabic-script post with French quotes / technical words mixed in.
        return "arabic"
    hits = arabizi_hits(text)
    if hits >= arabizi_min or derja_word_hits(text) >= 2:
        return "arabizi"
    if latin / letters >= 0.85:
        return "latin"
    return "mixed"


# --------------------------------------------------------------------------- indexing
def build_index(path: Path) -> tuple[dict[str, tuple[tuple[int, int], int]], dict[str, int]]:
    """Map thread_id -> ((post_count, chars), byte_offset) of its richest copy."""
    index: dict[str, tuple[tuple[int, int], int]] = {}
    stats = {"lines": 0, "bad_json": 0, "no_id": 0, "duplicate_lines": 0}

    with path.open("rb") as fh:
        offset = 0
        for raw in fh:
            start = offset
            offset += len(raw)
            stats["lines"] += 1
            line = raw.strip()
            if not line:
                continue
            try:
                doc = json.loads(line.decode("utf-8", "replace").lstrip("\ufeff"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                stats["bad_json"] += 1
                continue
            if not isinstance(doc, dict):
                stats["bad_json"] += 1
                continue

            thread_id = str(doc.get("thread_id") or "")
            if not thread_id:
                stats["no_id"] += 1
                continue

            posts = doc.get("posts") or []
            if not isinstance(posts, list):
                posts = []
            chars = sum(
                len(str(p.get("text") or ""))
                for p in posts
                if isinstance(p, dict)
            )
            score = (len(posts), chars)

            previous = index.get(thread_id)
            if previous is None:
                index[thread_id] = (score, start)
            else:
                stats["duplicate_lines"] += 1
                if score > previous[0]:
                    index[thread_id] = (score, start)

    return index, stats


# --------------------------------------------------------------------------- filtering
def keep_title(title: str, arabic_ratio: float, arabizi_min: int) -> bool:
    if not title:
        return False
    if NOISE_TITLE_RE.match(title):
        return False
    return classify(title, arabic_ratio, arabizi_min) in ("arabic", "arabizi")


def is_announcement(doc: dict[str, Any]) -> bool:
    title = clean_text(doc.get("title"))
    if ANNOUNCEMENT_RE.match(title):
        return True
    # Sticky/announcement labels are sometimes prefixed with decorations.
    return any(
        marker in title[:30]
        for marker in ("إعلان", "اعلان", "مثبت", "تنبيه")
    )


def collect_posts(
    doc: dict[str, Any],
    *,
    arabic_ratio: float,
    arabizi_min: int,
    min_post_chars: int,
    max_posts: int,
    max_chars: int,
    counters: dict[str, int],
) -> list[str]:
    """Clean, scrub, language-filter and cap the posts of one thread."""
    posts = doc.get("posts") or []
    if not isinstance(posts, list):
        return []

    kept: list[str] = []
    seen: set[str] = set()
    used_chars = 0

    for post in posts:
        if not isinstance(post, dict):
            continue
        counters["posts_total"] += 1
        text = scrub_pii(clean_text(post.get("text")))
        if "\ufffd" in text:
            counters["posts_corrupt"] += 1
            continue
        if len(text) < min_post_chars:
            counters["posts_short"] += 1
            continue
        if not any(ch.isalpha() for ch in text):
            counters["posts_noise"] += 1
            continue

        dedupe_key = SPACE_RE.sub(" ", text).lower()[:160]
        if dedupe_key in seen:
            counters["posts_repeat"] += 1
            continue

        category = classify(text, arabic_ratio, arabizi_min)
        if category not in ("arabic", "arabizi"):
            counters[f"posts_{category}"] += 1
            continue

        text = text.replace("\n", " ").strip()
        if len(text) < min_post_chars:
            counters["posts_short"] += 1
            continue

        if len(kept) >= max_posts:
            counters["posts_over_cap"] += 1
            continue
        if used_chars + len(text) > max_chars and kept:
            counters["posts_over_cap"] += 1
            continue

        seen.add(dedupe_key)
        kept.append(text)
        used_chars += len(text) + 8  # approximate marker overhead
        counters[f"posts_kept_{category}"] += 1

    return kept


def render_thread(forum: str, title: str, posts: list[str]) -> str:
    header = f"<|thread|> forum={forum}"
    if title:
        header += f" title={title}"
    lines = [header]
    lines.extend(f"<|post|> {post}" for post in posts)
    lines.append("<|end|>")
    return "\n".join(lines)


def is_validation(thread_id: str, created_at: str, args: argparse.Namespace) -> bool:
    if args.val_after and created_at and created_at >= args.val_after:
        return True
    if args.val_ratio <= 0:
        return False
    digest = hashlib.blake2b(thread_id.encode("utf-8"), digest_size=8).hexdigest()
    return (int(digest, 16) % 1_000_000) / 1_000_000 < args.val_ratio


# --------------------------------------------------------------------------- main pass
def build(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    meta_path = out_dir / "meta.json"

    log.info("Indexing %s (pass 1/2)", source)
    index, scan_stats = build_index(source)
    log.info(
        "Indexed %d unique threads from %d lines (%d bad JSON, %d duplicate lines)",
        len(index),
        scan_stats["lines"],
        scan_stats["bad_json"],
        scan_stats["duplicate_lines"],
    )

    counters: dict[str, int] = {
        "posts_total": 0,
        "posts_short": 0,
        "posts_noise": 0,
        "posts_corrupt": 0,
        "posts_repeat": 0,
        "posts_latin": 0,
        "posts_mixed": 0,
        "posts_arabic": 0,
        "posts_arabizi": 0,
        "posts_kept_arabic": 0,
        "posts_kept_arabizi": 0,
        "posts_over_cap": 0,
    }
    thread_counts = {
        "selected": 0,
        "skipped_announcement": 0,
        "skipped_short": 0,
        "skipped_language": 0,
        "threads_kept": 0,
        "train": 0,
        "val": 0,
        "val_capped": 0,
    }
    train_chars = val_chars = 0
    titles_kept = 0

    log.info("Rendering threads (pass 2/2)")
    with (
        source.open("rb") as fh,
        train_path.open("w", encoding="utf-8", newline="\n") as train_fh,
        val_path.open("w", encoding="utf-8", newline="\n") as val_fh,
    ):
        offset = 0
        for raw in fh:
            start = offset
            offset += len(raw)
            line = raw.strip()
            if not line:
                continue
            try:
                doc = json.loads(line.decode("utf-8", "replace").lstrip("\ufeff"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(doc, dict):
                continue

            thread_id = str(doc.get("thread_id") or "")
            entry = index.get(thread_id)
            if entry is None or entry[1] != start:
                continue  # duplicate copy; the richest one is processed elsewhere

            thread_counts["selected"] += 1
            if args.limit_threads and thread_counts["threads_kept"] >= args.limit_threads:
                break

            if args.drop_announcements and is_announcement(doc):
                thread_counts["skipped_announcement"] += 1
                continue

            posts = collect_posts(
                doc,
                arabic_ratio=args.arabic_ratio,
                arabizi_min=args.arabizi_min,
                min_post_chars=args.min_post_chars,
                max_posts=args.max_posts,
                max_chars=args.max_thread_chars,
                counters=counters,
            )
            if len(posts) < args.min_posts:
                thread_counts["skipped_short"] += 1
                continue

            body_chars = sum(len(post) for post in posts)
            if body_chars < args.min_chars:
                thread_counts["skipped_short"] += 1
                continue

            title = clean_text(doc.get("title"))
            if title and not keep_title(title, args.arabic_ratio, args.arabizi_min):
                title = ""
            if title:
                title = title.replace("\n", " ")
                titles_kept += 1

            forum = clean_text(doc.get("forum_name")) or clean_text(
                doc.get("forum_id")
            ) or "forum"
            forum = forum.replace("|", "/").replace("\n", " ")

            text = render_thread(forum, title, posts)
            record = {
                "id": thread_id,
                "text": text,
                "created_at": doc.get("created_at") or "",
                "forum": forum,
                "n_posts": len(posts),
                "chars": len(text),
            }

            created_at = str(doc.get("created_at") or "")
            val = is_validation(thread_id, created_at, args)
            if val and args.val_max_chars and val_chars >= args.val_max_chars:
                thread_counts["val_capped"] += 1
                val = False

            target = val_fh if val else train_fh
            target.write(json.dumps(record, ensure_ascii=False))
            target.write("\n")

            thread_counts["threads_kept"] += 1
            if val:
                thread_counts["val"] += 1
                val_chars += len(text)
            else:
                thread_counts["train"] += 1
                train_chars += len(text)

            if thread_counts["selected"] % args.progress_every == 0:
                log.info(
                    "scanned %d threads, kept %d (%d train / %d val)",
                    thread_counts["selected"],
                    thread_counts["threads_kept"],
                    thread_counts["train"],
                    thread_counts["val"],
                )

    estimated_tokens = {
        "train": round(train_chars / 2.5),
        "val": round(val_chars / 2.5),
    }
    meta = {
        "input": str(source),
        "settings": {key: value for key, value in vars(args).items()},
        "scan": scan_stats,
        "counts": {**counters, **thread_counts},
        "titles_kept": titles_kept,
        "outputs": {
            "train_file": str(train_path),
            "val_file": str(val_path),
            "train_threads": thread_counts["train"],
            "val_threads": thread_counts["val"],
            "train_chars": train_chars,
            "val_chars": val_chars,
        },
        "estimated_tokens_chars_over_2_5": estimated_tokens,
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log.info(
        "Done: %d threads kept (%d train / %d val), %.1f M chars, ~%.1f M tokens",
        thread_counts["threads_kept"],
        thread_counts["train"],
        thread_counts["val"],
        (train_chars + val_chars) / 1e6,
        (estimated_tokens["train"] + estimated_tokens["val"]) / 1e6,
    )
    log.info("Wrote %s, %s and %s", train_path, val_path, meta_path)
    log.info("Post buckets: %s", {k: v for k, v in counters.items() if v})
    return meta


# --------------------------------------------------------------------------- cli
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a Qwen continued-pretraining corpus from threads.jsonl"
    )
    parser.add_argument("--input", default="data/threads.jsonl")
    parser.add_argument("--out-dir", default="data/lm")
    parser.add_argument(
        "--min-posts",
        type=int,
        default=2,
        help="Minimum language-filtered posts per thread (default: 2)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=120,
        help="Minimum rendered body chars per thread (default: 120)",
    )
    parser.add_argument(
        "--min-post-chars",
        type=int,
        default=12,
        help="Minimum chars per post before it is considered (default: 12)",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=80,
        help="Maximum posts per thread, oldest first (default: 80)",
    )
    parser.add_argument(
        "--max-thread-chars",
        type=int,
        default=20000,
        help="Maximum body chars per thread (default: 20000)",
    )
    parser.add_argument(
        "--arabic-ratio",
        type=float,
        default=0.5,
        help="Arabic-letter share required to count a post as Arabic script",
    )
    parser.add_argument(
        "--arabizi-min",
        type=int,
        default=1,
        help="Digit-letter Arabizi tokens required to keep a Latin post",
    )
    parser.add_argument(
        "--drop-announcements",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop sticky/announcement threads (default: on)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Hash-based validation fraction by thread (default: 0.01)",
    )
    parser.add_argument(
        "--val-after",
        default=None,
        metavar="YYYY-MM-DD",
        help="Also put threads created on/after this date into validation",
    )
    parser.add_argument(
        "--val-max-chars",
        type=int,
        default=8_000_000,
        help="Cap validation chars; extra validation threads go to train",
    )
    parser.add_argument(
        "--limit-threads",
        type=int,
        default=0,
        help="Stop after N kept threads (smoke tests; 0 = all)",
    )
    parser.add_argument("--progress-every", type=int, default=20000)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if not Path(args.input).exists():
        log.error("Input file not found: %s", args.input)
        return 2
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
