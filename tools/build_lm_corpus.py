#!/usr/bin/env python3
"""Build a clean GPT-4chan-style continued-pretraining corpus from ``data/threads.jsonl``.

What this script does
---------------------
1. Streams the (possibly corrupt) append-only JSONL twice:
   pass 1 indexes the richest copy of every thread, pass 2 only parses that copy.
   This removes the duplicate / half-written lines left by earlier overlapping
   crawler runs without loading the corpus into memory.
2. Drops announcements, link dumps, very short threads, boilerplate-only replies
   (thanks/emoji/smiley-only posts), oversized posts, quote blocks, BBCode/media
   markup and near-empty noise.
3. Excludes forum 66 ("English & French discussion") entirely.  By default it
   also keeps the corpus focused on Arabic/Derja: threads whose Arabic-letter
   share is below ``--min-arabic-ratio`` (0.20) are skipped, while mixed
   Arabic/French/English posts are still kept.  Pass ``--min-arabic-ratio 0`` to
   keep every script anyway.
4. Removes author information completely (no usernames, no per-post author
   markers) and scrubs common PII (URLs, e-mails, phone numbers, @handles).
5. Renders each thread with the markers the training script expects::

       <|thread|> forum=<forum> title=<title>
       <|post|> first post
       <|post|> second post
       <|end|>

   Long threads are split into continuation chunks with the same header and
   end marker instead of dropping posts beyond the post/char limit.
6. Writes ``train.jsonl`` / ``val.jsonl`` plus ``meta.json`` with counts.
   The split is deterministic-hash based by default; ``--val-after`` adds a
   time-based hold-out (threads created on/after that date go to validation).
   All chunks of one thread always go to the same split.

Only the Python standard library is required, so it runs anywhere.

Usage
-----
    # clean fresh corpus (defaults: new out-dir data/lm_clean, min-post-chars 25,
    # boilerplate/quote/smiley cleaning, 20% Arabic-letter ratio, global post dedupe)
    python tools/build_lm_corpus.py

    python tools/build_lm_corpus.py --limit-threads 500 --out-dir data/lm_smoke
    python tools/build_lm_corpus.py --val-ratio 0.01 --val-after 2025-01-01
    python tools/build_lm_corpus.py --min-arabic-ratio 0   # keep all scripts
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
# Forum 66 is the English & French discussion forum; exclude it entirely.
EXCLUDED_FORUM_IDS = {"66"}
EXCLUDED_FORUM_NAMES = {"english & french discussion"}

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

# Cleanup patterns for noise left in scraped posts.
SMILIE_RE = re.compile(r":[A-Za-z0-9_+\-]{1,32}:")
BBCODE_QUOTE_RE = re.compile(r"\[quote(?:=[^\]]*)?\].*?\[/quote\]", re.IGNORECASE | re.DOTALL)
BBCODE_AME_RE = re.compile(r"\[ame[^\]]*\].*?\[/ame\]", re.IGNORECASE | re.DOTALL)
BBCODE_IMG_RE = re.compile(r"\[img[^\]]*\].*?\[/img\]", re.IGNORECASE | re.DOTALL)
BBCODE_TAG_RE = re.compile(r"\[/?[a-z]{1,12}(?:=[^\]]{0,300})?\]", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"</?[a-z][^>]{0,300}>", re.IGNORECASE)
QUOTE_LINE_RE = re.compile(r"^\s*>.*$", re.MULTILINE)
ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

ANNOUNCEMENT_RE = re.compile(
    r"^\s*(?:"
    r"إعلان|اعلان|مثبت|مثبّت|هام|تنبيه|تنويه|قوانين|قانون|تعليمات"
    r"|announcement|announcements|sticky|important|rules|read\s*me"
    r")\b",
    re.IGNORECASE,
)

# Words that, by themselves, make a short post a low-value thank-you/ack reply.
BOILERPLATE_WORDS_RAW = """
مشكور مشكورين مشكوره مشكورة شكرا شكراً شكر شكراا شكررا الف الفين
بارك الله فيك فيكي فيكم يبارك تبارك جزاك جزاكي خيرا خير
يعطيك يعطيكم الصحة الصحه العافية العافيه عافيه
اخي أختي اختي أخي العزيز العزيزة العزيزه الكريم الكريمه الغالي الغاليه
يا غالي غالية غاليه اخواني إخواني
على على الموضوع المواضيع المعلومة المعلومه المعلومات المعلومه المجهود المجهودات
الرد الردود ردك الرائع الرائعه الرائع رائع رائعه جميل جميله ممتاز ممتازه مبدع مبدعه
حلو حلوه تحفه روعه اكثر من المزيد مزيد التالق تالق جديد جديدك جديدكم
ننتظر بانتظار وفقك يوفقك تحياتي تحيات تقبل مرور مروري
سلام السلام عليكم salem salam saha sahha sahiti sahitek صحيت يعيشك يخليك
ربنا ربي يحميك يحميكم يحفظك يحفظكم تسلم تسلمي ايديك ايديكم ايدك عاشت عاشت
برشا بزاف واصل واصلو مبروك مبروكة برافو
merci beaucoup thank thanks thx you very much good job work nice cool super genial génial parfait excellent bien pour les des du et avec ce cette est un une top wow info infos information informations partage partager post topic sujet continue vraiment tres très oui non ok accord mabrouk bravo
و لا لا ما نعم
""".split()

BOILERPLATE_WORDS = {
    w
    for w in (
        unicodedata.normalize("NFKC", item).strip().lower()
        .replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ى", "ي").replace("ة", "ه")
        for item in BOILERPLATE_WORDS_RAW
    )
    if w
}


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


def strip_quotes_and_markup(text: str) -> str:
    """Remove quoted blocks, media/video embeds, HTML/BBCode tags and quote lines."""
    text = BBCODE_QUOTE_RE.sub(" ", text)
    text = BBCODE_AME_RE.sub(" ", text)
    text = BBCODE_IMG_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = QUOTE_LINE_RE.sub(" ", text)
    text = BBCODE_TAG_RE.sub(" ", text)
    return text


def normalize_for_boilerplate(text: str) -> str:
    """Lowercase, strip smilies/punctuation/diacritics and normalize Arabic letters."""
    text = SMILIE_RE.sub(" ", text).lower()
    text = re.sub(r"[^\w\u0600-\u06ff]+", " ", text)
    text = re.sub(r"[\u064b-\u0652\u0670]", "", text)
    text = (
        text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ى", "ي").replace("ة", "ه")
    )
    # Collapse long letter runs (مشكووووور -> مشكور) without changing normal doubles.
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    return SPACE_RE.sub(" ", text).strip()


def is_boilerplate(text: str) -> bool:
    """True for short thank-you / acknowledgement / smiley-only replies."""
    norm = normalize_for_boilerplate(text)
    if not norm:
        return True
    words = norm.split()
    if len(words) <= 10 and all(w in BOILERPLATE_WORDS or len(w) <= 2 for w in words):
        return True
    # e.g. "مشكور مشكور مشكور" or "merci merci merci"
    if len(set(words)) <= 2 and any(w in BOILERPLATE_WORDS for w in words):
        return True
    return False


def is_excluded_forum(doc: dict[str, Any]) -> bool:
    """True for forum 66 ("English & French discussion")."""
    if str(doc.get("forum_id") or "").strip() in EXCLUDED_FORUM_IDS:
        return True
    name = doc.get("forum_name")
    return isinstance(name, str) and name.strip().casefold() in EXCLUDED_FORUM_NAMES


def scrub_pii(text: str) -> str:
    """Remove URLs, e-mails, phone numbers and @handles."""
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)
    text = LONG_NUM_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def clean_post_text(
    value: Any,
    *,
    min_chars: int,
    max_chars: int = 0,
    strip_quotes: bool = True,
    strip_smilies: bool = True,
    drop_boilerplate: bool = True,
) -> tuple[str, str | None]:
    """Clean one post and return ``(text, reason)`` where reason is None if kept."""
    if not isinstance(value, str):
        return "", "empty"
    text = clean_text(value)
    if not text:
        return "", "empty"
    if strip_quotes:
        text = strip_quotes_and_markup(text)
    text = scrub_pii(text)
    if strip_smilies:
        text = SMILIE_RE.sub(" ", text)
    text = " ".join(line.strip() for line in text.splitlines() if line.strip())
    text = SPACE_RE.sub(" ", text).strip()
    if not text:
        return "", "empty"
    if "\ufffd" in text:
        return "", "corrupt"
    if max_chars and len(text) > max_chars:
        return "", "too_long"
    if len(text) < min_chars:
        return "", "short"
    if not any(ch.isalpha() for ch in text):
        return "", "noise"
    if drop_boilerplate and is_boilerplate(text):
        return "", "boilerplate"
    return text, None


def arabic_letter_ratio(*texts: str) -> float:
    """Share of Arabic letters among Arabic + Latin letters in ``texts``."""
    arabic = latin = 0
    for text in texts:
        arabic += len(ARABIC_LETTER_RE.findall(text))
        latin += len(LATIN_LETTER_RE.findall(text))
    total = arabic + latin
    return arabic / total if total else 0.0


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
    min_post_chars: int,
    max_post_chars: int = 0,
    strip_quotes: bool = True,
    strip_smilies: bool = True,
    drop_boilerplate: bool = True,
    dedupe_posts: bool = True,
    global_seen: set[bytes] | None = None,
    counters: dict[str, int],
) -> list[str]:
    """Clean, scrub, filter and dedupe every qualifying post of one thread."""
    posts = doc.get("posts") or []
    if not isinstance(posts, list):
        return []

    kept: list[str] = []
    seen: set[str] = set()
    if global_seen is None:
        global_seen = set()

    for post in posts:
        if not isinstance(post, dict):
            continue
        counters["posts_total"] += 1
        text, reason = clean_post_text(
            post.get("text"),
            min_chars=min_post_chars,
            max_chars=max_post_chars,
            strip_quotes=strip_quotes,
            strip_smilies=strip_smilies,
            drop_boilerplate=drop_boilerplate,
        )
        if reason is not None:
            counters[f"posts_{reason}"] = counters.get(f"posts_{reason}", 0) + 1
            continue

        dedupe_key = SPACE_RE.sub(" ", text).lower()[:160]
        if dedupe_key in seen:
            counters["posts_repeat"] += 1
            continue
        if dedupe_posts:
            digest = hashlib.blake2b(dedupe_key.encode("utf-8"), digest_size=8).digest()
            if digest in global_seen:
                counters["posts_duplicate_cross"] += 1
                continue
            global_seen.add(digest)

        seen.add(dedupe_key)
        kept.append(text)
        counters["posts_kept"] += 1

    return kept


def chunk_posts(
    posts: list[str], *, max_posts: int, max_chars: int
) -> list[list[str]]:
    """Split posts into continuation chunks without dropping any post."""
    if not posts:
        return []
    max_posts = max(1, max_posts)
    max_chars = max(1, max_chars)

    chunks: list[list[str]] = []
    current: list[str] = []
    used_chars = 0

    for post in posts:
        post_chars = len(post) + 9  # "<|post|> " prefix
        if current and (
            len(current) >= max_posts or used_chars + post_chars > max_chars
        ):
            chunks.append(current)
            current = []
            used_chars = 0
        current.append(post)
        used_chars += post_chars

    if current:
        chunks.append(current)

    # Avoid a tiny one-post tail when it still fits in the preceding chunk.
    if len(chunks) >= 2 and len(chunks[-1]) == 1:
        prev, tail = chunks[-2], chunks[-1]
        prev_chars = sum(len(post) + 9 for post in prev)
        tail_chars = len(tail[0]) + 9
        if len(prev) + 1 <= max_posts and prev_chars + tail_chars <= max_chars:
            prev.extend(chunks.pop())

    return chunks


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
        "posts_empty": 0,
        "posts_short": 0,
        "posts_noise": 0,
        "posts_corrupt": 0,
        "posts_too_long": 0,
        "posts_boilerplate": 0,
        "posts_repeat": 0,
        "posts_duplicate_cross": 0,
        "posts_kept": 0,
        "posts_written": 0,
    }
    thread_counts = {
        "selected": 0,
        "skipped_excluded_forum": 0,
        "skipped_announcement": 0,
        "skipped_language": 0,
        "skipped_short": 0,
        "threads_kept": 0,
        "threads_split": 0,
        "records_written": 0,
        "train": 0,
        "val": 0,
        "train_records": 0,
        "val_records": 0,
        "val_capped": 0,
    }
    train_chars = val_chars = 0
    titles_kept = 0
    global_seen_posts: set[bytes] = set()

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

            if is_excluded_forum(doc):
                thread_counts["skipped_excluded_forum"] += 1
                continue

            if args.drop_announcements and is_announcement(doc):
                thread_counts["skipped_announcement"] += 1
                continue

            posts = collect_posts(
                doc,
                min_post_chars=args.min_post_chars,
                max_post_chars=args.max_post_chars,
                strip_quotes=args.strip_quotes,
                strip_smilies=args.strip_smilies,
                drop_boilerplate=args.drop_boilerplate,
                dedupe_posts=args.dedupe_posts,
                global_seen=global_seen_posts,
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
            if title:
                title = title.replace("\n", " ")
                titles_kept += 1

            if args.min_arabic_ratio > 0:
                ratio = arabic_letter_ratio(title, *posts)
                if ratio < args.min_arabic_ratio:
                    thread_counts["skipped_language"] += 1
                    continue

            forum = clean_text(doc.get("forum_name")) or clean_text(
                doc.get("forum_id")
            ) or "forum"
            forum = forum.replace("|", "/").replace("\n", " ")

            chunks = chunk_posts(
                posts, max_posts=args.max_posts, max_chars=args.max_thread_chars
            )
            if len(chunks) > 1:
                thread_counts["threads_split"] += 1
            rendered = [render_thread(forum, title, chunk) for chunk in chunks]
            thread_chars = sum(len(text) for text in rendered)

            created_at = str(doc.get("created_at") or "")
            val = is_validation(thread_id, created_at, args)
            if (
                val
                and args.val_max_chars
                and val_chars + thread_chars > args.val_max_chars
            ):
                thread_counts["val_capped"] += 1
                val = False

            target = val_fh if val else train_fh
            n_parts = len(chunks)
            for part, (chunk, text) in enumerate(zip(chunks, rendered), 1):
                record = {
                    "id": f"{thread_id}#{part}" if n_parts > 1 else thread_id,
                    "thread_id": thread_id,
                    "part": part,
                    "n_parts": n_parts,
                    "text": text,
                    "created_at": doc.get("created_at") or "",
                    "forum": forum,
                    "n_posts": len(chunk),
                    "chars": len(text),
                }
                target.write(json.dumps(record, ensure_ascii=False))
                target.write("\n")
                counters["posts_written"] += len(chunk)
                thread_counts["records_written"] += 1

            thread_counts["threads_kept"] += 1
            if val:
                thread_counts["val"] += 1
                thread_counts["val_records"] += n_parts
                val_chars += thread_chars
            else:
                thread_counts["train"] += 1
                thread_counts["train_records"] += n_parts
                train_chars += thread_chars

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
        "excluded_forum_ids": sorted(EXCLUDED_FORUM_IDS),
        "excluded_forum_names": sorted(EXCLUDED_FORUM_NAMES),
        "scan": scan_stats,
        "counts": {**counters, **thread_counts},
        "titles_kept": titles_kept,
        "outputs": {
            "train_file": str(train_path),
            "val_file": str(val_path),
            "train_threads": thread_counts["train"],
            "val_threads": thread_counts["val"],
            "train_records": thread_counts["train_records"],
            "val_records": thread_counts["val_records"],
            "train_chars": train_chars,
            "val_chars": val_chars,
        },
        "estimated_tokens_chars_over_2_5": estimated_tokens,
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    log.info(
        "Done: %d threads kept, %d records written (%d train / %d val), "
        "%.1f M chars, ~%.1f M tokens",
        thread_counts["threads_kept"],
        thread_counts["records_written"],
        thread_counts["train_records"],
        thread_counts["val_records"],
        (train_chars + val_chars) / 1e6,
        (estimated_tokens["train"] + estimated_tokens["val"]) / 1e6,
    )
    log.info("Wrote %s, %s and %s", train_path, val_path, meta_path)
    log.info("Post buckets: %s", {k: v for k, v in counters.items() if v})
    log.info("Thread buckets: %s", {k: v for k, v in thread_counts.items() if v})
    return meta


# --------------------------------------------------------------------------- cli
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a clean pretraining corpus from threads.jsonl"
    )
    parser.add_argument("--input", default="data/threads.jsonl")
    parser.add_argument(
        "--out-dir",
        default="data/lm_clean",
        help="Output directory (default: data/lm_clean; old data/lm is left untouched)",
    )
    parser.add_argument(
        "--min-posts",
        type=int,
        default=2,
        help="Minimum kept posts per thread (default: 2)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=200,
        help="Minimum cleaned body chars per thread (default: 200)",
    )
    parser.add_argument(
        "--min-post-chars",
        type=int,
        default=25,
        help="Minimum cleaned chars per post (default: 25; drops one-line replies)",
    )
    parser.add_argument(
        "--max-post-chars",
        type=int,
        default=6000,
        help="Drop posts longer than this after cleaning (default: 6000; 0 = no limit)",
    )
    parser.add_argument(
        "--drop-boilerplate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop thank-you/ack/smiley-only posts (default: on)",
    )
    parser.add_argument(
        "--strip-quotes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip quoted blocks, media embeds, HTML/BBCode and > quote lines (default: on)",
    )
    parser.add_argument(
        "--strip-smilies",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove :smilie: codes like :besmellah2: or :1: (default: on)",
    )
    parser.add_argument(
        "--dedupe-posts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop exact duplicate post prefixes across the whole corpus (default: on)",
    )
    parser.add_argument(
        "--min-arabic-ratio",
        type=float,
        default=0.20,
        help="Skip threads whose Arabic-letter share is below this (default: 0.20; 0 = keep all)",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=80,
        help="Maximum posts per chunk; long threads are split (default: 80)",
    )
    parser.add_argument(
        "--max-thread-chars",
        type=int,
        default=20000,
        help="Maximum body chars per chunk; long threads are split (default: 20000)",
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
