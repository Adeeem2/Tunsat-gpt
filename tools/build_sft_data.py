#!/usr/bin/env python3
"""Build a clean chat/SFT conversation dataset from forum threads.

For each kept forum thread this script turns the first post (plus its title)
into a ``user`` message and picks the most useful reply as the ``assistant``
message.  It reuses the same cleaning rules as ``build_lm_corpus.py``:
announcements are dropped, forum 66 is excluded, quotes/markup/smilies/PII are
removed, boilerplate thank-you replies are filtered, and an Arabic-letter
ratio filter keeps the dataset focused on Arabic/Derja (while preserving mixed
Arabic/French/English posts).

Output records use the chat format understood by
``experiments/scratch_gpt/prepare_sft.py``::

    {"id": "...", "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}

Manually written or synthetic chats can be mixed in with ``--extra-chats``
(JSONL with ``messages`` or ``prompt``/``response`` fields).

Usage
-----
    python tools/build_sft_data.py --input data/threads.jsonl --out-dir data/sft
    python tools/build_sft_data.py --no-require-question --val-ratio 0.02
    python tools/build_sft_data.py --extra-chats data/sft/curated_chats.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Allow running as `python tools/build_sft_data.py` or importing as a module.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import build_lm_corpus as blc  # noqa: E402

log = logging.getLogger("build_sft_data")

DEFAULT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي من تونس، تجاوب بالدارجة التونسية أو بالعربية حسب لغة المستخدم، "
    "بطريقة واضحة ومفيدة."
)

QUESTION_MARKERS = (
    "?", "؟", "شنوة", "شنية", "شنو", "كيفاش", "كيف", "علاش", "لماذا", "هل", "وين",
    "فين", "وقتاش", "قداش", "شحال", "ماذا", "أي", "اي", "مشكلة", "مشكل", "مساعدة",
    "ساعد", "عاون", "استفسار", "استشارة", "نصيحة", "رايك", "رأيك", "رأيكم",
    "نحب", "حبيت", "أحب", "اريد", "أريد", "ممكن", "ارجو", "أرجو", "طلب",
    "سؤال", "قولولي", "تنصحوني", "help", "how", "what", "why", "where", "which",
    "when", "comment", "pourquoi", "besoin", "aide", "probleme", "problème",
    "est-ce", "qui", "quand", "combien", "cherche", "recherche", "conseil",
    "demande", "question", "svp", "please", "recommend", "advice",
)


def looks_like_question(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in QUESTION_MARKERS)


def truncate_chars(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;:-") + " …"


def normalize_text_key(text: str) -> str:
    return " ".join(blc.SPACE_RE.sub(" ", text).lower().split())[:160]


def read_extra_chats(path: Path, system_prompt: str | None) -> list[tuple[str, list[dict[str, str]]]]:
    """Read extra chat JSONL records into (id, messages) pairs."""
    out: list[tuple[str, list[dict[str, str]]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s:%d bad JSON, skipped", path, line_no)
                continue
            if not isinstance(doc, dict):
                continue
            raw_messages = doc.get("messages")
            messages: list[dict[str, str]] = []
            if isinstance(raw_messages, list):
                for item in raw_messages:
                    if not isinstance(item, dict):
                        continue
                    role = str(item.get("role") or "").strip().lower()
                    content = item.get("content")
                    if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                        continue
                    content = content.strip()
                    if content:
                        messages.append({"role": role, "content": content})
            else:
                user = doc.get("prompt", doc.get("question", doc.get("user")))
                assistant = doc.get("response", doc.get("answer", doc.get("assistant")))
                if isinstance(user, str) and user.strip() and isinstance(assistant, str) and assistant.strip():
                    system = doc.get("system")
                    if not (isinstance(system, str) and system.strip()):
                        system = system_prompt
                    if system:
                        messages.append({"role": "system", "content": str(system).strip()})
                    messages.append({"role": "user", "content": user.strip()})
                    messages.append({"role": "assistant", "content": assistant.strip()})

            if not any(m["role"] == "assistant" for m in messages):
                continue
            if system_prompt and not any(m["role"] == "system" for m in messages):
                messages.insert(0, {"role": "system", "content": system_prompt})
            record_id = str(doc.get("id") or f"extra-{line_no}")
            out.append((record_id, messages))
    return out


def build(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    meta_path = out_dir / "meta.json"

    log.info("Indexing %s (pass 1/2)", source)
    index, scan_stats = blc.build_index(source)
    log.info(
        "Indexed %d unique threads from %d lines (%d bad JSON, %d duplicate lines)",
        len(index), scan_stats["lines"], scan_stats["bad_json"], scan_stats["duplicate_lines"],
    )

    system_prompt = (args.system_prompt or "").strip() or None
    counters: dict[str, int] = {
        "selected": 0,
        "skipped_excluded_forum": 0,
        "skipped_announcement": 0,
        "skipped_language": 0,
        "skipped_short": 0,
        "skipped_no_answer": 0,
        "skipped_question_long": 0,
        "skipped_no_question": 0,
        "skipped_duplicate": 0,
        "examples_written": 0,
        "train_examples": 0,
        "val_examples": 0,
        "val_capped": 0,
        "extra_read": 0,
        "extra_written": 0,
    }
    q_chars = a_chars = 0
    global_seen: set[bytes] = set()
    train_fh = train_path.open("w", encoding="utf-8", newline="\n")
    val_fh = val_path.open("w", encoding="utf-8", newline="\n")

    def write_example(record_id: str, messages: list[dict[str, str]], source_name: str) -> None:
        nonlocal q_chars, a_chars
        is_val = False
        digest_hex = hashlib.blake2b(record_id.encode("utf-8"), digest_size=8).hexdigest()
        if args.val_ratio > 0:
            is_val = (int(digest_hex, 16) % 1_000_000) / 1_000_000 < args.val_ratio
        if is_val and args.val_max and counters["val_examples"] >= args.val_max:
            counters["val_capped"] += 1
            is_val = False
        record = {
            "id": record_id,
            "messages": messages,
            "source": source_name,
        }
        target = val_fh if is_val else train_fh
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
        counters["examples_written"] += 1
        if is_val:
            counters["val_examples"] += 1
        else:
            counters["train_examples"] += 1
        for msg in messages:
            if msg["role"] == "user":
                q_chars += len(msg["content"])
            elif msg["role"] == "assistant":
                a_chars += len(msg["content"])

    try:
        log.info("Extracting Q&A pairs (pass 2/2)")
        with source.open("rb") as fh:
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
                    continue

                counters["selected"] += 1
                if args.limit_threads and counters["examples_written"] >= args.limit_threads:
                    break
                if blc.is_excluded_forum(doc):
                    counters["skipped_excluded_forum"] += 1
                    continue
                if args.drop_announcements and blc.is_announcement(doc):
                    counters["skipped_announcement"] += 1
                    continue

                raw_posts = [p for p in (doc.get("posts") or []) if isinstance(p, dict)]
                if len(raw_posts) < 2:
                    counters["skipped_short"] += 1
                    continue

                # First post (plus title) is the user turn.  Allow a slightly
                # shorter first post than replies so short questions survive.
                first, reason = blc.clean_post_text(
                    raw_posts[0].get("text"),
                    min_chars=min(int(args.min_post_chars), 10),
                    max_chars=int(args.max_post_chars),
                    strip_quotes=True,
                    strip_smilies=True,
                    drop_boilerplate=True,
                )
                if reason is not None:
                    counters["skipped_short"] += 1
                    continue

                title = blc.clean_text(doc.get("title")).replace("\n", " ").strip()
                if title and title.lower() not in first[: len(title) + 40].lower():
                    question = f"{title}\n\n{first}"
                else:
                    question = first
                question = question.strip()
                if len(question) < args.min_question_chars:
                    counters["skipped_short"] += 1
                    continue
                if len(question) > args.max_question_chars:
                    counters["skipped_question_long"] += 1
                    continue

                cleaned: list[tuple[str, int, int]] = []  # reply text, reactions, order
                seen_thread: set[str] = {normalize_text_key(first)}
                for pos, post in enumerate(raw_posts[1:], 1):
                    text, reason = blc.clean_post_text(
                        post.get("text"),
                        min_chars=int(args.min_post_chars),
                        max_chars=int(args.max_post_chars),
                        strip_quotes=True,
                        strip_smilies=True,
                        drop_boilerplate=True,
                    )
                    if reason is not None:
                        continue
                    key = normalize_text_key(text)
                    if key in seen_thread:
                        continue
                    seen_thread.add(key)
                    reactions = post.get("reactions")
                    try:
                        reactions = int(reactions or 0)
                    except (TypeError, ValueError):
                        reactions = 0
                    cleaned.append((text, reactions, pos))

                if not cleaned:
                    counters["skipped_no_answer"] += 1
                    continue

                forum = blc.clean_text(doc.get("forum_name")) or blc.clean_text(doc.get("forum_id")) or "forum"
                if args.min_arabic_ratio > 0:
                    ratio = blc.arabic_letter_ratio(title, question, *[t for t, _, _ in cleaned])
                    if ratio < args.min_arabic_ratio:
                        counters["skipped_language"] += 1
                        continue
                if args.require_question and not looks_like_question(question):
                    counters["skipped_no_question"] += 1
                    continue

                # Pick a useful reply: prefer reactions, then earlier/longer replies.
                candidates: list[tuple[float, str]] = []
                for text, reactions, pos in cleaned:
                    if not (args.min_answer_chars <= len(text) <= args.max_answer_chars):
                        continue
                    if normalize_text_key(text)[:80] == normalize_text_key(question)[:80]:
                        continue
                    score = reactions * 500 + min(len(text), 800) + (80 if pos <= 3 else 0)
                    candidates.append((score, text))
                if not candidates:
                    counters["skipped_no_answer"] += 1
                    continue
                answer = max(candidates, key=lambda item: item[0])[1]

                dedupe_src = normalize_text_key(question) + "\x1f" + normalize_text_key(answer)
                digest = hashlib.blake2b(dedupe_src.encode("utf-8"), digest_size=8).digest()
                if digest in global_seen:
                    counters["skipped_duplicate"] += 1
                    continue
                global_seen.add(digest)

                messages: list[dict[str, str]] = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": question})
                messages.append({"role": "assistant", "content": answer})
                write_example(thread_id, messages, "forum")

                if args.progress_every and counters["selected"] % args.progress_every == 0:
                    log.info(
                        "scanned %d threads, wrote %d examples (%d train / %d val)",
                        counters["selected"], counters["examples_written"],
                        counters["train_examples"], counters["val_examples"],
                    )

        if args.extra_chats:
            extra_path = Path(args.extra_chats)
            if not extra_path.exists():
                raise SystemExit(f"--extra-chats not found: {extra_path}")
            log.info("Adding extra chats from %s", extra_path)
            for record_id, messages in read_extra_chats(extra_path, system_prompt):
                counters["extra_read"] += 1
                dedupe_src = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                digest = hashlib.blake2b(dedupe_src.encode("utf-8"), digest_size=8).digest()
                if digest in global_seen:
                    counters["skipped_duplicate"] += 1
                    continue
                global_seen.add(digest)
                write_example(record_id, messages, "extra")
                counters["extra_written"] += 1
    finally:
        train_fh.close()
        val_fh.close()

    total = counters["examples_written"]
    meta = {
        "input": str(source),
        "settings": vars(args),
        "system_prompt": system_prompt,
        "scan": scan_stats,
        "counts": counters,
        "averages": {
            "user_chars": round(q_chars / max(1, total), 1),
            "assistant_chars": round(a_chars / max(1, total), 1),
        },
        "outputs": {
            "train_file": str(train_path),
            "val_file": str(val_path),
            "train_examples": counters["train_examples"],
            "val_examples": counters["val_examples"],
        },
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info(
        "Done: %d examples (%d train / %d val), avg user %.0f chars, avg assistant %.0f chars",
        total, counters["train_examples"], counters["val_examples"],
        q_chars / max(1, total), a_chars / max(1, total),
    )
    log.info("Wrote %s, %s and %s", train_path, val_path, meta_path)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build clean chat/SFT conversations from threads.jsonl")
    p.add_argument("--input", default="data/threads.jsonl")
    p.add_argument("--out-dir", default="data/sft")
    p.add_argument("--extra-chats", default=None, help="optional JSONL of extra curated chats")
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--min-post-chars", type=int, default=25)
    p.add_argument("--max-post-chars", type=int, default=6000)
    p.add_argument("--min-question-chars", type=int, default=25)
    p.add_argument("--max-question-chars", type=int, default=1500)
    p.add_argument("--min-answer-chars", type=int, default=40)
    p.add_argument("--max-answer-chars", type=int, default=2500)
    p.add_argument("--min-arabic-ratio", type=float, default=0.20)
    p.add_argument(
        "--require-question",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only keep threads whose title/first post looks like a question/request (default: on; pass --no-require-question for all threads)",
    )
    p.add_argument("--drop-announcements", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--val-max", type=int, default=5000)
    p.add_argument("--limit-threads", type=int, default=0, help="smoke test: stop after N written examples")
    p.add_argument("--progress-every", type=int, default=20000)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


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
