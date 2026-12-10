# tunGPT forum scraper

A polite, resumable scraper for the XenForo forums at **https://www.tunisia-sat.com/forums/**.
It discovers threads, downloads every post page, and writes clean JSONL that is ready for
dataset inspection and fine-tuning exports.

---

## ⚠️ Read this before you scrape

This project is technically capable of downloading the forum, but that does **not** mean you
are allowed to train a model on it.

- `https://www.tunisia-sat.com/forums/robots.txt` currently declares
  **`Content-Signal: ai-train=no`** and explicitly disallows major AI-training crawlers
  (GPTBot, ClaudeBot, CCBot, Google-Extended, …). The `User-agent: *` group still allows
  crawling, and this tool obeys `robots.txt` by default, but the content signal is an
  explicit reservation of rights for AI training under EU DSM Directive 2019/790, Art. 4.
- Forum posts are user-generated, copyrighted content. Many posts also contain personal
  data (names, phone numbers, addresses, photos).
- **Get written permission from the site owner before using the content to train or
  fine-tune a model.** You are responsible for complying with the site's terms, copyright
  law, and data-protection law (e.g. GDPR / Tunisian law 2004-63).

The defaults are intentionally conservative: honest User-Agent, global rate limit,
retry/backoff, `robots.txt` enforcement, no login, no bypasses. If a run is too slow,
lower `--delay` only after checking with the site operator.

---

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+ (tested on 3.12). Dependencies: `requests`, `beautifulsoup4`, `lxml`.

---

## Quick test (two threads)

```powershell
# 1) Queue the first listing page of forum 91 (المنتدى العام)
python -m scraper discover forum --forum 91 --pages 1

# 2) Download two of those threads, one page each
python -m scraper scrape --limit 2 --concurrency 1 --max-pages-per-thread 1

# 3) Inspect progress
python -m scraper stats
```

Output goes to `data/threads.jsonl`; state lives in `data/scraper.sqlite3`.

---

## Commands

All flags can be placed after the sub-command, e.g.
`python -m scraper discover forum --forum 91 --delay 1.5`.

### `discover` — fill the frontier

```powershell
# Whole site via the sitemap index (hundreds of thousands of threads, slow)
python -m scraper discover sitemap

# Only some sitemap parts, useful for sampling
python -m scraper discover sitemap --parts 1-10

# A forum and all of its listing pages (91 = المنتدى العام)
python -m scraper discover forum --forum 91

# A bounded slice of a forum
python -m scraper discover forum --forum 91 --pages 1-100

# Several forums at once
python -m scraper discover forum --forum 91 --forum 300 --pages 1-20

# A text file with one URL per line (thread URLs)
python -m scraper discover urls urls.txt
```

Sitemap discovery stores a cursor, so re-running it resumes instead of starting over
(`--no-resume` to ignore the cursor).

Forum discovery also stores a per-forum page cursor and a per-forum done flag, so an
interrupted run continues at the next page of the same forum. Listing pages are fetched
in parallel inside a single process (`--concurrency`, default 8); the page cursor is
still advanced strictly in order, so parallel fetching cannot skip a page. The global
delay still applies across all worker threads. Do not run two discovery processes on
the same state DB — they would fetch the same pages twice.

### `scrape` — download queued threads

```powershell
# Everything queued
python -m scraper scrape

# A bounded run
python -m scraper scrape --limit 500 --concurrency 4

# Only forum 91, drop one-liners, require some text
python -m scraper scrape --forum 91 --min-posts 2 --min-chars 200

# Cap very long threads at 20 pages
python -m scraper scrape --max-pages-per-thread 20
```

- Re-running the same command resumes: threads already marked `done` are skipped.
- `Ctrl+C` is safe; in-flight threads stay `pending`/`retry` and will be fetched again.
- Failed threads are retried up to `--max-attempts` (default 3), then marked `error`.
- Login-walled threads (HTTP 403 / login form) are marked `skipped`, not retried.
- `--forum` only matches threads whose forum id is already known, i.e. those queued by
  `discover forum`. Sitemap-discovered threads get their `forum_id` filled in after they
  are scraped, so filter by forum *before* scraping by using `discover forum`.

### `export` — build fine-tuning JSONL

```powershell
# Continued-pretraining style documents: {"id": "...", "text": "..."}
python -m scraper export --format text --out data/export/text.jsonl

# OpenAI-style chat records: {"id": "...", "messages": [...]}
python -m scraper export --format chat --out data/export/chat.jsonl --max-chars 8000

# Raw prose without author prefixes, only longer threads
python -m scraper export --format text --no-authors --min-posts 3 --with-meta

# A single queryable SQLite corpus (threads + posts + FTS index)
python -m scraper export --format sqlite --out data/export/corpus.sqlite3
```

The SQLite export creates:

- `threads(thread_id, url, title, forum_id, forum_name, author, created_at, scraped_at, page_count, post_count)`
- `posts(thread_id, post_id, post_number, author, user_id, posted_at, text, reactions)`
- `posts_fts` — an FTS5 full-text index over `posts.text` (if your Python has FTS5)

The exporter deduplicates by `thread_id` (it keeps the first occurrence), so an interrupted
and resumed scrape cannot pollute the final dataset.

### `stats` — frontier status

```powershell
python -m scraper stats
```

---

## Output schema

> **Where is the post text?** `data/scraper.sqlite3` is only the crawl *index*: thread id,
> URL, title, forum id, status, attempts, post count. It contains **no post bodies**.
> Post text and comments are written to `data/threads.jsonl` while scraping, and can be
> loaded into a queryable file with `export --format sqlite`.

`data/threads.jsonl` — one JSON object per thread (all pages merged):

```json
{
  "thread_id": "4532737",
  "url": "https://www.tunisia-sat.com/forums/threads/4532737/",
  "title": "امتحان سنة ثالثة ابتدائي فالفرنسية (شي يدوخ)",
  "forum_id": "91",
  "forum_name": "المنتدى العام",
  "author": "مواطن تونسي بالوراثة",
  "created_at": "2026-12-09T12:04:29+0100",
  "page_count": 1,
  "post_count": 4,
  "scraped_at": "2026-12-09T17:23:34+00:00",
  "posts": [
    {
      "post_id": "1059286274",
      "post_number": 1,
      "author": "مواطن تونسي بالوراثة",
      "user_id": "1185633",
      "posted_at": "2026-12-09T12:04:29+0100",
      "text": "هاذا امتحان أطفال ...",
      "reactions": 1
    }
  ]
}
```

Text extraction rules (configurable/editable in `scraper/parsers.py`):

- `<br>` becomes a newline; block elements become paragraph breaks.
- Quoted replies are **removed** by default (`--keep-quotes` to keep them).
- Scripts, styles, ads, image wrappers, attachments, and link previews are removed.
- Smilies become their alt text; images are dropped.
- Whitespace is normalised, but Arabic text is **not** normalised (no diacritic or
  letter folding) so dialectal features survive.

---

## Rate limiting and scale

`--delay` is the minimum spacing between **any two requests** made by the process
(default `0.8 s` plus up to `0.4 s` jitter). `--concurrency` overlaps network latency but
does not increase the global request rate.

Rough numbers:

- Forum 91 has ~620 listing pages × ~20 threads ≈ 12k threads.
- The sitemap index lists 38 files × up to 50k URLs; threads dominate the early files.
  Expect the full site to be in the hundreds of thousands to low millions of threads.
- At ~1 request/second, 100k pages is about 28 hours; 1M pages is about 12 days.
  Long threads need one request per 20 posts, so budget for multi-page threads too.

Practical advice: start with a few forums, measure the JSONL size, then scale.

---

## Fine-tuning tips for this corpus

- The content is Tunisian Arabic (Derja) mixed with French and Modern Standard Arabic.
  This is exactly what makes it valuable — avoid aggressive Arabic normalisation.
- Filter low-signal threads: `--min-posts 2 --min-chars 200`.
- Drop author labels with `--no-authors` if you want plain prose; keep them if you want
  `author: text` speaker structure.
- The `chat` export is deliberately simple: the thread title becomes the user turn and the
  replies become the assistant turn. For real instruction tuning, keep only question-like
  titles (e.g. those ending in `؟`) and use the best reply, not all replies.
- Deduplicate near-identical news posts before training.
- Redact emails, phone numbers, and other personal data before publishing a dataset.
- Keep the scrape date and source URL in your dataset card for provenance.

---

## Project layout

```
scraper/
  cli.py        argparse commands
  discover.py   sitemap / forum / file discovery
  crawl.py      thread crawler + worker pool
  fetcher.py    rate limit, retries, robots.txt
  parsers.py    XenForo HTML + sitemap XML parsing
  store.py      SQLite frontier and JSONL writer
  export.py     text/chat fine-tuning exports
tests/
  test_parsers.py
```

---

## Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Disclaimer

This tool is provided for research, archival, and interoperability purposes. The author
does not grant any rights to the scraped content. You are solely responsible for how you
use it, including obtaining permission from the site owner and complying with applicable
copyright, database, and privacy laws.
