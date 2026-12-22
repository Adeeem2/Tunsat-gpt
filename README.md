# tunGPT forum scraper

A polite, resumable scraper for the XenForo forums at **https://www.tunisia-sat.com/forums/**.
It can walk the **whole forum tree**, discover every thread, download every post page, and
write clean JSONL that is ready for dataset inspection and continued pretraining of a
Tunisian Derja language model (Arabic script **and** Arabizi).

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

## Whole-site crawl

The 50 conversational forums already produced ~362k threads. To expand to the rest of
the site, run the whole-site runner (it resumes and skips everything already done):

```powershell
# Foreground
.\run_crawl.cmd

# Or detach it and close the terminal
Start-Process cmd.exe -ArgumentList "/c","D:\PROJECT\tunGPT\run_crawl.cmd" `
  -WorkingDirectory "D:\PROJECT\tunGPT" -WindowStyle Hidden
```

`run_crawl.cmd` now runs `discover site --with-sitemap` (whole forum tree, then all
listing pages, then archived sitemap threads) followed by `scrape`. The original
targeted 50-forum flow is preserved in `run_crawl_forums.cmd` (it reads
`data/target_forums.txt`).

Progress:

```powershell
python -m scraper stats --db data\scraper.sqlite3
Get-Content data\crawl.log -Tail 20
```

Do **not** start a second crawler against the same DB/JSONL while one is running: the
JSONL is append-only and overlapping writers produce duplicate/interleaved lines (the
corpus builder tolerates them, but they waste space and time). `data/all_forums.csv`
lists every discovered forum id, name and URL for review.

---

## Commands

All flags can be placed after the sub-command, e.g.
`python -m scraper discover forum --forum 91 --delay 1.5`.

### `discover` — fill the frontier

```powershell
# The whole site: forum index -> every sub-forum -> every listing page.
# Writes data/all_forums.txt and data/all_forums.csv, then queues every thread.
python -m scraper discover site --with-sitemap

# Same walk, but stop after 100 forums (useful for a trial run)
python -m scraper discover site --max-forums 100

# Whole site via the sitemap index only (hundreds of thousands of threads, slow)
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

`discover site` reads the forum index, follows category → forum → sub-forum links
(`--depth`, default 4), and records every forum id in SQLite `meta` as well as
`data/all_forums.txt` / `.csv`. It skips forums already marked done, so the 50-forum
crawl you already finished is not repeated; it only adds the rest of the site and then
scrapes the new threads. `--with-sitemap` additionally queues archived threads that are
not reachable from the current listing pages (the sitemaps are large, so this adds time).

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

Rough numbers (measured on this scrape):

- The 50 conversational forums alone yielded ~362k threads / ~2.9M posts of raw JSONL.
- The full forum tree adds the remaining categories; expect well over a million threads
  if `--with-sitemap` is used. Budget multiple days at 0.15 s/request.

Practical advice: let discovery finish first, measure `data/threads.jsonl`, then scrape.
Long threads need one request per 20 posts, so budget for multi-page threads too.

---

## Corpus and training pipeline

The `export` command is fine for inspection, but the GPT-4chan-style training pipeline
uses a dedicated builder that excludes forum 66 (`English & French discussion`),
keeps posts from every other forum regardless of language, removes author
information, and scrubs common PII:

```powershell
# 1) Build the LM corpus (dedupe, PII scrub, forum-66 exclusion, render markers)
python tools/build_lm_corpus.py --input data\threads.jsonl --out-dir data\lm

# 2) On Kaggle (GPU): QLoRA continued pretraining of a Qwen base model
#    see training/README.md for exact commands and sizing
python training/train_cpt_qlora.py --model Qwen/Qwen3-4B-Base `
  --train-file data\lm\train.jsonl --val-file data\lm\val.jsonl `
  --output-dir out\qwen-tungpt-lora --seq-len 2048

# 3) Generate replies
python training/sample.py --model Qwen/Qwen3-4B-Base --adapter out\qwen-tungpt-lora `
  --forum "المنتدى العام" --post "..." --num-samples 3
```

The builder renders threads as `<|thread|> forum=... title=...`, one `<|post|> ...`
line per kept post, then `<|end|>`. Long threads are split into continuation chunks
with the same markers instead of truncating posts. Arabic-script, Arabizi, French,
English and mixed posts are all kept, except forum 66. See
`training/README.md` for filtering thresholds, the Kaggle setup, and model sizes that
fit a 16 GB T4/P100.

Corpus-specific tips:

- Avoid aggressive Arabic normalisation; dialectal spelling is signal.
- Announcements/stickies are dropped by default (`--no-drop-announcements` to keep them).
- The `chat` export is still useful for a later SFT stage: question-like titles end up as
  the user turn, replies as the assistant turn.
- Keep the scrape date and source URL in your dataset card for provenance.

---

## Project layout

```
scraper/
  cli.py        argparse commands
  discover.py   forum tree / sitemap / forum / file discovery
  crawl.py      thread crawler + worker pool
  fetcher.py    rate limit, retries, robots.txt
  parsers.py    XenForo HTML + sitemap XML parsing
  store.py      SQLite frontier and JSONL writer
  export.py     text/chat/sqlite exports
tools/
  build_lm_corpus.py   dedupe + forum-66 exclusion + PII scrub + chunking + markers
  enumerate_subforums.py
training/
  train_cpt_qlora.py   QLoRA continued pretraining (Kaggle)
  sample.py            reply generation / interactive REPL
  README.md            Kaggle setup and sizing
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
