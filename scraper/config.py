"""Static configuration for the tunisia-sat scraper."""

from __future__ import annotations

BASE_URL = "https://www.tunisia-sat.com/forums/"

# Be honest about who you are and how to contact you. Replace the URL/email.
DEFAULT_USER_AGENT = (
    "tunGPT-research-crawler/1.0 "
    "(+https://github.com/CHANGE_ME/tunGPT; contact: CHANGE_ME@example.com)"
)

# XenForo default. Only used as a fallback when a page does not expose post numbers.
POSTS_PER_PAGE = 20

DEFAULT_DB = "data/scraper.sqlite3"
DEFAULT_THREADS_OUT = "data/threads.jsonl"

# The site reserves AI-training rights in robots.txt (Content-Signal: ai-train=no).
# Keep this notice visible whenever the crawler starts.
AI_TRAINING_NOTICE = (
    "robots.txt declares 'Content-Signal: ai-train=no' for this site. "
    "Fine-tuning a model on this content may violate the site's terms and copyright. "
    "Get written permission from the site owner before training on scraped data."
)
