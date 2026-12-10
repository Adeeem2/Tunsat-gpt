"""Enumerate a forum and its sub-forums into data/target_forums.txt.

Usage: python tools/enumerate_subforums.py 91 89 409
"""

from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.tunisia-sat.com/forums/"
UA = "tunGPT-research-crawler/1.0 (permission granted by site admin)"
FORUM_RE = re.compile(r"/forums/(?:[^/]*\.)?(\d+)/?$")

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("subforums")


def main(roots: list[str]) -> int:
    session = requests.Session()
    session.headers["User-Agent"] = UA

    seen: dict[str, tuple[int, str, str]] = {}
    queue: list[tuple[str, int]] = [(root, 0) for root in roots]

    while queue:
        forum_id, depth = queue.pop(0)
        if forum_id in seen or depth > 2:
            continue
        url = urljoin(BASE, f"forums/{forum_id}/")
        try:
            response = session.get(url, timeout=30)
        except requests.RequestException as exc:
            log.warning("%s: %s", forum_id, exc)
            continue
        if response.status_code != 200:
            seen[forum_id] = (depth, url, f"HTTP {response.status_code}")
            continue

        soup = BeautifulSoup(response.content, "lxml")
        title = soup.select_one("h1.p-title-value")
        name = title.get_text(" ", strip=True) if title else "?"
        seen[forum_id] = (depth, url, name)
        log.info("%s  %s", forum_id, name)

        for anchor in soup.select('a[href*="/forums/"]'):
            match = FORUM_RE.search(anchor["href"])
            if match and match.group(1) not in seen:
                queue.append((match.group(1), depth + 1))
        time.sleep(0.5)

    out = Path("data/target_forums.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sorted(seen, key=int)) + "\n", encoding="utf-8")
    log.info("total forums: %d -> %s", len(seen), out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["91"]))
