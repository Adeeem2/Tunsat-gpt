"""HTML/XML parsing for the tunisia-sat XenForo 2.3 forums."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from .config import BASE_URL, POSTS_PER_PAGE

THREAD_ID_RE = re.compile(r"/threads/(?:[^/]*\.)?(\d+)")
FORUM_ID_RE = re.compile(r"/forums/(?:[^/]*\.)?(\d+)")


class ParseError(RuntimeError):
    """The page did not look like the expected XenForo page."""


class LoginRequired(ParseError):
    """A guest cannot view this page (login wall)."""


def make_soup(content: bytes | str) -> BeautifulSoup:
    # Passing bytes lets BeautifulSoup honour the page's <meta charset>.
    return BeautifulSoup(content, "lxml")


def clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def extract_thread_id(url: str) -> str | None:
    match = THREAD_ID_RE.search(urlparse(url).path or url)
    return match.group(1) if match else None


def extract_forum_id(url: str) -> str | None:
    match = FORUM_ID_RE.search(urlparse(url).path or url)
    return match.group(1) if match else None


def _next_url(soup: BeautifulSoup, page_url: str) -> str | None:
    for link in soup.find_all("link", rel=True):
        rel = link.get("rel") or []
        if "next" in rel and link.get("href"):
            return urljoin(page_url, link["href"])
    # Fallback: the visible pagination arrow.
    anchor = soup.select_one("a.pageNav-jump--next[href]")
    if anchor is not None:
        return urljoin(page_url, anchor["href"])
    return None


def _login_required(soup: BeautifulSoup) -> bool:
    if soup.select_one("article.message"):
        return False
    if soup.select_one("form[action*='/login/login']"):
        return True
    form = soup.select_one("form[action*='login'] input[name='login']")
    return form is not None


def _error_message(soup: BeautifulSoup) -> str | None:
    block = soup.select_one(".blockMessage--error")
    if block is None:
        return None
    return clean_text(block.get_text(" ")) or "unknown page error"


# --------------------------------------------------------------------------- threads
def extract_post_text(article: Tag, keep_quotes: bool = False) -> str:
    """Convert a post's rich-text body to clean plain text."""
    wrapper = article.select_one(".bbWrapper")
    if wrapper is None:
        return ""

    # Noise that carries no useful training text.
    for selector in (
        "script",
        "style",
        "noscript",
        "iframe",
        "ins.adsbygoogle",
        ".js-extraPhrases",
        ".bbImageWrapper",
        ".attachment",
        ".bbCodeBlock--unfurl",
    ):
        for node in wrapper.select(selector):
            node.decompose()

    if not keep_quotes:
        # Quoted replies duplicate text that appears earlier in the thread.
        for node in wrapper.select("blockquote"):
            node.decompose()

    for img in wrapper.select("img"):
        classes = " ".join(img.get("class") or [])
        alt = (img.get("alt") or "").strip()
        if ("smilie" in classes or "smiley" in classes) and alt:
            img.replace_with(alt)
        else:
            img.decompose()

    for br in wrapper.find_all("br"):
        br.replace_with("\n")

    # Turn block boundaries into line breaks without splitting inline markup.
    for block in wrapper.find_all(
        ["p", "div", "li", "tr", "td", "th", "pre", "h1", "h2", "h3", "h4", "h5", "h6"]
    ):
        block.append("\n")

    text = wrapper.get_text()
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _post_number(article: Tag) -> int | None:
    for anchor in article.select(".message-attribution-opposite a"):
        value = anchor.get_text(strip=True)
        if value.startswith("#") and value[1:].isdigit():
            return int(value[1:])
    return None


def parse_thread_page(
    content: bytes | str, page_url: str, keep_quotes: bool = False
) -> dict[str, Any]:
    soup = make_soup(content)

    if _login_required(soup):
        raise LoginRequired(page_url)

    articles = soup.select("article.message")
    if not articles:
        message = _error_message(soup)
        raise ParseError(message or f"No posts found at {page_url}")

    html_tag = soup.find("html")
    container_key = (html_tag.get("data-container-key") or "") if html_tag else ""
    forum_id = (
        container_key[5:]
        if container_key.startswith("node-")
        else extract_forum_id(page_url)
    )

    forum_name = None
    crumbs = soup.select("ul.p-breadcrumbs li")
    if crumbs:
        forum_name = clean_text(crumbs[-1].get_text(" ")) or None

    title_el = soup.select_one("h1.p-title-value")
    title = clean_text(title_el.get_text(" ")) if title_el else ""

    author_el = soup.select_one(".p-description a.username")
    author = clean_text(author_el.get_text(" ")) if author_el else None

    created_el = soup.select_one(".p-description time[datetime]")
    created_at = created_el.get("datetime") if created_el else None

    canonical_el = soup.select_one("link[rel='canonical']")
    canonical = canonical_el.get("href") if canonical_el else page_url
    canonical = re.sub(r"/page-\d+/?$", "/", canonical)

    posts: list[dict[str, Any]] = []
    for article in articles:
        if "message--post" not in (article.get("class") or []):
            continue

        post_id = article.get("data-content") or ""
        if post_id.startswith("post-"):
            post_id = post_id[5:]
        if not post_id:
            raw_id = article.get("id") or ""
            post_id = raw_id.replace("js-post-", "")

        name_link = article.select_one(".message-name a")
        post_author = article.get("data-author") or (
            clean_text(name_link.get_text(" ")) if name_link else None
        )
        user_id = name_link.get("data-user-id") if name_link else None

        time_el = article.select_one(".message-attribution time[datetime]") or article.select_one(
            "time[datetime]"
        )
        posted_at = time_el.get("datetime") if time_el else None

        text = extract_post_text(article, keep_quotes=keep_quotes)
        if not text:
            continue

        posts.append(
            {
                "post_id": post_id or None,
                "post_number": _post_number(article),
                "author": post_author,
                "user_id": user_id,
                "posted_at": posted_at,
                "text": text,
                "reactions": len(article.select(".reactionsBar .reaction")),
            }
        )

    thread_id = extract_thread_id(canonical) or extract_thread_id(page_url)
    if thread_id is None:
        raise ParseError(f"Could not determine thread id for {page_url}")

    return {
        "thread_id": thread_id,
        "url": canonical,
        "title": title,
        "forum_id": forum_id,
        "forum_name": forum_name,
        "author": author,
        "created_at": created_at,
        "posts": posts,
        "next_url": _next_url(soup, page_url),
    }


# --------------------------------------------------------------------------- forums
def parse_forum_page(content: bytes | str, page_url: str) -> dict[str, Any]:
    soup = make_soup(content)

    if _login_required(soup):
        raise LoginRequired(page_url)

    threads: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in soup.select(".structItem--thread"):
        link = None
        for candidate in item.select(".structItem-title a[href]"):
            if "/threads/" in candidate["href"]:
                link = candidate
                break
        if link is None:
            continue
        url = urljoin(page_url, link["href"]).split("#", 1)[0]
        thread_id = extract_thread_id(url)
        if not thread_id or thread_id in seen:
            continue
        seen.add(thread_id)

        time_el = item.select_one(".structItem-latestDate[datetime]") or item.select_one(
            ".structItem-startDate time[datetime]"
        )

        threads.append(
            {
                "thread_id": thread_id,
                "url": url,
                "title": clean_text(link.get_text(" ")) or None,
                "lastmod": time_el.get("datetime") if time_el else None,
            }
        )

    return {
        "threads": threads,
        "next_url": _next_url(soup, page_url),
        "forum_id": extract_forum_id(page_url),
        "last_page": _last_page(soup, page_url),
    }


def _last_page(soup: BeautifulSoup, page_url: str) -> int:
    """Best-effort last page number from the pagination widget."""
    last = 1
    for anchor in soup.select(
        ".pageNav-page a[href], .pageNavSimple-el--last[href], a.pageNav-jump--last[href]"
    ):
        match = re.search(r"/page-(\d+)", anchor["href"])
        if match:
            last = max(last, int(match.group(1)))
    if _next_url(soup, page_url):
        last = max(last, 2)
    return last


# --------------------------------------------------------------------------- forum tree
# `/forums/92/`, `/forums/forums/92/` and `/forums/travelling.92/` are forum pages.
# `/forums/travelling/` is the same forum without an id in the URL; we discover its
# id from `html[data-container-key="node-<id>"]` after fetching it.
_FORUM_PATH_RE = re.compile(r"^/forums/(?:forums/)?(?:[^/]+\.)?(\d+)/?$")
_SLUG_PATH_RE = re.compile(r"^/forums/([^/]+)/?$")

# Endpoints that live under /forums/ but are not forums.
_RESERVED_FORUM_SEGMENTS = {
    "forums",
    "threads",
    "members",
    "search",
    "whats-new",
    "tags",
    "categories",
    "link-forums",
    "attachments",
    "account",
    "login",
    "register",
    "lost-password",
    "misc",
    "online",
    "help",
    "rules",
    "sitemap",
    "find-threads",
    "post-thread",
    "conversations",
    "goto",
    "posts",
    "redirect",
    "index",
    "latest",
    "new-posts",
    "featured",
    "watched",
    "bookmarks",
    "news-feed",
    "alerts",
}


def _is_forum_path(path: str) -> bool:
    if _FORUM_PATH_RE.match(path):
        return True
    match = _SLUG_PATH_RE.match(path)
    return bool(match and match.group(1) not in _RESERVED_FORUM_SEGMENTS)


def _collect_forum_links(soup: BeautifulSoup, page_url: str) -> list[dict[str, Any]]:
    """All plausible forum links on a page, deduplicated by id or path."""
    links: list[dict[str, Any]] = []
    seen: set[str] = set()
    for anchor in soup.select("a[href]"):
        href = (anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        url = urljoin(page_url, href).split("#", 1)[0].split("?", 1)[0]
        parsed = urlparse(url)
        if not _is_forum_path(parsed.path):
            continue
        forum_id = extract_forum_id(url)
        key = forum_id or parsed.path.rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        links.append(
            {
                "forum_id": forum_id,
                "url": url,
                "name": clean_text(anchor.get_text(" ")) or None,
            }
        )
    return links


def parse_forum_node(content: bytes | str, page_url: str) -> dict[str, Any]:
    """Parse a forum page (or the forum index) for its id, name and child forums."""
    soup = make_soup(content)

    if _login_required(soup):
        raise LoginRequired(page_url)

    html_tag = soup.find("html")
    container_key = (html_tag.get("data-container-key") or "") if html_tag else ""
    forum_id = (
        container_key[5:]
        if container_key.startswith("node-")
        else extract_forum_id(page_url)
    )

    title_el = soup.select_one("h1.p-title-value")
    name = clean_text(title_el.get_text(" ")) if title_el else None

    children = _collect_forum_links(soup, page_url)
    if forum_id:
        children = [child for child in children if child["forum_id"] != forum_id]

    return {
        "forum_id": forum_id,
        "name": name,
        "url": page_url,
        "children": children,
    }


# --------------------------------------------------------------------------- sitemaps
_SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


def parse_sitemap(content: bytes) -> tuple[str, list[dict[str, str | None]]]:
    """Return ("index"|"urlset", [{"loc":..., "lastmod":...}, ...])."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(content)
    kind = root.tag.rsplit("}", 1)[-1]
    entries: list[dict[str, str | None]] = []
    for child in root:
        loc = child.findtext(_SITEMAP_NS + "loc")
        if not loc:
            continue
        entries.append(
            {"loc": loc.strip(), "lastmod": child.findtext(_SITEMAP_NS + "lastmod")}
        )
    if kind not in ("sitemapindex", "urlset"):
        raise ParseError(f"Unexpected sitemap root: {kind}")
    return ("index" if kind == "sitemapindex" else "urlset"), entries
