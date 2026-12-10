"""Small fixture-based tests for the HTML/XML parsers.

Run with: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from scraper.parsers import parse_forum_page, parse_sitemap, parse_thread_page

FORUM_HTML = b"""<!DOCTYPE html>
<html data-container-key="node-91"><head>
<link rel="canonical" href="https://www.tunisia-sat.com/forums/forums/91/">
<link rel="next" href="/forums/forums/91/page-2">
</head><body>
<div class="structItem structItem--thread">
  <div class="structItem-title">
    <a href="/forums/threads/123/">Thread One</a>
  </div>
  <time class="structItem-latestDate" datetime="2024-01-02T03:04:05+0100"></time>
</div>
<div class="structItem structItem--thread">
  <div class="structItem-title">
    <a href="/forums/threads/456/">Thread Two</a>
  </div>
</div>
</body></html>
"""

THREAD_HTML = b"""<!DOCTYPE html>
<html data-container-key="node-91"><head>
<link rel="canonical" href="https://www.tunisia-sat.com/forums/threads/123/">
<link rel="next" href="/forums/threads/123/page-2">
</head><body>
<h1 class="p-title-value">My Thread</h1>
<ul class="p-breadcrumbs">
  <li>Home</li>
  <li><span>General Forum</span></li>
</ul>
<div class="p-description">
  <a class="username" href="/forums/members/1/">alice</a>
  <time datetime="2024-01-01T00:00:00+0100"></time>
</div>
<article class="message message--post" data-author="alice" data-content="post-1">
  <header class="message-attribution"><time datetime="2024-01-01T00:00:00+0100"></time></header>
  <div class="message-attribution-opposite"><a href="#">#1</a></div>
  <div class="bbWrapper">Hello<br>world <b>bold</b>
    <script>ignore me</script>
    <blockquote>quoted text</blockquote>
    <img class="smilie" alt=":)">
  </div>
</article>
<article class="message message--post" data-author="bob" data-content="post-2">
  <div class="message-attribution"><time datetime="2024-01-01T01:00:00+0100"></time></div>
  <div class="bbWrapper">Reply</div>
</article>
</body></html>
"""


class ForumParserTests(unittest.TestCase):
    def test_threads_and_next_page(self) -> None:
        page = parse_forum_page(FORUM_HTML, "https://www.tunisia-sat.com/forums/forums/91/")
        self.assertEqual([t["thread_id"] for t in page["threads"]], ["123", "456"])
        self.assertEqual(page["threads"][0]["title"], "Thread One")
        self.assertEqual(page["forum_id"], "91")
        self.assertTrue(page["next_url"].endswith("/forums/91/page-2"))


class ThreadParserTests(unittest.TestCase):
    def test_metadata_and_posts(self) -> None:
        page = parse_thread_page(
            THREAD_HTML, "https://www.tunisia-sat.com/forums/threads/123/"
        )
        self.assertEqual(page["thread_id"], "123")
        self.assertEqual(page["title"], "My Thread")
        self.assertEqual(page["forum_id"], "91")
        self.assertEqual(page["forum_name"], "General Forum")
        self.assertEqual(page["author"], "alice")
        self.assertEqual(len(page["posts"]), 2)
        self.assertTrue(page["next_url"].endswith("/threads/123/page-2"))

    def test_text_extraction(self) -> None:
        page = parse_thread_page(
            THREAD_HTML, "https://www.tunisia-sat.com/forums/threads/123/"
        )
        first = page["posts"][0]
        self.assertEqual(first["post_number"], 1)
        self.assertEqual(first["author"], "alice")
        self.assertIn("Hello\nworld bold", first["text"])
        self.assertIn(":)", first["text"])
        self.assertNotIn("quoted text", first["text"])
        self.assertNotIn("ignore me", first["text"])

    def test_keep_quotes(self) -> None:
        page = parse_thread_page(
            THREAD_HTML,
            "https://www.tunisia-sat.com/forums/threads/123/",
            keep_quotes=True,
        )
        self.assertIn("quoted text", page["posts"][0]["text"])


class SitemapTests(unittest.TestCase):
    def test_sitemap_index(self) -> None:
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <sitemap><loc>https://example.com/sitemap-1.xml</loc></sitemap>
        </sitemapindex>"""
        kind, entries = parse_sitemap(xml)
        self.assertEqual(kind, "index")
        self.assertEqual(entries[0]["loc"], "https://example.com/sitemap-1.xml")

    def test_urlset(self) -> None:
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://example.com/threads/1/</loc>
          <lastmod>2024-01-01</lastmod></url>
        </urlset>"""
        kind, entries = parse_sitemap(xml)
        self.assertEqual(kind, "urlset")
        self.assertEqual(entries[0]["lastmod"], "2024-01-01")


if __name__ == "__main__":
    unittest.main()
