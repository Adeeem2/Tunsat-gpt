"""Rate-limited HTTP fetching with retries and robots.txt support."""

from __future__ import annotations

import logging
import random
import threading
import time
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests

from .config import BASE_URL, DEFAULT_USER_AGENT

log = logging.getLogger(__name__)


class FetchError(RuntimeError):
    """Generic fetch failure after retries."""


class BlockedError(FetchError):
    """robots.txt, a login wall, or an explicit 401/403 blocked us."""


class NotFoundError(FetchError):
    """The URL returned 404."""


class Fetcher:
    """Thread-safe fetcher that spaces every request globally.

    ``delay`` is the minimum number of seconds between *any* two requests made by
    this process, regardless of concurrency. Lower it only if you know what you
    are doing.
    """

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        delay: float = 0.8,
        jitter: float = 0.4,
        timeout: float = 30.0,
        retries: int = 4,
        respect_robots: bool = True,
        base_url: str = BASE_URL,
    ) -> None:
        self.user_agent = user_agent
        self.delay = max(0.0, delay)
        self.jitter = max(0.0, jitter)
        self.timeout = timeout
        self.retries = max(0, retries)
        self.base_url = base_url

        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "ar,fr;q=0.8,en;q=0.6",
                "Accept-Encoding": "gzip, deflate",
            }
        )

        self._lock = threading.Lock()
        self._next_ok = 0.0
        self._robots: RobotFileParser | None = (
            self._load_robots() if respect_robots else None
        )

    # ------------------------------------------------------------------ robots
    def _load_robots(self) -> RobotFileParser:
        rp = RobotFileParser()
        rp.set_url(urljoin(self.base_url, "robots.txt"))
        try:
            self._throttle()
            resp = self._session.get(rp.url, timeout=self.timeout)
            if resp.ok:
                rp.parse(resp.text.splitlines())
            else:
                # Fail open: a missing robots.txt means no restrictions.
                rp.allow_all = True
        except requests.RequestException as exc:  # pragma: no cover - network
            log.warning("Could not read robots.txt (%s); continuing without it", exc)
            rp.allow_all = True
        return rp

    def allowed(self, url: str) -> bool:
        if self._robots is None:
            return True
        return self._robots.can_fetch(self.user_agent, url)

    # ------------------------------------------------------------------ throttle
    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_ok - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_ok = now + self.delay + random.uniform(0.0, self.jitter)

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            return None

    def _backoff(self, attempt: int, retry_after: float | None = None) -> None:
        base = min(60.0, float(2**attempt))
        sleep_for = base + random.uniform(0.0, 1.0)
        if retry_after is not None:
            sleep_for = max(sleep_for, retry_after)
        log.debug("Backing off %.1fs (attempt %d)", sleep_for, attempt + 1)
        time.sleep(sleep_for)

    # ------------------------------------------------------------------ get
    def get(self, url: str) -> requests.Response:
        if not self.allowed(url):
            raise BlockedError(f"robots.txt disallows {url}")

        last_error: str | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                resp = self._session.get(
                    url, timeout=self.timeout, allow_redirects=True
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    self._backoff(attempt)
                    continue
                raise FetchError(f"{url}: {last_error}") from exc

            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                raise NotFoundError(url)
            if resp.status_code in (401, 403):
                raise BlockedError(f"HTTP {resp.status_code} for {url}")
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                if attempt < self.retries:
                    retry_after = self._retry_after_seconds(
                        resp.headers.get("Retry-After")
                    )
                    self._backoff(attempt, retry_after)
                    continue
                raise FetchError(f"{url}: {last_error}")
            raise FetchError(f"HTTP {resp.status_code} for {url}")

        raise FetchError(f"{url}: {last_error or 'unknown error'}")

    def close(self) -> None:
        self._session.close()
