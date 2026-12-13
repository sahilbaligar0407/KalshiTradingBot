"""One shared async HTTP client with per-host pacing and retries."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

log = logging.getLogger("copylab.net")


class Pacer:
    """At most ``rate`` requests per second, smoothed."""

    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / rate
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


class Net:
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(40.0, connect=15.0),
            headers={"User-Agent": "copylab/1.0 (paper research)"},
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20),
        )
        self.pacers = {
            "data-api.polymarket.com": Pacer(15.0),
            "api.elections.kalshi.com": Pacer(12.0),
        }
        self.errors = 0

    async def get_json(self, url: str, params: dict[str, Any] | None = None, *, tries: int = 5) -> Any:
        host = httpx.URL(url).host
        pacer = self.pacers.get(host)
        for attempt in range(tries):
            if pacer:
                await pacer.wait()
            try:
                r = await self.client.get(url, params=params)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = float(r.headers.get("retry-after") or 0) or 2.0 * (attempt + 1)
                    await asyncio.sleep(min(wait, 30))
                    continue
                log.warning("http %s %s %s", r.status_code, url, r.text[:200])
                self.errors += 1
                return None
            except (httpx.HTTPError, ValueError) as exc:
                await asyncio.sleep(2.0 * (attempt + 1))
                last = exc
        self.errors += 1
        log.warning("http gave up %s %s", url, locals().get("last"))
        return None

    async def post_json(
        self, url: str, body: dict[str, Any], headers: dict[str, str], *, tries: int = 3, timeout: float = 60.0
    ) -> tuple[int, Any]:
        for attempt in range(tries):
            try:
                r = await self.client.post(url, json=body, headers=headers, timeout=timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    await asyncio.sleep(float(r.headers.get("retry-after") or 0) or 1.5 * (attempt + 1))
                    continue
                try:
                    return r.status_code, r.json()
                except ValueError:
                    return r.status_code, None
            except httpx.HTTPError:
                await asyncio.sleep(1.5 * (attempt + 1))
        return 0, None

    async def close(self) -> None:
        await self.client.aclose()
