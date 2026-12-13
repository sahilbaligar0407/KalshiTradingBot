"""Leaderboard adapter: dynamic Polymarket trader discovery (read-only).

**2026-11-15 migration.** Both surfaces below were retired with HTTP 410:
``data-api.polymarket.com/v1/leaderboard`` ("Data API v1 has been retired") and
``lb-api.polymarket.com`` ("Use https://data-api.polymarket.com/v2/leaderboard instead").
Everything now goes to ``/v2/leaderboard`` (contract: ``/v2/openapi.json``):

* params ``time_period`` (``day``|``week``|``month``|``all``, default ``day``),
  ``category`` (``overall`` or a Gamma category), ``sort_by`` (``PNL``|``VOLUME``),
  ``limit`` (first page only, max 1000) and an opaque ``cursor`` - there is no ``offset``;
* answer ``{"data": [{rank, user_id, user_name, pnl, volume, x_username, verified}],
  "pagination": {..., "next_cursor"}}``;
* ``time_period`` IS honoured (day/week/month boards are marked equity change, ``all`` is
  the realized lifetime ledger), so the old "legacy windows" time dimension is now served
  by v2 boards: ``get_legacy_profit``/``get_legacy_volume`` keep their names and the
  ``1d/7d/30d/all`` window labels, but query ``/v2/leaderboard``.

v2 rows are translated back to the v1 field names (``proxyWallet``, ``userName``,
``xUsername``, ``verifiedBadge``, ``vol``, ``amount``) so every caller keeps working.

The notes below describe the retired v1/legacy hosts and are kept for the record.

Queries both Polymarket leaderboard surfaces and dedupes by wallet:

* the official leaderboard (``data-api.polymarket.com/v1/leaderboard``), which accepts
  ``category`` + ``period`` + ``metric`` and is the richer of the two (usernames, X
  handles, verified badges), and
* the legacy leaderboard (``lb-api.polymarket.com``), which only accepts ``window`` (no
  category) but is a second, independent source of top wallets - useful because its
  ranking sometimes surfaces wallets the official board does not.

Live-probe findings (2026-09-04), recorded here because they change how this adapter
sweeps combinations:

* Official endpoint: ``category`` is validated server-side - an unknown value (e.g.
  ``bogus``) returns HTTP 400 ``{"error": "invalid category parameter"}``. The eight
  categories this module sweeps (``overall, crypto, sports, politics, economics,
  finance, weather, tech``) were all confirmed to return HTTP 200 with genuinely
  different top wallets per category (i.e. filtering really happens).
* **Corrected 2026-10-04:** the official endpoint's time and ranking parameters are
  ``timePeriod`` (``DAY``/``WEEK``/``MONTH``/``ALL``) and ``orderBy`` (``PNL``/``VOL``).
  ``period``/``metric`` were never its parameter names, so every call below fell back to
  the default, *today's* board - that is the whole reason they "did nothing".
  ``get_official`` now translates ``period``/``metric`` into the real names, pages are
  capped at 50 rows (``offset`` pages further), and ``get_top`` returns a top-N.
  The original (mistaken) observation, kept for the record: ``period`` and ``metric`` do
  **not** appear to change the response - ``period=day``, ``period=week``, ``period=month``, ``period=all`` and
  ``metric=pnl``, ``metric=vol``, ``metric=volume`` were all observed to return the
  identical top-N list (same ranks, same pnl figures) for a fixed category. An invalid
  value for either does not error either - it silently falls back to the same result.
  We still pass the requested ``period``/``metric`` through (in case Polymarket starts
  honoring them, and so a snapshot row records what was *asked for*), and we record
  every ``LeaderboardRow`` with the metric/period metadata the caller requested, but
  callers should not expect distinct numbers for `pnl` by period from this endpoint
  today - the underlying `pnl` figure is all-time regardless of `period`.
* Legacy endpoint: ``window`` is validated and *does* change the ranking - only
  ``1d``, ``7d``, ``30d`` and ``all`` were confirmed to return HTTP 200 with different
  top wallets per window; single-letter windows (``d``, ``w``, ``m``) return HTTP 400.
  It has no category dimension and no verified/X-handle fields.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from marketlab.adapters.base import Adapter, HttpAdapter, SourceHealth, SourceStatus
from marketlab.adapters.ratelimit import RateLimiter
from marketlab.clock import Clock
from marketlab.core.instruments import Category
from marketlab.logging import get_logger

log = get_logger(__name__)

#: Categories confirmed (2026-09-04) to be accepted by the official leaderboard.
OFFICIAL_CATEGORIES: tuple[str, ...] = (
    "overall", "crypto", "sports", "politics", "economics", "finance", "weather", "tech",
)
#: Periods requested; see module docstring - the API currently ignores this dimension.
OFFICIAL_PERIODS: tuple[str, ...] = ("day", "week", "month", "all")

#: The official host accepts `period`/`metric` and ignores them. These are the single
#: values `snapshot_all` sends so the request is well-formed; they carry no meaning, and
#: the resulting rows are labelled "ignored" rather than with these values.
OFFICIAL_CANONICAL_PERIOD = "all"
#: The official board's real parameter values (see the module docstring).
_TIME_PERIODS = {"day": "DAY", "week": "WEEK", "month": "MONTH", "all": "ALL"}
_ORDER_BY = {"pnl": "PNL", "vol": "VOL", "volume": "VOL"}
OFFICIAL_PAGE_SIZE = 50
#: v2 accepts up to 1000 rows on a first page.
V2_MAX_LIMIT = 1000
_V2_TIME_PERIODS = {"day": "day", "week": "week", "month": "month", "all": "all"}
_V2_SORT = {"pnl": "PNL", "vol": "VOLUME", "volume": "VOLUME"}
_LEGACY_WINDOW_TO_V2 = {"1d": "day", "7d": "week", "30d": "month", "all": "all"}


def _v2_rows(data: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Unwrap a v2 leaderboard page into v1-shaped rows plus the next cursor."""
    rows: list[Any] = []
    cursor: str | None = None
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        inner = data.get("data")
        if isinstance(inner, list):
            rows = inner
        pag = data.get("pagination")
        if isinstance(pag, dict) and pag.get("next_cursor"):
            cursor = str(pag["next_cursor"])
    out: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        row = dict(r)
        wallet = r.get("user_id") or r.get("proxy_wallet") or r.get("proxyWallet") or ""
        row.setdefault("proxyWallet", wallet)
        row.setdefault("userName", r.get("user_name") or "")
        row.setdefault("xUsername", r.get("x_username") or "")
        row.setdefault("verifiedBadge", bool(r.get("verified", False)))
        row.setdefault("vol", r.get("volume"))
        out.append(row)
    return out, cursor
OFFICIAL_CANONICAL_METRIC = "pnl"
#: Metrics requested; see module docstring - `vol` is only meaningful for `overall`
#: (and today isn't actually honored either), but we still sweep it for `overall`.
OFFICIAL_METRICS: tuple[str, ...] = ("pnl", "vol")

#: Windows confirmed (2026-09-04) to be accepted by the legacy leaderboard.
LEGACY_WINDOWS: tuple[str, ...] = ("1d", "7d", "30d", "all")

_CATEGORY_TO_ENUM: dict[str, Category] = {
    "overall": Category.OTHER,
    "crypto": Category.CRYPTO,
    "sports": Category.SPORTS,
    "politics": Category.POLITICS,
    "economics": Category.ECONOMICS,
    "finance": Category.FINANCE,
    "weather": Category.WEATHER,
    "tech": Category.TECH,
}


class LeaderboardRow(BaseModel):
    """One dated snapshot row: one wallet's rank in one category/period/metric combo."""

    model_config = ConfigDict(frozen=True)

    snapshot_time: datetime
    source: str  # "official" | "legacy"
    category: Category
    category_raw: str = ""
    period: str = ""
    metric: str = ""
    rank: int
    wallet: str
    username: str = ""
    x_username: str = ""
    verified: bool = False
    pnl: Decimal | None = None
    volume: Decimal | None = None


def _to_decimal_or_none(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except Exception:
        return None


class LeaderboardAdapter(Adapter):
    """Read-only client sweeping both Polymarket leaderboard surfaces."""

    name = "poly_leaderboard"

    def __init__(
        self,
        official_base_url: str,
        legacy_base_url: str,
        clock: Clock,
        *,
        rate_limiter: RateLimiter | None = None,
        timeout: float = 10.0,
        official_http: HttpAdapter | None = None,
        legacy_http: HttpAdapter | None = None,
    ) -> None:
        self._clock = clock
        # `settings.sources.poly_leaderboard` is the *full* endpoint URL
        # ("https://data-api.polymarket.com/v1/leaderboard"), but httpx's base_url +
        # empty-path joining round-trips through a 301 (it normalizes to a trailing
        # slash, which the origin then redirects away since `HttpAdapter` does not
        # follow redirects). Split origin from path ourselves so the real request path
        # is always non-empty and no redirect is ever involved.
        split = urlsplit(official_base_url)
        origin = f"{split.scheme}://{split.netloc}"
        path = split.path or "/v2/leaderboard"
        # v1 is retired (HTTP 410); quietly upgrade an old configured URL.
        self._official_path = path.replace("/v1/leaderboard", "/v2/leaderboard")
        self._official = official_http or HttpAdapter(
            origin, name="poly_leaderboard_official", timeout=timeout,
            rate_limiter=rate_limiter, clock=clock,
        )
        self._legacy = legacy_http or HttpAdapter(
            legacy_base_url, name="poly_leaderboard_legacy", timeout=timeout,
            rate_limiter=rate_limiter, clock=clock,
        )

    async def probe(self) -> SourceHealth:
        try:
            await self.get_official(category="overall", period="week", metric="pnl", limit=1)
        except Exception as exc:
            log.warning("poly_leaderboard_probe_failed", error=str(exc))
            health = self._official.health()
            return health.model_copy(update={"status": SourceStatus.DOWN, "detail": str(exc)})
        return self._official.health()

    async def close(self) -> None:
        await self._official.close()
        await self._legacy.close()

    def health(self) -> SourceHealth:
        return self._official.health()

    async def _v2_board(
        self, *, category: str, period: str, sort: str, n: int
    ) -> list[dict[str, Any]]:
        """The top ``n`` rows of one v2 board, following the cursor past 1000."""
        params = {
            "category": category.lower(),
            "time_period": _V2_TIME_PERIODS.get(period.lower(), period.lower()),
            "sort_by": sort,
            "limit": min(max(n, 1), V2_MAX_LIMIT),
        }
        data = await self._official.get_json(self._official_path, params=params)
        out, cursor = _v2_rows(data)
        while cursor and len(out) < n:
            # A cursor pins its board; restating params is unnecessary.
            data = await self._official.get_json(self._official_path, params={"cursor": cursor})
            page, cursor = _v2_rows(data)
            if not page:
                break
            out.extend(page)
        return out[:n]

    async def get_official(
        self,
        *,
        category: str = "overall",
        period: str = "week",
        metric: str = "pnl",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = await self._v2_board(
            category=category, period=period,
            sort=_V2_SORT.get(metric.lower(), metric.upper()), n=offset + limit,
        )
        return rows[offset:offset + limit]

    async def get_top(
        self, *, category: str = "overall", period: str = "all", metric: str = "pnl", n: int = 100
    ) -> list[dict[str, Any]]:
        """The top ``n`` of one board (one v2 request up to 1000 rows)."""
        return await self._v2_board(
            category=category, period=period, sort=_V2_SORT.get(metric.lower(), metric.upper()), n=n
        )

    async def _legacy_window(self, *, window: str, sort: str, limit: int) -> list[dict[str, Any]]:
        rows = await self._v2_board(
            category="overall", period=_LEGACY_WINDOW_TO_V2.get(window, window), sort=sort, n=limit
        )
        for r in rows:
            r.setdefault("amount", r.get("pnl") if sort == "PNL" else r.get("volume"))
        return rows

    async def get_legacy_profit(self, *, window: str = "30d", limit: int = 50) -> list[dict[str, Any]]:
        """Formerly ``lb-api /profit``; now the v2 PNL board for the matching window."""
        return await self._legacy_window(window=window, sort="PNL", limit=limit)

    async def get_legacy_volume(self, *, window: str = "30d", limit: int = 50) -> list[dict[str, Any]]:
        """Formerly ``lb-api /volume``; now the v2 VOLUME board for the matching window."""
        return await self._legacy_window(window=window, sort="VOLUME", limit=limit)

    def _rows_from_official(
        self, raw_rows: Sequence[dict[str, Any]], *, category: str, period: str, metric: str, now: datetime
    ) -> list[LeaderboardRow]:
        rows: list[LeaderboardRow] = []
        for r in raw_rows:
            try:
                rank = int(r.get("rank", 0))
            except (TypeError, ValueError):
                continue
            rows.append(
                LeaderboardRow(
                    snapshot_time=now,
                    source="official",
                    category=_CATEGORY_TO_ENUM.get(category, Category.OTHER),
                    category_raw=category,
                    period=period,
                    metric=metric,
                    rank=rank,
                    wallet=str(r.get("proxyWallet", "")),
                    username=str(r.get("userName", "")),
                    x_username=str(r.get("xUsername", "")),
                    verified=bool(r.get("verifiedBadge", False)),
                    pnl=_to_decimal_or_none(r.get("pnl")),
                    volume=_to_decimal_or_none(r.get("vol")),
                )
            )
        return rows

    def _rows_from_legacy(
        self, raw_rows: Sequence[dict[str, Any]], *, metric: str, window: str, now: datetime
    ) -> list[LeaderboardRow]:
        rows: list[LeaderboardRow] = []
        for idx, r in enumerate(raw_rows, start=1):
            amount = _to_decimal_or_none(r.get("amount"))
            rows.append(
                LeaderboardRow(
                    snapshot_time=now,
                    source="legacy",
                    category=Category.OTHER,  # legacy board has no category dimension
                    category_raw="overall",
                    period=window,
                    metric=metric,
                    rank=idx,
                    wallet=str(r.get("proxyWallet", "")),
                    username=str(r.get("name") or r.get("pseudonym") or ""),
                    pnl=amount if metric == "pnl" else None,
                    volume=amount if metric == "vol" else None,
                )
            )
        return rows

    async def snapshot_all(self, *, limit_per_board: int = 50) -> list[LeaderboardRow]:
        """One dated snapshot across every working category/period/metric combo (top
        ``limit_per_board`` each) on both leaderboard surfaces, deduped by wallet
        within each (category, period, metric) bucket - not globally, since the whole
        point is to preserve per-category rank context for trader discovery.

        Degrades gracefully: an individual combo that 400s/404s is logged and skipped
        rather than aborting the whole snapshot.
        """
        now = self._clock.now()
        rows: list[LeaderboardRow] = []

        # The official host validates `category` but SILENTLY IGNORES `period` and
        # `metric` - every value returns byte-identical rows (verified 2026-09-04, see
        # docs/FINDINGS.md #11). So we sweep categories only.
        #
        # Sweeping the ignored dimensions would store the same board 4-8 times per
        # category as though they were independent dated snapshots, which is a fabricated
        # sample size - the exact self-deception this project exists to prevent. The rows
        # are labelled period="ignored"/metric="ignored" so nothing downstream can mistake
        # them for a genuine time series. The real time dimension comes from the legacy
        # host below, whose `window` parameter is honoured.
        for category in OFFICIAL_CATEGORIES:
            try:
                raw = await self.get_official(
                    category=category,
                    period=OFFICIAL_CANONICAL_PERIOD,
                    metric=OFFICIAL_CANONICAL_METRIC,
                    limit=limit_per_board,
                )
            except Exception as exc:
                log.warning(
                    "poly_leaderboard_official_combo_failed",
                    category=category, error=str(exc),
                )
                continue
            rows.extend(
                self._rows_from_official(
                    # v2 honours time_period, so these rows are genuinely the all-time
                    # PNL board (they were labelled "ignored" while v1 ignored it).
                    raw, category=category, period=OFFICIAL_CANONICAL_PERIOD,
                    metric=OFFICIAL_CANONICAL_METRIC, now=now
                )
            )

        for window in LEGACY_WINDOWS:
            try:
                profit_raw = await self.get_legacy_profit(window=window, limit=limit_per_board)
            except Exception as exc:
                log.warning("poly_leaderboard_legacy_profit_failed", window=window, error=str(exc))
                profit_raw = []
            rows.extend(self._rows_from_legacy(profit_raw, metric="pnl", window=window, now=now))

            try:
                volume_raw = await self.get_legacy_volume(window=window, limit=limit_per_board)
            except Exception as exc:
                log.warning("poly_leaderboard_legacy_volume_failed", window=window, error=str(exc))
                volume_raw = []
            rows.extend(self._rows_from_legacy(volume_raw, metric="vol", window=window, now=now))

        return rows

    @staticmethod
    def dedupe_wallets(rows: Sequence[LeaderboardRow]) -> dict[str, LeaderboardRow]:
        """Best (lowest-rank) row seen per wallet across an entire snapshot - used by
        the discovery service to decide which wallets are worth a full history pull."""
        best: dict[str, LeaderboardRow] = {}
        for row in rows:
            if not row.wallet:
                continue
            current = best.get(row.wallet)
            if current is None or row.rank < current.rank:
                best[row.wallet] = row
        return best
