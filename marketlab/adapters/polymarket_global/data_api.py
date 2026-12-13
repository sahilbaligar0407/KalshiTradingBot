"""Data API adapter: public Polymarket trader intelligence (read-only).

``data-api.polymarket.com`` exposes wallet-level positions, activity and trade history
with no authentication required - this is the feed the copy-trading strategy family
watches. It is intelligence only: nothing here ever informs a Polymarket order, and the
follower simulation always trades the *equivalent Kalshi contract*.

``get_activity`` is the key feed for copy trading. Each row becomes a
:class:`~marketlab.core.events.TraderActionEvent` via ``normalize.normalize_activity``,
which stamps ``first_seen_time`` from the adapter's injected ``Clock`` - never from the
trade's own on-chain ``timestamp``. That distinction is the whole point of the
follower-latency experiment: a copy-trading strategy must only ever react to when *we*
observed a wallet's trade, not to the trade's true (and unknowable in real time,
ahead-of-observation) on-chain instant.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

from marketlab.adapters.base import Adapter, HttpAdapter, SourceHealth, SourceStatus
from marketlab.adapters.polymarket_global.normalize import normalize_activity
from marketlab.adapters.ratelimit import RateLimiter
from marketlab.clock import Clock
from marketlab.core.events import TraderActionEvent
from marketlab.logging import get_logger

log = get_logger(__name__)

#: Data API v1 (the unversioned ``/positions``, ``/closed-positions``, ``/activity``,
#: ``/trades``, ``/value`` routes) was retired with HTTP 410 (seen 2026-11-15:
#: ``{"error": "Data API v1 has been retired", "migration": ".../v2/"}``). v2 lives under
#: ``/v2``, wraps every answer in ``{"data": ..., "pagination": {...}}``, uses snake_case
#: fields, pages by opaque ``cursor`` only (no ``offset``), and serves closed positions
#: from ``/v2/positions?status=CLOSED``. Contract: data-api.polymarket.com/v2/openapi.json.
V2_PREFIX = "/v2"

#: v2 snake_case field -> the v1 camelCase name every downstream parser was written
#: against (signals/holdings.py, signals/copy_trader.py, signals/trader_analytics.py,
#: normalize.normalize_activity). Rows keep their v2 keys too.
_V1_ALIASES: dict[str, str] = {
    "proxy_wallet": "proxyWallet",
    "condition_id": "conditionId",
    "token_id": "asset",
    "outcome_index": "outcomeIndex",
    "avg_price": "avgPrice",
    "current_price": "curPrice",
    "current_value": "currentValue",
    "entry_cost_usdc": "initialValue",
    "unrealized_pnl": "cashPnl",
    "realized_pnl": "realizedPnl",
    "percent_pnl": "percentPnl",
    "percent_realized_pnl": "percentRealizedPnl",
    "total_pnl": "totalPnl",
    "total_size": "totalBought",
    "end_date": "endDate",
    "event_slug": "eventSlug",
    "event_id": "eventId",
    "negative_risk": "negativeRisk",
    "opposite_outcome": "oppositeOutcome",
    "opposite_token_id": "oppositeAsset",
    "usdc_size": "usdcSize",
    "transaction_hash": "transactionHash",
    "profile_image": "profileImage",
}


def v1_compat(row: Any) -> Any:
    """Return ``row`` with v1 camelCase aliases added next to its v2 keys."""
    if not isinstance(row, dict):
        return row
    out = dict(row)
    for v2_key, v1_key in _V1_ALIASES.items():
        if v2_key in row and v1_key not in out:
            out[v1_key] = row[v2_key]
    # v2 positions carry the *current* holding as `current_size`; v1 called it `size`.
    if "current_size" in row and "size" not in out:
        out["size"] = row["current_size"]
    # v1 closed positions exposed the close time as `timestamp`.
    if "last_event_at" in row and "timestamp" not in out:
        out["timestamp"] = row["last_event_at"]
    return out


def _as_list(data: Any) -> list[dict[str, Any]]:
    rows: Any = []
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        inner = data.get("data")
        if isinstance(inner, list):
            rows = inner
    return [v1_compat(r) for r in rows]


def _next_cursor(data: Any) -> str | None:
    if isinstance(data, dict):
        pag = data.get("pagination")
        if isinstance(pag, dict):
            cur = pag.get("next_cursor")
            return str(cur) if cur else None
    return None


class DataApiAdapter(Adapter):
    """Read-only client for Polymarket's public trader-intelligence Data API."""

    name = "poly_data"

    def __init__(
        self,
        base_url: str,
        clock: Clock,
        *,
        rate_limiter: RateLimiter | None = None,
        timeout: float = 10.0,
        http: HttpAdapter | None = None,
    ) -> None:
        self._clock = clock
        self._http = http or HttpAdapter(
            base_url, name=self.name, timeout=timeout, rate_limiter=rate_limiter, clock=clock
        )

    async def probe(self) -> SourceHealth:
        try:
            # An arbitrary, low-cost, always-answerable probe: value of a known wallet.
            await self._http.get_json(f"{V2_PREFIX}/status")
        except Exception as exc:
            log.warning("poly_data_api_probe_failed", error=str(exc))
            health = self._http.health()
            return health.model_copy(update={"status": SourceStatus.DOWN, "detail": str(exc)})
        return self._http.health()

    async def close(self) -> None:
        await self._http.close()

    def health(self) -> SourceHealth:
        return self._http.health()

    async def _get_rows(
        self, path: str, params: dict[str, Any], *, rows: int, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Rows ``offset .. offset+rows`` of a cursor-paged v2 route.

        v2 has no ``offset``; callers that still page by offset are served by walking
        the cursor. Filters are re-sent on every page, as the v2 contract requires
        (restating them is allowed; only contradicting the cursor is a 400).
        """
        want = offset + rows
        first = dict(params)
        first["limit"] = min(max(want, 1), 1000)
        data = await self._http.get_json(f"{V2_PREFIX}{path}", params=first)
        out = _as_list(data)
        cursor = _next_cursor(data)
        while cursor and len(out) < want:
            page_params = dict(params)
            page_params["cursor"] = cursor
            data = await self._http.get_json(f"{V2_PREFIX}{path}", params=page_params)
            page = _as_list(data)
            if not page:
                break
            out.extend(page)
            cursor = _next_cursor(data)
        return out[offset:want]

    async def get_positions(
        self,
        wallet: str,
        *,
        limit: int = 100,
        offset: int = 0,
        size_threshold: Decimal | None = None,
    ) -> list[dict[str, Any]]:
        """Open positions (v2 default ``status=OPEN``, which includes settled but
        unredeemed rows; each row echoes ``redeemable``)."""
        params: dict[str, Any] = {"user": wallet}
        if size_threshold is not None:
            # v2 replaced `sizeThreshold` with the filter_type/filter_amount pair.
            params["filter_type"] = "TOKENS"
            params["filter_amount"] = str(size_threshold)
        return await self._get_rows("/positions", params, rows=limit, offset=offset)

    async def get_closed_positions(self, wallet: str, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Resolved positions, newest first: realizedPnl, totalBought (shares), avgPrice,
        timestamp, slug. The realized track record TraderScore is computed from.

        v1 ``/closed-positions`` is gone; v2 serves the same book from
        ``/v2/positions?status=CLOSED`` (``last_event_at`` is the close time)."""
        params = {"user": wallet, "status": "CLOSED", "sort_by": "TIMESTAMP", "sort_direction": "DESC"}
        return await self._get_rows("/positions", params, rows=limit, offset=offset)

    async def get_activity(
        self,
        wallet: str,
        *,
        limit: int = 100,
        offset: int = 0,
        start_ts: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"user": wallet}
        if start_ts is not None:
            params["start"] = start_ts
        return await self._get_rows("/activity", params, rows=limit, offset=offset)

    async def iter_trader_actions(
        self,
        wallet: str,
        *,
        page_size: int = 100,
        max_pages: int | None = None,
        trades_only: bool = True,
    ) -> AsyncIterator[TraderActionEvent]:
        """Page through ``/activity`` and yield normalized :class:`TraderActionEvent`.

        ``trades_only`` (default True) filters out non-trade activity rows (rewards,
        yield, maker/taker rebates) that the Data API mixes into the same feed - those
        are not trader intent, so the copy-trading strategy family should not see them
        as actions to follow.
        """
        pages = 0
        params: dict[str, Any] = {"user": wallet}
        if trades_only:
            params["type"] = "TRADE"
        cursor: str | None = None
        while True:
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            else:
                page_params["limit"] = min(max(page_size, 1), 1000)
            data = await self._http.get_json(f"{V2_PREFIX}/activity", params=page_params)
            batch = _as_list(data)
            if not batch:
                return
            now = self._clock.now()
            for raw in batch:
                if trades_only and str(raw.get("type", "")).upper() != "TRADE":
                    continue
                yield normalize_activity(raw, now)
            cursor = _next_cursor(data)
            pages += 1
            if not cursor or (max_pages is not None and pages >= max_pages):
                return

    async def get_user_trades(
        self, wallet: str, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        return await self._get_rows("/trades", {"user": wallet}, rows=limit, offset=offset)

    async def get_market_trades(
        self, condition_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        return await self._get_rows("/trades", {"condition": condition_id}, rows=limit, offset=offset)

    async def get_value(self, wallet: str) -> Decimal | None:
        """Total portfolio value (USD) for ``wallet``, per ``GET /v2/value?user=``
        (``{"data": {"proxy_wallet": ..., "value": ...}}``)."""
        data = await self._http.get_json(f"{V2_PREFIX}/value", params={"user": wallet})
        candidates: list[Any] = []
        if isinstance(data, dict):
            inner = data.get("data")
            if isinstance(inner, dict):
                candidates.append(inner)
            elif isinstance(inner, list):
                candidates.extend(inner)
            candidates.append(data)
        elif isinstance(data, list):
            candidates.extend(data)
        for row in candidates:
            if isinstance(row, dict) and row.get("value") is not None:
                try:
                    return Decimal(str(row["value"]))
                except Exception:
                    return None
        return None
