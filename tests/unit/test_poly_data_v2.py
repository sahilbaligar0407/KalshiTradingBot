"""Polymarket Data API v2 migration (v1 and lb-api were retired with HTTP 410, 2026-11)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from marketlab.adapters.polymarket_global.data_api import DataApiAdapter, v1_compat
from marketlab.adapters.polymarket_global.leaderboard import LeaderboardAdapter, _v2_rows
from marketlab.clock import SimulatedClock
from marketlab.signals.holdings import parse_position

START = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)


class _FakeHttp:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def get_json(self, path: str, params: dict[str, Any] | None = None, **_: Any) -> Any:
        self.calls.append((path, dict(params or {})))
        return self.pages[len(self.calls) - 1]

    async def close(self) -> None:
        return None


def _page(rows: list[dict[str, Any]], cursor: str | None) -> dict[str, Any]:
    return {"data": rows, "pagination": {"limit": len(rows), "offset": 0, "has_more": bool(cursor), "next_cursor": cursor}}


def test_v1_compat_maps_position_fields() -> None:
    row = v1_compat({
        "proxy_wallet": "0xabc", "condition_id": "0xc1", "token_id": "123", "current_size": 12.5,
        "avg_price": 0.4, "current_price": 0.55, "current_value": 6.875, "outcome_index": 1,
        "outcome": "Rays", "title": "Yankees vs. Rays", "end_date": "2026-11-20",
        "realized_pnl": -1.0, "total_size": 20.0, "last_event_at": 1794729379, "redeemable": False,
    })
    assert row["proxyWallet"] == "0xabc"
    assert row["conditionId"] == "0xc1"
    assert row["asset"] == "123"
    assert row["size"] == 12.5
    assert row["curPrice"] == 0.55
    assert row["totalBought"] == 20.0
    assert row["timestamp"] == 1794729379
    held = parse_position("0xabc", row)
    assert held is not None
    assert held.outcome_index == 1
    assert held.avg_price == Decimal("0.4")


def test_leaderboard_rows_translate_to_v1_names() -> None:
    rows, cursor = _v2_rows(_page([{"rank": 1, "user_id": "0xw", "user_name": "Theo4", "pnl": 10.0,
                                    "volume": 99.0, "x_username": "", "verified": True}], "c1"))
    assert cursor == "c1"
    assert rows[0]["proxyWallet"] == "0xw"
    assert rows[0]["userName"] == "Theo4"
    assert rows[0]["vol"] == 99.0
    assert rows[0]["verifiedBadge"] is True


async def test_get_top_follows_cursor_and_uses_v2_params() -> None:
    clock = SimulatedClock(START)
    http = _FakeHttp([
        _page([{"rank": i, "user_id": f"0x{i}"} for i in range(1, 4)], "next"),
        _page([{"rank": i, "user_id": f"0x{i}"} for i in range(4, 6)], None),
    ])
    lb = LeaderboardAdapter("https://data-api.polymarket.com/v1/leaderboard", "https://lb-api.polymarket.com",
                            clock, official_http=http, legacy_http=http)
    # A cursor page carries 3 rows here, as if the first page were capped.
    rows = await lb.get_top(category="overall", period="week", n=5)
    assert [r["proxyWallet"] for r in rows] == ["0x1", "0x2", "0x3", "0x4", "0x5"]
    path, params = http.calls[0]
    assert path == "/v2/leaderboard"  # an old v1 URL is upgraded
    assert params["time_period"] == "week"
    assert params["sort_by"] == "PNL"
    assert http.calls[1][1] == {"cursor": "next"}


async def test_closed_positions_come_from_v2_positions_closed() -> None:
    clock = SimulatedClock(START)
    http = _FakeHttp([_page([{"proxy_wallet": "0xw", "realized_pnl": 5.0, "total_size": 10.0,
                              "avg_price": 0.5, "last_event_at": 1794729379, "slug": "nfl-a-b-2026-11-15"}], None)])
    api = DataApiAdapter("https://data-api.polymarket.com", clock, http=http)  # type: ignore[arg-type]
    rows = await api.get_closed_positions("0xw", limit=200)
    path, params = http.calls[0]
    assert path == "/v2/positions"
    assert params["status"] == "CLOSED"
    assert params["limit"] == 200
    assert "offset" not in params
    assert rows[0]["realizedPnl"] == 5.0
    assert rows[0]["timestamp"] == 1794729379


async def test_value_unwraps_v2_envelope() -> None:
    clock = SimulatedClock(START)
    http = _FakeHttp([{"data": {"proxy_wallet": "0xw", "value": 961900.006}}])
    api = DataApiAdapter("https://data-api.polymarket.com", clock, http=http)  # type: ignore[arg-type]
    assert await api.get_value("0xw") == Decimal("961900.006")
