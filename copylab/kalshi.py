"""Kalshi public market data (no auth): catalogue, quotes, order books, settlement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from copylab.config import KALSHI, SETTINGS
from copylab.net import Net


@dataclass
class KMarket:
    ticker: str
    event_ticker: str
    series: str
    event_title: str
    title: str
    yes_sub: str
    rules: str
    close_time: str
    category: str
    status: str

    @property
    def text(self) -> str:
        return f"{self.event_title} | {self.title} | {self.yes_sub} | {self.rules[:300]}"


def parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


async def catalogue(net: Net) -> list[KMarket]:
    out: list[KMarket] = []
    cursor = None
    for _ in range(400):
        p: dict[str, Any] = {"status": "open", "with_nested_markets": "true", "limit": 200}
        if cursor:
            p["cursor"] = cursor
        j = await net.get_json(f"{KALSHI}/events", p)
        if j is None:
            break
        for e in j.get("events") or []:
            for m in e.get("markets") or []:
                t = str(m.get("ticker") or "")
                if not t or t.startswith("KXMVE"):
                    continue
                out.append(
                    KMarket(
                        ticker=t,
                        event_ticker=str(e.get("event_ticker") or ""),
                        series=str(e.get("series_ticker") or ""),
                        event_title=str(e.get("title") or ""),
                        title=str(m.get("title") or ""),
                        yes_sub=str(m.get("yes_sub_title") or ""),
                        rules=str(m.get("rules_primary") or "")[:800],
                        close_time=str(m.get("expected_expiration_time") or m.get("close_time") or ""),
                        category=str(e.get("category") or ""),
                        status=str(m.get("status") or ""),
                    )
                )
        cursor = j.get("cursor")
        if not cursor:
            break
    return out


@dataclass
class Quote:
    ticker: str
    status: str
    result: str
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    close_time: str

    def ask(self, side: str) -> float | None:
        return self.yes_ask if side == "yes" else self.no_ask

    def bid(self, side: str) -> float | None:
        return self.yes_bid if side == "yes" else self.no_bid


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


async def quotes(net: Net, tickers: list[str]) -> dict[str, Quote]:
    out: dict[str, Quote] = {}
    uniq = sorted(set(tickers))
    for i in range(0, len(uniq), 100):
        chunk = uniq[i : i + 100]
        j = await net.get_json(f"{KALSHI}/markets", {"tickers": ",".join(chunk), "limit": 100})
        for m in (j or {}).get("markets") or []:
            out[m["ticker"]] = Quote(
                ticker=m["ticker"],
                status=str(m.get("status") or ""),
                result=str(m.get("result") or ""),
                yes_bid=_f(m.get("yes_bid_dollars")),
                yes_ask=_f(m.get("yes_ask_dollars")),
                no_bid=_f(m.get("no_bid_dollars")),
                no_ask=_f(m.get("no_ask_dollars")),
                close_time=str(m.get("expected_expiration_time") or m.get("close_time") or ""),
            )
    return out


async def asks_book(net: Net, ticker: str) -> dict[str, list[tuple[float, float]]] | None:
    """Ask ladders for both sides, best first. Kalshi publishes bids only: a YES ask at p
    is a NO bid at 1-p."""
    j = await net.get_json(f"{KALSHI}/markets/{ticker}/orderbook")
    if j is None:
        return None
    ob = j.get("orderbook_fp") or j.get("orderbook") or {}
    yes_bids = [(float(p), float(q)) for p, q in (ob.get("yes_dollars") or [])]
    no_bids = [(float(p), float(q)) for p, q in (ob.get("no_dollars") or [])]
    return {
        "yes": sorted(((round(1 - p, 4), q) for p, q in no_bids), key=lambda x: x[0]),
        "no": sorted(((round(1 - p, 4), q) for p, q in yes_bids), key=lambda x: x[0]),
    }


def fee(contracts: float, price: float) -> float:
    """Kalshi taker fee: 7% x C x P x (1-P), rounded up to the cent."""
    raw = SETTINGS.kalshi_fee_rate * contracts * price * (1 - price)
    return math.ceil(raw * 100 - 1e-9) / 100


def walk(levels: list[tuple[float, float]], budget: float, limit_price: float = 0.99) -> tuple[float, float]:
    """Whole contracts bought with ``budget`` (fee included) walking the ask ladder.
    Returns (contracts, cost before fee)."""
    qty = 0.0
    cost = 0.0
    for price, size in levels:
        if price > limit_price:
            break
        room = math.floor(size)
        while room > 0:
            # Buy as many as fit at this level, fee recomputed on the running total.
            take = room
            while take > 0 and cost + take * price + fee(qty + take, (cost + take * price) / (qty + take)) > budget:
                take = take // 2 if take > 1 else 0
            if take == 0:
                return qty, cost
            qty += take
            cost += take * price
            room -= take
    return qty, cost


def days_until(ts: str, now: datetime | None = None) -> float | None:
    t = parse_ts(ts)
    if t is None:
        return None
    now = now or datetime.now(UTC)
    return (t - now).total_seconds() / 86400
