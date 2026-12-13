"""Polymarket Data API v2 (read-only): leaderboards, wallet books, track records.

v1 (``/positions``, ``/closed-positions``, ``/v1/leaderboard``) was retired in late 2026;
v2 wraps everything in ``{"data": ..., "pagination": {"next_cursor": ...}}`` and pages
by cursor only.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any

from copylab.config import POLY_DATA, SETTINGS
from copylab.net import Net


@dataclass
class Holding:
    wallet: str
    condition_id: str
    outcome_index: int
    title: str
    outcome: str
    opposite_outcome: str
    end_date: str
    slug: str
    event_slug: str
    size: float
    avg_price: float
    cur_price: float
    value: float
    first_entry_at: int


@dataclass
class WalletBook:
    wallet: str
    name: str = ""
    ranks: dict[str, int] = field(default_factory=dict)
    open: list[Holding] = field(default_factory=list)
    # Settled-but-unredeemed rows (winners at 1, losers at 0): part of the track record.
    settled: list[dict[str, Any]] = field(default_factory=list)
    ok: bool = True


async def leaderboard(net: Net, period: str, n: int) -> list[dict[str, Any]]:
    j = await net.get_json(f"{POLY_DATA}/leaderboard", {"time_period": period, "sort_by": "PNL", "limit": n})
    return list((j or {}).get("data") or [])[:n]


async def _paged(net: Net, params: dict[str, Any], cap: int) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    cursor = None
    while True:
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        j = await net.get_json(f"{POLY_DATA}/positions", p)
        if j is None:
            return rows, False
        rows.extend(j.get("data") or [])
        cursor = (j.get("pagination") or {}).get("next_cursor")
        if not cursor or len(rows) >= cap:
            return rows, True


def _holding(wallet: str, x: dict[str, Any]) -> Holding:
    return Holding(
        wallet=wallet,
        condition_id=str(x.get("condition_id") or ""),
        outcome_index=int(x.get("outcome_index") or 0),
        title=str(x.get("title") or ""),
        outcome=str(x.get("outcome") or ""),
        opposite_outcome=str(x.get("opposite_outcome") or ""),
        end_date=str(x.get("end_date") or ""),
        slug=str(x.get("slug") or ""),
        event_slug=str(x.get("event_slug") or ""),
        size=float(x.get("current_size") or 0),
        avg_price=float(x.get("avg_price") or 0),
        cur_price=float(x.get("current_price") or 0),
        value=float(x.get("current_value") or 0),
        first_entry_at=int(x.get("first_entry_at") or 0),
    )


async def wallet_book(net: Net, wallet: str) -> WalletBook:
    book = WalletBook(wallet=wallet)
    rows, ok = await _paged(
        net, {"user": wallet, "limit": 1000, "status": "OPEN"}, SETTINGS.max_positions_per_wallet_fetch
    )
    book.ok = ok
    for x in rows:
        if x.get("redeemable") or str(x.get("status")) != "OPEN":
            book.settled.append(x)
            continue
        price = float(x.get("current_price") or 0)
        if not (0.01 < price < 0.99) or x.get("outcome_index") in (None, 999):
            continue
        book.open.append(_holding(wallet, x))
    return book


async def snapshot_books(net: Net, extra_wallets: list[str] = ()) -> tuple[dict[str, WalletBook], dict[str, dict[str, int]]]:
    """Top-N of every board, then every listed wallet's open book."""
    boards: dict[str, dict[str, int]] = {}
    names: dict[str, str] = {}
    lists = await asyncio.gather(*(leaderboard(net, b, SETTINGS.top_n) for b in SETTINGS.boards))
    for b, rows in zip(SETTINGS.boards, lists):
        boards[b] = {}
        for i, r in enumerate(rows):
            w = str(r.get("user_id") or "").lower()
            if w:
                boards[b][w] = int(r.get("rank") or i + 1)
                names[w] = str(r.get("user_name") or "")
    wallets = sorted({w for m in boards.values() for w in m} | {w.lower() for w in extra_wallets})
    sem = asyncio.Semaphore(10)

    async def one(w: str) -> WalletBook:
        async with sem:
            return await wallet_book(net, w)

    books = {b.wallet: b for b in await asyncio.gather(*(one(w) for w in wallets))}
    for w, book in books.items():
        book.name = names.get(w, "")
        book.ranks = {b: boards[b][w] for b in boards if w in boards[b]}
    return books, boards


# ----------------------------------------------------------------------------- track record


async def closed_rows(net: Net, wallet: str, cap: int = 3000) -> list[dict[str, Any]]:
    rows, _ = await _paged(
        net,
        {"user": wallet, "limit": 1000, "status": "CLOSED", "sort_by": "TIMESTAMP", "sort_direction": "DESC"},
        cap,
    )
    return rows


def score_record(rows: list[dict[str, Any]], *, days: int = 90, now: float | None = None) -> dict[str, Any]:
    """Realized record over the last ``days``: per-position ROI t-stat, both halves profitable.

    Uses CLOSED rows plus settled-unredeemed rows (losers held to zero never show up as
    CLOSED, so leaving them out would flatter every wallet).
    """
    now = now or time.time()
    cutoff = now - days * 86400
    pts = []
    for x in rows:
        t = int(x.get("last_event_at") or 0)
        cost = float(x.get("total_cost_usdc") or 0) or float(x.get("avg_price") or 0) * float(x.get("total_size") or 0)
        pnl = float(x.get("total_pnl") if x.get("total_pnl") is not None else x.get("realized_pnl") or 0)
        if t < cutoff or cost < 5:
            continue
        pts.append((t, pnl, cost))
    pts.sort()
    n = len(pts)
    out = {"n": n, "pnl": 0.0, "cost": 0.0, "roi": 0.0, "win_rate": 0.0, "halves_ok": 0, "score": 0.0}
    if n == 0:
        return out
    pnl = sum(p for _, p, _ in pts)
    cost = sum(c for _, _, c in pts)
    rois = [max(-1.0, min(5.0, p / c)) for _, p, c in pts]
    mean = sum(rois) / n
    var = sum((r - mean) ** 2 for r in rois) / max(n - 1, 1)
    half = n // 2
    h1 = sum(p for _, p, _ in pts[:half])
    h2 = sum(p for _, p, _ in pts[half:])
    out.update(
        pnl=pnl,
        cost=cost,
        roi=pnl / cost if cost else 0.0,
        win_rate=sum(1 for _, p, _ in pts if p > 0) / n,
        halves_ok=int(h1 > 0 and h2 > 0),
        score=(mean / math.sqrt(var) * math.sqrt(n)) if var > 0 else 0.0,
    )
    return out
