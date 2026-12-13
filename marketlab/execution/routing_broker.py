"""RoutingBroker: in LIVE mode, only allowlisted strategies reach the real broker.

Every other strategy keeps trading on the paper broker exactly as in PAPER mode, with its
own paper accounting. The live broker keeps its own separate ledger (data/live_ledger.db),
and still refuses non-allowlisted strategies itself, so the routing is a second wall,
not the only one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from marketlab.core.broker import Broker
from marketlab.core.orders import Order, OrderIntent


class RoutingBroker(Broker):
    def __init__(self, *, live: Broker, paper: Broker, allowlist: Callable[[], list[str]]) -> None:
        self.live = live
        self.paper = paper
        self._allowlist = allowlist
        self.mode = live.mode
        self._owner: dict[str, Broker] = {}

    def is_live_strategy(self, strategy_id: str) -> bool:
        return strategy_id in set(self._allowlist())

    async def submit(self, intent: OrderIntent) -> Order:
        target = self.live if self.is_live_strategy(intent.strategy_id) else self.paper
        order = await target.submit(intent)
        self._owner[order.order_id] = target
        return order

    async def cancel(self, order_id: str) -> Order | None:
        owner = self._owner.get(order_id)
        if owner is not None:
            return await owner.cancel(order_id)
        # Unknown id (e.g. restored after a restart): only the paper broker can have
        # restored orders; the live broker has no memory of them.
        return await self.paper.cancel(order_id)

    async def open_orders(self, strategy_id: str | None = None) -> list[Order]:
        if strategy_id is not None:
            target = self.live if self.is_live_strategy(strategy_id) else self.paper
            return await target.open_orders(strategy_id)
        return [*await self.paper.open_orders(), *await self.live.open_orders()]

    async def get_order(self, order_id: str) -> Order | None:
        owner = self._owner.get(order_id)
        if owner is not None:
            return await owner.get_order(order_id)
        return await self.paper.get_order(order_id) or await self.live.get_order(order_id)

    # Market-data driven paper mechanics: only the paper broker simulates fills.
    def load_open_orders(self, *args: Any, **kwargs: Any) -> Any:
        return self.paper.load_open_orders(*args, **kwargs)  # type: ignore[attr-defined]

    async def on_book_update(self, book: Any) -> Any:
        return await self.paper.on_book_update(book)  # type: ignore[attr-defined]

    async def on_trade(self, trade: Any) -> Any:
        return await self.paper.on_trade(trade)  # type: ignore[attr-defined]

    async def settle(self, canonical_id: str, winning_side: Any) -> Any:
        return await self.paper.settle(canonical_id, winning_side)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> Any:
        # Anything else the supervisor probes for (portfolio access etc.) is paper-side.
        if name in {"live", "paper", "_owner", "_allowlist", "mode"}:
            raise AttributeError(name)
        return getattr(self.paper, name)
