"""KalshiLiveBroker: the only code path in MarketLab that can place a real order.

Disabled by default. Every one of the following must hold or the broker refuses before
any network call ever happens:

* ``settings.mode is Mode.LIVE``
* ``settings.secrets.live_armed`` (the env var must be exactly ``YES_I_ACCEPT_REAL_LOSS``,
  see ``settings.LIVE_ARM_TOKEN``)
* the caller passed ``acknowledge_real_money_risk=True`` explicitly to the constructor
* valid Kalshi credentials are configured
* the risk gateway approves the specific intent (necessarily per-order, checked in `submit`)
* the data feed is not stale (necessarily per-order, checked in `submit`)

The first four are static/config-shaped and are re-checked at construction time AND at
the top of every ``submit``/``cancel``/``open_orders`` call, so merely *instantiating*
this class with any of them unmet is impossible, and a long-lived process can never drift
into a live-armed state without deliberately re-arming it - "structurally impossible to
reach by accident" per the PRD. The last two are inherently per-order and can only be
evaluated against a live intent and a live book, so they reject gracefully (return a
REJECTED ``Order``) in ``submit`` rather than raising - an ordinary risk-gate or
stale-data rejection is a normal operating event, not a structural violation of live-
trading safety, and callers need to be able to handle it the same way they handle any
other broker rejection.

``KalshiRestAdapter`` (authenticated HTTP session/signing) is owned by another team and
does not exist as an importable module yet, and deliberately does not implement order
creation itself. We depend on it only through the ``KalshiRestAdapterLike`` Protocol
below so we are never blocked on it - and so the order-specific HTTP calls
(``POST /portfolio/orders``, ``DELETE /portfolio/orders/{id}``, ``GET /portfolio/orders``)
live here, where this team owns them.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Protocol, runtime_checkable

from marketlab.clock import Clock
from marketlab.core.broker import Broker, Mode
from marketlab.core.instruments import NormalizedMarket, OrderBook, Side, probability_to_cents
from marketlab.core.orders import (
    Action,
    Order,
    OrderIntent,
    OrderStatus,
    OrderType,
    RejectReason,
    TimeInForce,
)
from marketlab.core.portfolio import Portfolio
from marketlab.execution.live_limits import LiveLedger, LiveLimiter
from marketlab.execution.paper_broker import KalshiFeeCalculator
from marketlab.execution.risk_gateway import KILL_SWITCH_PATH, RiskGateway
from marketlab.settings import LIVE_ARM_TOKEN, Settings


#: Kalshi retired the legacy `/portfolio/orders` WRITE endpoints (create, cancel, amend,
#: decrease): they now answer ``410 Gone`` / ``deprecated_v1_order_endpoint``. Orders go to
#: the V2 endpoints below. Reads (`GET /portfolio/orders`, fills, positions, balance) stay.
#: Source: docs.kalshi.com create-order-v2 / cancel-order-v2 / order_errors (2026-12-13).
ORDER_CREATE_PATH = "/portfolio/events/orders"
ORDER_CANCEL_PATH = "/portfolio/events/orders/{order_id}"

#: Seconds between repeats of the same (strategy, reason) refusal alert.
REFUSAL_ALERT_INTERVAL = timedelta(hours=1)

_CLIENT_ID_BAD = re.compile(r"[^A-Za-z0-9_\-:+=/]")


def _dollars(price: Decimal) -> str:
    """Fixed-point dollar string, 4 decimals (docs accept 2 to 4)."""
    return f"{price.quantize(Decimal('0.0001')):.4f}"


def build_order_v2_payload(intent: OrderIntent, ticker: str) -> dict:
    """Kalshi V2 create-order body for one intent.

    V2 has ONE book per market quoted on the YES leg: ``side`` is ``bid`` (buy YES) or
    ``ask`` (sell YES) and ``price`` is always the YES price. So buying NO at q is an
    ask at 1-q and selling NO at q is a bid at 1-q. A MARKET intent has no V2 type, so it
    becomes an IOC limit at the worst price (it still fills at the resting prices).
    """
    buy = intent.action is Action.BUY
    yes_leg = intent.side is Side.YES
    bid = buy == yes_leg  # buy YES or sell NO -> bid; sell YES or buy NO -> ask
    if intent.order_type is OrderType.LIMIT and intent.limit_price is not None:
        own = Decimal(probability_to_cents(intent.limit_price)) / 100
        yes_price = own if yes_leg else Decimal(1) - own
        tif = intent.time_in_force
    else:
        yes_price = Decimal("0.99") if bid else Decimal("0.01")
        tif = TimeInForce.IOC
    if tif is TimeInForce.IOC:
        tif_value = "immediate_or_cancel"
    elif tif is TimeInForce.FOK:
        tif_value = "fill_or_kill"
    else:
        tif_value = "good_till_canceled"
    payload: dict = {
        "ticker": ticker,
        "side": "bid" if bid else "ask",
        "count": f"{Decimal(intent.quantity):.2f}",
        "price": _dollars(yes_price),
        "time_in_force": tif_value,
        "self_trade_prevention_type": "taker_at_cross",
    }
    client_id = _CLIENT_ID_BAD.sub("_", str(intent.intent_id))[:64]
    if client_id:
        payload["client_order_id"] = client_id
    return payload


class LiveTradingBlocked(RuntimeError):
    """Raised when a structural (config/identity) live-trading precondition is unmet.

    Distinct from an ordinary ``RejectReason`` rejection: this means the code path should
    never have been reachable at all, not that this particular order was bad.
    """


@runtime_checkable
class KalshiRestAdapterLike(Protocol):
    """Minimal shape KalshiLiveBroker needs from the (not-yet-written) KalshiRestAdapter.

    That adapter owns authentication/signing/retries/backoff; we only need one
    authenticated request primitive from it. Whichever team builds the real adapter
    should expose at least this coroutine.
    """

    async def request(
        self, method: str, path: str, *, json: dict | None = None, params: dict | None = None
    ) -> dict: ...


def _unmet_static_preconditions(
    settings: Settings,
    acknowledge_real_money_risk: bool,
    rest_adapter: object | None,
) -> list[str]:
    """Every precondition evaluable without a live intent or a live book."""
    unmet: list[str] = []
    if settings.mode is not Mode.LIVE:
        unmet.append(f"settings.mode is {settings.mode}, not LIVE")
    if not settings.secrets.live_armed:
        unmet.append(
            "settings.secrets.live_armed is False "
            f"(LIVE_TRADING_ENABLED must equal exactly {LIVE_ARM_TOKEN!r})"
        )
    if not acknowledge_real_money_risk:
        unmet.append("acknowledge_real_money_risk was not passed as True to the constructor")
    if not settings.secrets.kalshi_api_key_id or not settings.secrets.kalshi_private_key_path:
        unmet.append("Kalshi credentials are not configured (api key id / private key path)")
    if rest_adapter is None:
        unmet.append("no rest_adapter was provided")
    live = settings.live
    if not live.strategy_allowlist:
        unmet.append("live.strategy_allowlist is empty (configs/live.yaml); LIVE needs at least one strategy id")
    for name in ("max_total_exposure_usd", "max_order_usd", "max_daily_loss_usd"):
        if getattr(live, name) <= 0:
            unmet.append(f"live.{name} must be above 0")
    if live.max_orders_per_day <= 0:
        unmet.append("live.max_orders_per_day must be above 0")
    return unmet


class KalshiLiveBroker(Broker):
    """Places real orders on Kalshi. Disabled unless every precondition holds.

    Constructing this object with any static precondition unmet raises
    ``LiveTradingBlocked`` immediately - it never silently becomes a "mostly disabled"
    object that would only fail later, at the worst possible moment, on first submit.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        clock: Clock,
        rest_adapter: KalshiRestAdapterLike,
        risk_gateway: RiskGateway,
        market_provider: Callable[[str], NormalizedMarket | None],
        book_provider: Callable[[str], OrderBook | None],
        portfolio_provider: Callable[[str], Portfolio],
        acknowledge_real_money_risk: bool = False,
        max_book_age_seconds: float | None = None,
        store: object | None = None,
        ledger_path: Path | None = None,
        kill_switch_path: Path | None = None,
        todo_path: Path | None = None,
    ) -> None:
        unmet = _unmet_static_preconditions(settings, acknowledge_real_money_risk, rest_adapter)
        if unmet:
            raise LiveTradingBlocked("KalshiLiveBroker refuses to construct: " + "; ".join(unmet))

        self.mode = settings.mode
        self.settings = settings
        self.clock = clock
        self.rest_adapter = rest_adapter
        self.risk_gateway = risk_gateway
        self.market_provider = market_provider
        self.book_provider = book_provider
        self.portfolio_provider = portfolio_provider
        self.acknowledge_real_money_risk = acknowledge_real_money_risk
        self.max_book_age_seconds = (
            max_book_age_seconds
            if max_book_age_seconds is not None
            else settings.execution.max_book_age_seconds
        )
        self.store = store
        self.ledger = LiveLedger(ledger_path or (settings.data_dir / "live_ledger.db"))
        self.limiter = LiveLimiter(
            settings.live, self.ledger, rest_adapter, KalshiFeeCalculator(), clock,
            kill_switch_path or KILL_SWITCH_PATH, todo_path,
        )

        self._orders: dict[str, Order] = {}
        self._refusal_last_alert: dict[tuple[str, str], object] = {}
        self.rejected_orders = 0
        #: Test hook: proves a blocked submit/cancel/query never dials out.
        self.network_calls_made = 0

    @classmethod
    def preflight(
        cls,
        settings: Settings,
        acknowledge_real_money_risk: bool = False,
        rest_adapter: object | None = None,
    ) -> list[str]:
        """Every unmet *static* precondition, for ``marketlab live doctor``.

        Deliberately usable without a fully-constructed (or even constructible) broker -
        ``doctor`` needs to report exactly what's missing when construction would fail.
        Risk-gateway approval and data-feed staleness are per-order, not static, so they
        are not evaluated here; they are only ever checked inside ``submit``.
        """
        return _unmet_static_preconditions(settings, acknowledge_real_money_risk, rest_adapter)

    def _check_static_or_raise(self, action: str) -> None:
        unmet = _unmet_static_preconditions(
            self.settings, self.acknowledge_real_money_risk, self.rest_adapter
        )
        if unmet:
            # Settings is mutable (ConfigDict(frozen=False)); a long-lived process could
            # theoretically have these preconditions change after construction. Never
            # trust that they held at construction time to mean they still hold now.
            raise LiveTradingBlocked(f"KalshiLiveBroker refuses to {action}: " + "; ".join(unmet))

    def _reject(self, intent: OrderIntent, reason: RejectReason, detail: str) -> Order:
        order = Order(
            intent_id=intent.intent_id,
            strategy_id=intent.strategy_id,
            experiment_id=intent.experiment_id,
            canonical_id=intent.canonical_id,
            venue=intent.venue,
            side=intent.side,
            action=intent.action,
            order_type=intent.order_type,
            quantity=intent.quantity,
            limit_price=intent.limit_price,
            time_in_force=intent.time_in_force,
            status=OrderStatus.REJECTED,
            reject_reason=reason,
            reject_detail=detail,
            decision_timestamp=intent.decision_time,
        )
        self._orders[order.order_id] = order
        self.rejected_orders += 1
        return order

    def _alert_refusal(self, strategy_id: str, reason: str, message: str) -> bool:
        """Write the alert/log line at most once per hour per (strategy, reason)."""
        now = self.clock.now()
        key = (strategy_id, reason)
        last = self._refusal_last_alert.get(key)
        if last is not None and now - last < REFUSAL_ALERT_INTERVAL:  # type: ignore[operator]
            return False
        self._refusal_last_alert[key] = now
        self.limiter.alert("warning", message)
        return True

    async def submit(self, intent: OrderIntent) -> Order:
        self._check_static_or_raise("submit")

        # Allowlist first: a strategy that is not on the list never gets near the venue.
        if not self.limiter.allowed(intent.strategy_id):
            self._alert_refusal(intent.strategy_id, "allowlist",
                                f"LIVE order refused: strategy {intent.strategy_id} is not on the allowlist")
            return self._reject(intent, RejectReason.MODE_FORBIDDEN,
                                f"strategy {intent.strategy_id} is not in live.strategy_allowlist")

        # Per-order dynamic preconditions reject gracefully rather than raise.
        book = self.book_provider(intent.canonical_id)
        now = self.clock.now()
        if book is None or book.is_stale(now, self.max_book_age_seconds):
            return self._reject(intent, RejectReason.STALE_DATA, "data feed is stale or missing")

        market = self.market_provider(intent.canonical_id)
        if market is None:
            return self._reject(intent, RejectReason.NO_LIQUIDITY, "unknown market")

        portfolio = self.portfolio_provider(intent.experiment_id)
        decision = self.risk_gateway.evaluate(intent, portfolio, market, book, {}, {}, Decimal(0))
        if not decision.approved:
            return self._reject(intent, decision.reason or RejectReason.RISK_GATE, decision.detail)

        # Every precondition holds. This is the only place in the entire codebase allowed
        # to place a real order.
        decision, ledger_row = await self.limiter.check_and_reserve(intent, market)
        if not decision.ok:
            return self._reject(intent, RejectReason.RISK_GATE, f"live cap [{decision.reason}] {decision.detail}")
        try:
            order = await self._place_order(intent, market)
        except Exception:
            if ledger_row is not None:
                self.ledger.update_order(ledger_row, "failed")
            raise
        if ledger_row is not None:
            self.ledger.update_order(ledger_row, "open", order.venue_order_id)
        return order

    async def snapshot_loop(self, every_seconds: float = 60.0) -> None:
        """Keep the dashboard LIVE panel fresh and trip the loss cap even when no orders flow."""
        import asyncio

        while True:
            try:
                await self.limiter.snapshot()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.limiter.alert("warning", f"live snapshot failed: {exc}")
            await asyncio.sleep(every_seconds)

    async def _place_order(self, intent: OrderIntent, market: NormalizedMarket) -> Order:
        payload = build_order_v2_payload(intent, market.venue_market_id)

        self.network_calls_made += 1
        response = await self.rest_adapter.request("POST", ORDER_CREATE_PATH, json=payload)
        body = response if isinstance(response, dict) else {}
        # V2 returns order_id at the top level; tolerate the old {"order": {...}} wrapper.
        venue_order_id = str(body.get("order_id") or (body.get("order") or {}).get("order_id") or "") or None

        order = Order(
            intent_id=intent.intent_id,
            strategy_id=intent.strategy_id,
            experiment_id=intent.experiment_id,
            canonical_id=intent.canonical_id,
            venue=intent.venue,
            side=intent.side,
            action=intent.action,
            order_type=intent.order_type,
            quantity=intent.quantity,
            limit_price=intent.limit_price,
            time_in_force=intent.time_in_force,
            status=OrderStatus.OPEN,
            decision_timestamp=intent.decision_time,
            venue_order_id=venue_order_id,
        )
        self._orders[order.order_id] = order
        return order

    async def cancel(self, order_id: str) -> Order | None:
        order = self._orders.get(order_id)
        if order is None or order.venue_order_id is None:
            return order
        self._check_static_or_raise("cancel")
        self.network_calls_made += 1
        market = self.market_provider(order.canonical_id)
        params = {"market_ticker": market.venue_market_id} if market is not None else None
        await self.rest_adapter.request(
            "DELETE", ORDER_CANCEL_PATH.format(order_id=order.venue_order_id), params=params
        )
        order = order.model_copy(update={"status": OrderStatus.CANCELED})
        self._orders[order_id] = order
        return order

    async def open_orders(self, strategy_id: str | None = None) -> list[Order]:
        self._check_static_or_raise("query open orders")
        self.network_calls_made += 1
        await self.rest_adapter.request("GET", "/portfolio/orders", params={"status": "open"})
        return [
            o
            for o in self._orders.values()
            if not o.is_terminal and (strategy_id is None or o.strategy_id == strategy_id)
        ]

    async def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)
