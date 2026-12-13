"""Kalshi V2 order endpoints, refusal-alert throttle and live/paper routing. Fakes only."""

from __future__ import annotations

from decimal import Decimal

import pytest

from marketlab.core.broker import Mode
from marketlab.core.instruments import Side
from marketlab.core.orders import Action, OrderStatus, OrderType, TimeInForce
from marketlab.execution.kalshi_live import (
    ORDER_CREATE_PATH,
    build_order_v2_payload,
)
from marketlab.execution.routing_broker import RoutingBroker
from tests.unit.test_live_limits import ALLOWED, FakeAccount, _broker, _buy
from tests.unit.test_paper_broker import _intent

OTHER = "momentum__other__deadbeef"


async def test_create_order_hits_v2_path_with_exact_body(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    intent = _buy(2, price="0.50")
    order = await broker.submit(intent)
    assert order.status is OrderStatus.OPEN and order.venue_order_id == "o1"
    method, path, body, params = acct.posts[0]
    assert (method, path) == ("POST", "/portfolio/events/orders") == ("POST", ORDER_CREATE_PATH)
    assert not any(c[1] == "/portfolio/orders" and c[0] != "GET" for c in acct.calls)
    assert body == {
        "ticker": body["ticker"],
        "side": "bid",
        "count": "2.00",
        "price": "0.5000",
        "time_in_force": "good_till_canceled",
        "self_trade_prevention_type": "taker_at_cross",
        "client_order_id": body["client_order_id"],
    }
    assert set(body) == {"ticker", "side", "count", "price", "time_in_force",
                         "self_trade_prevention_type", "client_order_id"}
    assert "yes_price" not in body and "action" not in body and "type" not in body


@pytest.mark.parametrize(
    "action,side,price,exp_side,exp_price",
    [
        (Action.BUY, Side.YES, "0.40", "bid", "0.4000"),
        (Action.SELL, Side.YES, "0.40", "ask", "0.4000"),
        (Action.BUY, Side.NO, "0.30", "ask", "0.7000"),
        (Action.SELL, Side.NO, "0.30", "bid", "0.7000"),
    ],
)
def test_side_and_price_mapping_to_yes_leg(action, side, price, exp_side, exp_price):
    intent = _intent(order_type=OrderType.LIMIT, limit_price=Decimal(price), quantity=3,
                     action=action, side=side)
    body = build_order_v2_payload(intent, "KX-1")
    assert body["side"] == exp_side and body["price"] == exp_price and body["count"] == "3.00"


def test_ioc_fok_and_market_orders():
    ioc = _intent(order_type=OrderType.LIMIT, limit_price=Decimal("0.5"), quantity=1,
                  time_in_force=TimeInForce.IOC)
    assert build_order_v2_payload(ioc, "T")["time_in_force"] == "immediate_or_cancel"
    fok = _intent(order_type=OrderType.LIMIT, limit_price=Decimal("0.5"), quantity=1,
                  time_in_force=TimeInForce.FOK)
    assert build_order_v2_payload(fok, "T")["time_in_force"] == "fill_or_kill"
    mkt = _intent(order_type=OrderType.MARKET, quantity=1, action=Action.BUY, side=Side.YES)
    body = build_order_v2_payload(mkt, "T")
    assert body["time_in_force"] == "immediate_or_cancel" and body["side"] == "bid"
    assert body["price"] == "0.9900"


def test_client_order_id_is_sanitised_and_short():
    intent = _buy(1)
    body = build_order_v2_payload(intent, "T")
    assert len(body["client_order_id"]) <= 64
    assert all(ch.isalnum() or ch in "_-:+=/" for ch in body["client_order_id"])


async def test_cancel_uses_v2_path(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    order = await broker.submit(_buy(2))
    await broker.cancel(order.order_id)
    method, path, body, params = acct.deletes[0]
    assert path == "/portfolio/events/orders/o1"
    assert body is None and params == {"market_ticker": params["market_ticker"]}


async def test_limiter_cancel_all_uses_v2_path(tmp_path):
    acct = FakeAccount(resting=[{"order_id": "r1", "ticker": "MKT-1", "side": "yes", "action": "buy",
                                 "yes_price": 40, "remaining_count": 1}])
    broker = _broker(tmp_path, acct)
    assert await broker.limiter.cancel_all_resting() == 1
    assert acct.deletes[0][1] == "/portfolio/events/orders/r1"
    assert acct.deletes[0][3] == {"market_ticker": "MKT-1"}


async def test_fixed_point_account_reads(tmp_path):
    acct = FakeAccount(
        resting=[{"order_id": "r1", "side": "yes", "action": "buy", "yes_price_dollars": "0.4000",
                  "remaining_count_fp": "3.00"}],
        positions=[{"ticker": "T", "position_fp": "-2.00", "market_exposure_dollars": "1.10"}],
    )
    broker = _broker(tmp_path, acct)
    state = await broker.limiter.read_account()
    assert state.resting_exposure == Decimal("1.20")
    assert state.exposure == Decimal("1.10")
    assert state.positions[("T", "no")] == 2


async def test_limits_unchanged_order_over_cap_never_posts(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    order = await broker.submit(_buy(20, price="0.50"))  # $10 > $5 cap
    assert order.status is OrderStatus.REJECTED
    assert acct.posts == []


async def test_refusal_alert_throttled_once_per_hour_per_strategy(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    for _ in range(50):
        o = await broker.submit(_buy(1, strategy=OTHER))
        assert o.status is OrderStatus.REJECTED
    alerts = broker.ledger.recent_alerts(100)
    assert len([a for a in alerts if "not on the allowlist" in a["message"]]) == 1
    await broker.submit(_buy(1, strategy="momentum__third__cafe"))
    assert len(broker.ledger.recent_alerts(100)) == 2  # different strategy logs separately
    broker.clock.advance(61 * 60)
    await broker.submit(_buy(1, strategy=OTHER))
    assert len(broker.ledger.recent_alerts(100)) == 3
    assert acct.calls == []


class _Spy:
    def __init__(self, mode):
        self.mode = mode
        self.submitted: list = []

    async def submit(self, intent):
        self.submitted.append(intent)
        from marketlab.core.orders import Order
        return Order(intent_id=intent.intent_id, strategy_id=intent.strategy_id,
                     experiment_id=intent.experiment_id, canonical_id=intent.canonical_id,
                     venue=intent.venue, side=intent.side, action=intent.action,
                     order_type=intent.order_type, quantity=intent.quantity,
                     limit_price=intent.limit_price, time_in_force=intent.time_in_force,
                     status=OrderStatus.OPEN, decision_timestamp=intent.decision_time)

    async def cancel(self, order_id):
        return None

    async def open_orders(self, strategy_id=None):
        return []

    async def get_order(self, order_id):
        return None


async def test_non_allowlisted_strategy_never_reaches_live_broker():
    live, paper = _Spy(Mode.LIVE), _Spy(Mode.PAPER)
    router = RoutingBroker(live=live, paper=paper, allowlist=lambda: [ALLOWED])
    for i in range(25):
        await router.submit(_buy(1, strategy=f"{OTHER}{i}"))
    await router.submit(_buy(1, strategy=ALLOWED + "x"))  # near-miss id
    await router.submit(_buy(1, strategy=""))
    assert live.submitted == []
    assert len(paper.submitted) == 27
    await router.submit(_buy(1, strategy=ALLOWED))
    assert len(live.submitted) == 1 and len(paper.submitted) == 27
    assert router.mode is Mode.LIVE


async def test_routing_with_real_live_broker_posts_only_for_allowlisted(tmp_path):
    acct = FakeAccount()
    live = _broker(tmp_path, acct)
    paper = _Spy(Mode.PAPER)
    router = RoutingBroker(live=live, paper=paper, allowlist=lambda: list(live.settings.live.strategy_allowlist))
    await router.submit(_buy(1, strategy=OTHER))
    assert acct.calls == [] and len(paper.submitted) == 1
    await router.submit(_buy(1))
    assert len(acct.posts) == 1


def test_route_flag_defaults_on():
    from marketlab.settings import LiveConfig
    assert LiveConfig().route_non_allowlisted_to_paper is True
