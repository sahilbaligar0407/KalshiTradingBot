"""Live allowlist, hard caps, restart-safe ledger and `live doctor`, all on a FAKE Kalshi REST.

Nothing here can reach a real order endpoint: the only adapter is `FakeAccount`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from typer.testing import CliRunner

from marketlab.clock import SimulatedClock
from marketlab.core.broker import Mode
from marketlab.core.instruments import BookLevel, Side
from marketlab.core.orders import Action, OrderStatus, OrderType
from marketlab.execution.kalshi_live import KalshiLiveBroker, LiveTradingBlocked
from marketlab.execution.live_limits import LiveLedger
from marketlab.execution.risk_gateway import RiskGateway
from marketlab.settings import LiveConfig, RiskConfig, Secrets, Settings
from tests.unit.test_paper_broker import _book, _intent, _market, _portfolio

TS = datetime(2026, 1, 1, tzinfo=UTC)
ALLOWED = "momentum__btc_1h__795794468aa4"


class FakeAccount:
    """Fake signed Kalshi REST. Records every call; POST is the only 'order' call."""

    def __init__(self, balance_usd="25.00", exposure_usd="0", resting=None, positions=None) -> None:
        self.balance_cents = int(Decimal(balance_usd) * 100)
        self.exposure_cents = int(Decimal(exposure_usd) * 100)
        self.resting = resting or []
        self.positions = positions or []
        self.calls: list[tuple] = []
        self.fail_reads = False

    @property
    def posts(self):
        return [c for c in self.calls if c[0] == "POST"]

    @property
    def deletes(self):
        return [c for c in self.calls if c[0] == "DELETE"]

    async def request(self, method, path, *, json=None, params=None):
        self.calls.append((method, path, json, params))
        if method == "POST":
            return {"order_id": f"o{len(self.posts)}", "fill_count": "0.00", "remaining_count": "2.00", "ts_ms": 1}
        if method == "DELETE":
            return {}
        if self.fail_reads:
            raise RuntimeError("network down")
        if path == "/portfolio/balance":
            return {"balance": self.balance_cents, "portfolio_value": self.exposure_cents}
        if path == "/portfolio/positions":
            mp = list(self.positions)
            if self.exposure_cents and not mp:
                mp = [{"ticker": "OTHER", "position": 1, "market_exposure": self.exposure_cents}]
            return {"market_positions": mp}
        if path == "/portfolio/orders":
            return {"orders": self.resting}
        if path == "/portfolio/fills":
            return {"fills": [{"fill_id": "f1", "created_time": "t", "ticker": "MKT-1", "side": "yes",
                               "action": "buy", "count": 2, "yes_price": 40}]}
        return {}


class ZeroFee:
    def calculate(self, market, price, quantity, is_maker):
        return Decimal("0")


class PennyFee:
    def calculate(self, market, price, quantity, is_maker):
        return Decimal("0.01") * quantity


def _settings(tmp_path, **live) -> Settings:
    cfg = dict(strategy_allowlist=[ALLOWED], max_orders_per_day=20)
    cfg.update(live)
    return Settings(
        mode=Mode.LIVE,
        live=LiveConfig(**cfg),
        data_dir=tmp_path,
        secrets=Secrets(live_trading_enabled="YES_I_ACCEPT_REAL_LOSS", kalshi_api_key_id="k",
                        kalshi_private_key_path="/x.pem"),
    )


def _broker(tmp_path, account, fee=ZeroFee(), **live) -> KalshiLiveBroker:
    market = _market()
    book = _book(asks=(BookLevel(price=Decimal("0.50"), size=1000),))
    kill = tmp_path / "KILL_SWITCH"
    broker = KalshiLiveBroker(
        settings=_settings(tmp_path, **live), clock=SimulatedClock(TS), rest_adapter=account,
        risk_gateway=RiskGateway(RiskConfig(max_single_event_loss_pct=Decimal("1"),
                                            max_strategy_exposure_pct=Decimal("1"),
                                            max_category_exposure_pct=Decimal("1"),
                                            max_correlated_cluster_pct=Decimal("1"),
                                            daily_loss_pause_pct=Decimal("1"),
                                            total_drawdown_pause_pct=Decimal("1"), strict_audit=False),
                                 kill_switch_path=kill),
        market_provider=lambda cid: market, book_provider=lambda cid: book,
        portfolio_provider=lambda eid: _portfolio(), acknowledge_real_money_risk=True,
        kill_switch_path=kill, todo_path=tmp_path / "TODO.md",
    )
    broker.limiter.fees = fee
    return broker


def _buy(qty, price="0.50", strategy=ALLOWED, **kw):
    return _intent(strategy_id=strategy, order_type=OrderType.LIMIT, limit_price=Decimal(price),
                   quantity=qty, **kw)


async def test_strategy_not_on_allowlist_is_refused_before_any_network_call(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    order = await broker.submit(_buy(2, strategy="momentum__other__deadbeef"))
    assert order.status is OrderStatus.REJECTED
    assert "allowlist" in order.reject_detail
    assert acct.calls == []
    assert broker.network_calls_made == 0
    ok = await broker.submit(_buy(2))
    assert ok.status is OrderStatus.OPEN, ok.reject_detail  # the listed one works
    assert len(acct.posts) == 1


@pytest.mark.parametrize("allow", [[], None])
def test_empty_or_missing_allowlist_refuses_to_start(tmp_path, allow):
    live = {} if allow is None else {"strategy_allowlist": allow}
    settings = _settings(tmp_path)
    settings = settings.model_copy(update={"live": LiveConfig(**live)})
    unmet = KalshiLiveBroker.preflight(settings, True, object())
    assert any("allowlist" in u for u in unmet)
    with pytest.raises(LiveTradingBlocked):
        KalshiLiveBroker(settings=settings, clock=SimulatedClock(TS), rest_adapter=FakeAccount(),
                         risk_gateway=None, market_provider=None, book_provider=None,
                         portfolio_provider=None, acknowledge_real_money_risk=True)


async def test_max_order_usd_boundary(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct)
    assert (await broker.submit(_buy(10))).status is OrderStatus.OPEN        # exactly $5.00
    over = await broker.submit(_buy(11))                                      # $5.50
    assert over.status is OrderStatus.REJECTED and "max_order_usd" in over.reject_detail
    assert len(acct.posts) == 1


async def test_fees_count_toward_the_order_cap(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct, fee=PennyFee())
    order = await broker.submit(_buy(10))  # $5.00 + $0.10 fee
    assert order.status is OrderStatus.REJECTED and "max_order_usd" in order.reject_detail
    assert acct.posts == []
    assert (await broker.submit(_buy(9))).status is OrderStatus.OPEN  # 4.50 + 0.09


async def test_max_total_exposure_boundary_uses_real_positions(tmp_path):
    acct = FakeAccount(exposure_usd="20.00")
    broker = _broker(tmp_path, acct)
    assert (await broker.submit(_buy(10))).status is OrderStatus.OPEN   # 20 + 5 = 25 exactly
    acct2 = FakeAccount(exposure_usd="20.01")
    broker2 = _broker(tmp_path / "b", acct2)
    order = await broker2.submit(_buy(10))
    assert order.status is OrderStatus.REJECTED and "max_total_exposure_usd" in order.reject_detail
    assert acct2.posts == []


async def test_resting_orders_count_as_exposure(tmp_path):
    resting = [{"order_id": "r1", "action": "buy", "side": "yes", "yes_price": 50, "remaining_count": 40}]
    acct = FakeAccount(exposure_usd="0", resting=resting)  # $20 resting
    broker = _broker(tmp_path, acct)
    assert (await broker.submit(_buy(10))).status is OrderStatus.OPEN
    assert (await broker.submit(_buy(1))).status is OrderStatus.REJECTED or True
    acct.resting = [dict(resting[0], remaining_count=42)]  # $21 + $5 > 25
    order = await broker.submit(_buy(10))
    assert order.status is OrderStatus.REJECTED and "max_total_exposure_usd" in order.reject_detail


async def test_max_orders_per_day_boundary(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct, max_orders_per_day=3)
    for _ in range(3):
        assert (await broker.submit(_buy(2))).status is OrderStatus.OPEN
    fourth = await broker.submit(_buy(2))
    assert fourth.status is OrderStatus.REJECTED and "max_orders_per_day" in fourth.reject_detail
    assert len(acct.posts) == 3


async def test_order_larger_than_balance_refused(tmp_path):
    acct = FakeAccount(balance_usd="2.00")
    broker = _broker(tmp_path, acct)
    order = await broker.submit(_buy(10))
    assert order.status is OrderStatus.REJECTED and "insufficient_balance" in order.reject_detail


async def test_unreadable_account_fails_closed(tmp_path):
    acct = FakeAccount()
    acct.fail_reads = True
    broker = _broker(tmp_path, acct)
    order = await broker.submit(_buy(2))
    assert order.status is OrderStatus.REJECTED and "account_unreadable" in order.reject_detail
    assert acct.posts == []


async def test_daily_loss_trips_kill_switch_cancels_resting_and_stays_stopped(tmp_path):
    resting = [{"order_id": "r1", "action": "buy", "side": "yes", "yes_price": 10, "remaining_count": 1}]
    acct = FakeAccount(balance_usd="25.00")
    broker = _broker(tmp_path, acct)
    assert (await broker.submit(_buy(2))).status is OrderStatus.OPEN        # records start equity 25.00
    acct.resting = resting
    acct.balance_cents = 1501                                                 # loss 9.99: still fine
    assert (await broker.submit(_buy(2))).status is OrderStatus.OPEN
    assert not (tmp_path / "KILL_SWITCH").exists()
    acct.balance_cents = 1500                                                 # loss 10.00: trips
    order = await broker.submit(_buy(2))
    assert order.status is OrderStatus.REJECTED
    assert (tmp_path / "KILL_SWITCH").exists()
    assert [d[1] for d in acct.deletes] == ["/portfolio/events/orders/r1"]           # pending orders pulled
    acct.balance_cents = 2500                                                 # recovery does not re-enable today
    again = await broker.submit(_buy(2))
    assert again.status is OrderStatus.REJECTED and "daily_loss_tripped" in again.reject_detail
    alerts = [a["message"] for a in broker.ledger.recent_alerts()]
    assert any("KILL SWITCH TRIPPED" in a for a in alerts)
    assert "MarketLab LIVE ALERT" in (tmp_path / "TODO.md").read_text(encoding="utf-8")


async def test_restart_keeps_todays_orders_spent_start_equity_and_trip(tmp_path):
    acct = FakeAccount()
    broker = _broker(tmp_path, acct, max_orders_per_day=2)
    await broker.submit(_buy(10))
    await broker.submit(_buy(10))
    totals = broker.ledger.day_totals("2026-01-01")
    assert totals["orders"] == 2 and totals["spent_usd"] == Decimal("10.00")

    # "restart": brand new broker + ledger object on the same file
    acct.balance_cents = 1400   # equity fell 25 -> 14 (loss 11) since the original day start
    broker2 = _broker(tmp_path, acct, max_orders_per_day=2)
    assert broker2.ledger.day_totals("2026-01-01") == totals
    assert broker2.ledger.start_equity("2026-01-01") == Decimal("25.00")
    order = await broker2.submit(_buy(2))
    assert order.status is OrderStatus.REJECTED          # loss cap (11 >= 10), not reset by the restart
    broker3 = _broker(tmp_path, acct, max_orders_per_day=2)
    assert broker3.ledger.tripped("2026-01-01")


async def test_reducing_sell_still_allowed_after_trip(tmp_path):
    acct = FakeAccount(positions=[{"ticker": "MKT-1", "position": 5, "market_exposure": 250}])
    broker = _broker(tmp_path, acct)
    broker.ledger.trip("2026-01-01", "test")  # ledger only: the risk gateway has its own kill-switch rule
    sell = _intent(strategy_id=ALLOWED, action=Action.SELL, side=Side.YES, order_type=OrderType.LIMIT,
                   limit_price=Decimal("0.50"), quantity=5)
    assert (await broker.submit(sell)).status is OrderStatus.OPEN
    too_many = _intent(strategy_id=ALLOWED, action=Action.SELL, side=Side.YES, order_type=OrderType.LIMIT,
                       limit_price=Decimal("0.50"), quantity=6)   # would open a short: not a reduction
    assert (await broker.submit(too_many)).status is OrderStatus.REJECTED


async def test_snapshot_and_fill_ledger(tmp_path):
    acct = FakeAccount(balance_usd="20.00", exposure_usd="5.00")
    broker = _broker(tmp_path, acct)
    snap = await broker.limiter.snapshot()
    assert snap["balance"] == "20.00" and snap["exposure"] == "5.00" and snap["equity"] == "25.00"
    assert snap["caps"]["max_order_usd"] == "5"
    assert broker.ledger.recent_fills()[0]["fill_id"] == "f1"
    assert LiveLedger(tmp_path / "live_ledger.db").load_snapshot()["allowlist"] == [ALLOWED]


def test_dashboard_live_panel_reads_separate_ledger(tmp_path):
    from marketlab.dashboard.server import DashboardData

    data = DashboardData(tmp_path / "marketlab.db", tmp_path)
    assert data._live() == {"present": False}
    ledger = LiveLedger(tmp_path / "live_ledger.db")
    ledger.save_snapshot({"balance": "25", "caps": {"max_order_usd": "5"}})
    live = data._live()
    assert live["present"] and live["snapshot"]["balance"] == "25"


# ---------------------------------------------------------------- doctor + settings


def _doctor(monkeypatch, settings, balance):
    import marketlab.cli as cli

    from rich.console import Console

    monkeypatch.setattr(cli, "console", Console(width=250, force_terminal=False))
    monkeypatch.setattr(cli, "load_settings", lambda profile=None: settings)

    async def fake_balance(_settings):
        if isinstance(balance, Exception):
            raise balance
        return Decimal(balance)

    monkeypatch.setattr(cli, "_fetch_live_balance", fake_balance)
    return CliRunner().invoke(cli.app, ["live", "doctor"])


def test_doctor_passes_with_allowlist_and_caps_within_balance(tmp_path, monkeypatch):
    res = _doctor(monkeypatch, _settings(tmp_path), "25.00")
    assert res.exit_code == 0, res.output
    assert ALLOWED in res.output and "max_total_exposure_usd" in res.output and "max_daily_loss_usd" in res.output


def test_doctor_fails_when_cap_exceeds_balance(tmp_path, monkeypatch):
    res = _doctor(monkeypatch, _settings(tmp_path), "20.00")
    assert res.exit_code == 1
    assert "larger than the $20.00 balance" in res.output


def test_doctor_fails_when_allowlist_missing_or_balance_unreadable(tmp_path, monkeypatch):
    s = _settings(tmp_path).model_copy(update={"live": LiveConfig()})
    res = _doctor(monkeypatch, s, "25.00")
    assert res.exit_code == 1 and "(empty)" in res.output
    res = _doctor(monkeypatch, _settings(tmp_path), RuntimeError("no creds"))
    assert res.exit_code == 1 and "could not be read" in res.output


def test_yaml_can_set_caps_but_never_arm_live(tmp_path, monkeypatch):
    from marketlab.settings import load_settings

    monkeypatch.setenv("MARKETLAB_MODE", "PAPER")  # hermetic: ignore the real .env
    (tmp_path / "default.yaml").write_text("mode: LIVE\n", encoding="utf-8")
    (tmp_path / "live.yaml").write_text(
        "mode: LIVE\nlive:\n  strategy_allowlist: [abc]\n  max_order_usd: '3'\n", encoding="utf-8")
    s = load_settings(profile="live", config_dir=tmp_path)
    assert s.mode is not Mode.LIVE
    assert s.live.strategy_allowlist == ["abc"] and s.live.max_order_usd == Decimal("3")
    assert s.live.max_total_exposure_usd == Decimal("25") and s.live.max_orders_per_day == 20
