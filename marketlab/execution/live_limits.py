"""Hard limits and a separate ledger for real-money trading.

Everything here sits ON TOP of the existing live gates (LIVE_TRADING_ENABLED token,
MARKETLAB_MODE=LIVE, --acknowledge-real-money-risk). It adds:

* a strategy allowlist (empty list = LIVE refuses to start),
* hard dollar caps checked against the REAL account (balance, positions, resting orders),
  all of them including fees,
* a persisted daily ledger (orders, spent, day-start equity, tripped flag) in its own
  sqlite file, so a restart can never reset today's totals,
* a trip action that engages the global kill switch and pulls every resting order.

Fail closed: if the account cannot be read, the order is refused.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from marketlab.core.instruments import NormalizedMarket
from marketlab.core.orders import Action, OrderIntent, OrderType
from marketlab.logging import get_logger
from marketlab.settings import LiveConfig

log = get_logger(__name__)

ZERO = Decimal(0)
CENT = Decimal("0.01")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, day TEXT NOT NULL, strategy_id TEXT NOT NULL, ticker TEXT NOT NULL,
    side TEXT NOT NULL, action TEXT NOT NULL, quantity INTEGER NOT NULL,
    price TEXT NOT NULL, notional TEXT NOT NULL, fee TEXT NOT NULL, reducing INTEGER NOT NULL,
    status TEXT NOT NULL, venue_order_id TEXT
);
CREATE TABLE IF NOT EXISTS live_fills (
    fill_id TEXT PRIMARY KEY, ts TEXT NOT NULL, day TEXT NOT NULL, ticker TEXT NOT NULL,
    side TEXT, action TEXT, count INTEGER, price_cents INTEGER, raw_json TEXT
);
CREATE TABLE IF NOT EXISTS live_day (
    day TEXT PRIMARY KEY, start_equity TEXT, tripped INTEGER NOT NULL DEFAULT 0, trip_reason TEXT
);
CREATE TABLE IF NOT EXISTS live_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, severity TEXT NOT NULL, message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS live_snapshot (id INTEGER PRIMARY KEY CHECK (id = 1), json TEXT NOT NULL);
"""


def _usd(cents: Any) -> Decimal:
    try:
        return (Decimal(str(cents)) / 100).quantize(CENT)
    except Exception:  # noqa: BLE001
        return ZERO


class LiveLedger:
    """Live-only accounting, kept apart from the paper database."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _run(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        conn = self._conn()
        try:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur
        finally:
            conn.close()

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = self._conn()
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    # -- orders ---------------------------------------------------------------
    def record_order(self, *, ts: datetime, day: str, intent: OrderIntent, ticker: str, price: Decimal,
                     notional: Decimal, fee: Decimal, reducing: bool) -> int:
        cur = self._run(
            "INSERT INTO live_orders (ts, day, strategy_id, ticker, side, action, quantity, price, notional,"
            " fee, reducing, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts.isoformat(), day, intent.strategy_id, ticker, intent.side.value, intent.action.value,
             intent.quantity, str(price), str(notional), str(fee), int(reducing), "submitting"),
        )
        return int(cur.lastrowid)

    def update_order(self, row_id: int, status: str, venue_order_id: str | None = None) -> None:
        self._run("UPDATE live_orders SET status=?, venue_order_id=COALESCE(?, venue_order_id) WHERE id=?",
                  (status, venue_order_id, row_id))

    def day_totals(self, day: str) -> dict[str, Any]:
        """Opening orders only: reducing exits never count toward the order cap or spend."""
        orders = 0
        spent = ZERO
        for r in self._all("SELECT notional, fee FROM live_orders WHERE day=? AND reducing=0"
                           " AND status NOT IN ('failed')", (day,)):
            orders += 1
            spent += Decimal(r["notional"]) + Decimal(r["fee"])
        return {"orders": orders, "spent_usd": spent}

    def recent_orders(self, n: int = 15) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT * FROM live_orders ORDER BY id DESC LIMIT ?", (n,))]

    # -- fills ----------------------------------------------------------------
    def record_fill(self, fill_id: str, ts: str, day: str, ticker: str, side: str | None,
                    action: str | None, count: int, price_cents: int, raw: dict) -> bool:
        cur = self._run(
            "INSERT OR IGNORE INTO live_fills VALUES (?,?,?,?,?,?,?,?,?)",
            (fill_id, ts, day, ticker, side, action, count, price_cents, json.dumps(raw, default=str)),
        )
        return cur.rowcount > 0

    def recent_fills(self, n: int = 15) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all(
            "SELECT fill_id, ts, ticker, side, action, count, price_cents FROM live_fills"
            " ORDER BY ts DESC LIMIT ?", (n,))]

    # -- day state ------------------------------------------------------------
    def start_equity(self, day: str) -> Decimal | None:
        rows = self._all("SELECT start_equity FROM live_day WHERE day=?", (day,))
        if rows and rows[0]["start_equity"] is not None:
            return Decimal(rows[0]["start_equity"])
        return None

    def set_start_equity(self, day: str, equity: Decimal) -> None:
        self._run("INSERT INTO live_day (day, start_equity) VALUES (?,?) "
                  "ON CONFLICT(day) DO UPDATE SET start_equity=COALESCE(live_day.start_equity, excluded.start_equity)",
                  (day, str(equity)))

    def tripped(self, day: str) -> str | None:
        rows = self._all("SELECT tripped, trip_reason FROM live_day WHERE day=?", (day,))
        if rows and rows[0]["tripped"]:
            return rows[0]["trip_reason"] or "tripped"
        return None

    def trip(self, day: str, reason: str) -> None:
        self._run("INSERT INTO live_day (day, tripped, trip_reason) VALUES (?,1,?) "
                  "ON CONFLICT(day) DO UPDATE SET tripped=1, trip_reason=excluded.trip_reason", (day, reason))

    # -- alerts / snapshot ----------------------------------------------------
    def alert(self, ts: datetime, severity: str, message: str) -> None:
        self._run("INSERT INTO live_alerts (ts, severity, message) VALUES (?,?,?)",
                  (ts.isoformat(), severity, message))

    def recent_alerts(self, n: int = 15) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT ts, severity, message FROM live_alerts ORDER BY id DESC LIMIT ?", (n,))]

    def save_snapshot(self, snap: dict[str, Any]) -> None:
        self._run("INSERT INTO live_snapshot (id, json) VALUES (1, ?) "
                  "ON CONFLICT(id) DO UPDATE SET json=excluded.json", (json.dumps(snap, default=str),))

    def load_snapshot(self) -> dict[str, Any] | None:
        rows = self._all("SELECT json FROM live_snapshot WHERE id=1")
        return json.loads(rows[0]["json"]) if rows else None


@dataclass
class AccountState:
    balance: Decimal
    equity: Decimal
    exposure: Decimal
    resting_exposure: Decimal
    positions: dict[tuple[str, str], int] = field(default_factory=dict)  # (ticker, side) -> contracts
    resting: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LimitDecision:
    ok: bool
    reason: str = ""
    detail: str = ""


class LiveLimiter:
    """Checks every live order against the allowlist and caps, using the real account."""

    def __init__(self, config: LiveConfig, ledger: LiveLedger, rest_adapter: Any, fee_calculator: Any,
                 clock: Any, kill_switch_path: Path, todo_path: Path | None = None) -> None:
        self.config = config
        self.ledger = ledger
        self.rest = rest_adapter
        self.fees = fee_calculator
        self.clock = clock
        self.kill_switch_path = Path(kill_switch_path)
        self.todo_path = Path(todo_path) if todo_path else None
        self._lock = asyncio.Lock()

    # -- helpers --------------------------------------------------------------
    def _day(self) -> str:
        return self.clock.now().strftime("%Y-%m-%d")

    def allowed(self, strategy_id: str) -> bool:
        return strategy_id in set(self.config.strategy_allowlist)

    def alert(self, severity: str, message: str) -> None:
        log.error("live_limit_alert", severity=severity, message=message)
        try:
            self.ledger.alert(self.clock.now(), severity, message)
        except Exception as exc:  # noqa: BLE001
            log.error("live_alert_persist_failed", error=str(exc))

    async def read_account(self) -> AccountState:
        bal = await self.rest.request("GET", "/portfolio/balance")
        if not isinstance(bal, dict) or "balance" not in bal:
            raise RuntimeError("balance response had no 'balance'")
        balance = _usd(bal["balance"])
        pos = await self.rest.request("GET", "/portfolio/positions")
        exposure = ZERO
        positions: dict[tuple[str, str], int] = {}
        for p in (pos or {}).get("market_positions", []) or []:
            if p.get("market_exposure") is None and p.get("market_exposure_dollars") is not None:
                exposure += abs(Decimal(str(p["market_exposure_dollars"])).quantize(CENT))
            else:
                exposure += abs(_usd(p.get("market_exposure", 0)))
            raw_n = p.get("position")
            if raw_n is None:
                raw_n = p.get("position_fp", 0)
            n = int(Decimal(str(raw_n or 0)))
            if n:
                positions[(str(p.get("ticker")), "yes" if n > 0 else "no")] = abs(n)
        ords = await self.rest.request("GET", "/portfolio/orders", params={"status": "resting"})
        resting = list((ords or {}).get("orders", []) or [])
        resting_exposure = ZERO
        for o in resting:
            if str(o.get("action", "buy")).lower() != "buy":
                continue
            is_yes = str(o.get("side")).lower() == "yes"
            price_c = o.get("yes_price") if is_yes else o.get("no_price")
            dollars = o.get("yes_price_dollars") if is_yes else o.get("no_price_dollars")
            unit = Decimal(str(dollars)).quantize(CENT) if price_c is None and dollars is not None else _usd(price_c or 100)
            rem = o.get("remaining_count", o.get("remaining_count_fp", o.get("count", 0)))
            resting_exposure += unit * int(Decimal(str(rem or 0)))
        pv = bal.get("portfolio_value")
        equity = balance + (_usd(pv) if pv is not None else exposure)
        return AccountState(balance, equity, exposure, resting_exposure, positions, resting)

    def estimate(self, intent: OrderIntent, market: NormalizedMarket) -> tuple[Decimal, Decimal, Decimal]:
        """(worst-case price per contract, notional, taker fee). Market orders assume $1."""
        if intent.order_type is OrderType.LIMIT and intent.limit_price is not None:
            price = intent.limit_price
        else:
            price = Decimal(1)
        notional = (price * intent.quantity).quantize(CENT)
        fee = self.fees.calculate(market, min(price, Decimal("0.99")), intent.quantity, False)
        return price, notional, Decimal(fee).quantize(CENT)

    def is_reducing(self, intent: OrderIntent, account: AccountState, ticker: str) -> bool:
        if intent.action is not Action.SELL:
            return False
        return account.positions.get((ticker, intent.side.value), 0) >= intent.quantity

    # -- the gate -------------------------------------------------------------
    async def check_and_reserve(self, intent: OrderIntent, market: NormalizedMarket) -> tuple[LimitDecision, int | None]:
        """Run every cap. On approval the order is written to the ledger BEFORE it is sent,
        under a lock, so two concurrent submits can never both squeeze under a cap."""
        async with self._lock:
            return await self._check_locked(intent, market)

    async def _check_locked(self, intent: OrderIntent, market: NormalizedMarket) -> tuple[LimitDecision, int | None]:
        cfg = self.config
        day = self._day()
        ticker = market.venue_market_id
        try:
            account = await self.read_account()
        except Exception as exc:  # noqa: BLE001
            return self._refuse("account_unreadable", f"cannot verify balance/positions ({exc}); refusing"), None

        reducing = self.is_reducing(intent, account, ticker)
        price, notional, fee = self.estimate(intent, market)
        cost = notional + fee

        # daily loss from the real account, against the persisted day-start equity
        if self.ledger.start_equity(day) is None:
            self.ledger.set_start_equity(day, account.equity)
        start = self.ledger.start_equity(day) or account.equity
        loss = start - account.equity
        if loss >= cfg.max_daily_loss_usd:
            await self.trip(f"daily loss ${loss} reached cap ${cfg.max_daily_loss_usd}")
        reason = self.ledger.tripped(day)
        if reason and not reducing:
            return self._refuse("daily_loss_tripped", f"live trading stopped for today: {reason}"), None
        if reducing:
            row = self.ledger.record_order(ts=self.clock.now(), day=day, intent=intent, ticker=ticker,
                                           price=price, notional=notional, fee=fee, reducing=True)
            return LimitDecision(True), row

        totals = self.ledger.day_totals(day)
        if totals["orders"] >= cfg.max_orders_per_day:
            return self._refuse("max_orders_per_day",
                                f"{totals['orders']} orders already today, cap {cfg.max_orders_per_day}"), None
        if cost > cfg.max_order_usd:
            return self._refuse("max_order_usd", f"order ${cost} (incl. fee ${fee}) exceeds cap ${cfg.max_order_usd}"), None
        total = account.exposure + account.resting_exposure + cost
        if total > cfg.max_total_exposure_usd:
            return self._refuse("max_total_exposure_usd",
                                f"exposure would be ${total} (open ${account.exposure} + resting "
                                f"${account.resting_exposure} + this ${cost}), cap ${cfg.max_total_exposure_usd}"), None
        if cost > account.balance:
            return self._refuse("insufficient_balance", f"order ${cost} exceeds account balance ${account.balance}"), None

        row = self.ledger.record_order(ts=self.clock.now(), day=day, intent=intent, ticker=ticker,
                                       price=price, notional=notional, fee=fee, reducing=False)
        return LimitDecision(True), row

    def _refuse(self, reason: str, detail: str) -> LimitDecision:
        self.alert("warning", f"LIVE order refused [{reason}]: {detail}")
        return LimitDecision(False, reason, detail)

    # -- kill switch ------------------------------------------------------------
    async def trip(self, reason: str) -> None:
        """Daily loss cap hit: kill switch on, ledger tripped, every resting order cancelled."""
        day = self._day()
        if self.ledger.tripped(day):
            return
        self.ledger.trip(day, reason)
        try:
            self.kill_switch_path.parent.mkdir(parents=True, exist_ok=True)
            self.kill_switch_path.write_text(f"{self.clock.now().isoformat()} live limiter: {reason}\n",
                                             encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log.error("live_kill_switch_write_failed", error=str(exc))
        self.alert("critical", f"LIVE KILL SWITCH TRIPPED: {reason}. Cancelling resting orders.")
        if self.todo_path is not None:
            try:
                stamp = self.clock.now().strftime("%m/%d %H:%M")
                with self.todo_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"- {stamp} (MarketLab LIVE ALERT) daily-loss kill switch tripped: {reason}. "
                             "Live trading is stopped for the day and resting orders were cancelled.\n")
            except Exception as exc:  # noqa: BLE001
                log.error("live_todo_alert_failed", error=str(exc))
        await self.cancel_all_resting()

    async def cancel_all_resting(self) -> int:
        cancelled = 0
        try:
            ords = await self.rest.request("GET", "/portfolio/orders", params={"status": "resting"})
            for o in (ords or {}).get("orders", []) or []:
                oid = o.get("order_id")
                if not oid:
                    continue
                try:
                    tick = o.get("ticker") or o.get("market_ticker")
                    await self.rest.request(
                        "DELETE", f"/portfolio/events/orders/{oid}",
                        params={"market_ticker": tick} if tick else None,
                    )
                    cancelled += 1
                except Exception as exc:  # noqa: BLE001
                    self.alert("critical", f"could not cancel resting order {oid}: {exc}")
        except Exception as exc:  # noqa: BLE001
            self.alert("critical", f"could not list resting orders to cancel: {exc}")
        return cancelled

    # -- status for the dashboard ---------------------------------------------
    async def snapshot(self) -> dict[str, Any]:
        """Read the real account, sync fills, trip if the daily loss cap is hit, save for the panel."""
        cfg = self.config
        day = self._day()
        account = await self.read_account()
        if self.ledger.start_equity(day) is None:
            self.ledger.set_start_equity(day, account.equity)
        start = self.ledger.start_equity(day) or account.equity
        loss = max(start - account.equity, ZERO)
        if start - account.equity >= cfg.max_daily_loss_usd:
            await self.trip(f"daily loss ${start - account.equity} reached cap ${cfg.max_daily_loss_usd}")
        try:
            await self._sync_fills(day)
        except Exception as exc:  # noqa: BLE001
            log.warning("live_fill_sync_failed", error=str(exc))
        totals = self.ledger.day_totals(day)
        exposure = account.exposure + account.resting_exposure
        snap = {
            "updated": self.clock.now().isoformat(),
            "day": day,
            "balance": str(account.balance),
            "equity": str(account.equity),
            "exposure": str(exposure),
            "day_start_equity": str(start),
            "today_pnl": str(account.equity - start),
            "daily_loss": str(loss),
            "orders_today": totals["orders"],
            "spent_today": str(totals["spent_usd"]),
            "tripped": self.ledger.tripped(day),
            "allowlist": list(cfg.strategy_allowlist),
            "caps": {
                "max_total_exposure_usd": str(cfg.max_total_exposure_usd),
                "max_order_usd": str(cfg.max_order_usd),
                "max_daily_loss_usd": str(cfg.max_daily_loss_usd),
                "max_orders_per_day": cfg.max_orders_per_day,
            },
        }
        self.ledger.save_snapshot(snap)
        return snap

    async def _sync_fills(self, day: str) -> None:
        resp = await self.rest.request("GET", "/portfolio/fills", params={"limit": 100})
        for f in (resp or {}).get("fills", []) or []:
            fid = str(f.get("fill_id") or f.get("trade_id") or "")
            if not fid:
                continue
            side = str(f.get("side", "")) or None
            price = f.get("yes_price") if side == "yes" else f.get("no_price")
            self.ledger.record_fill(fid, str(f.get("created_time", "")), day, str(f.get("ticker", "")), side,
                                    f.get("action"), int(f.get("count", 0) or 0), int(price or 0), f)
