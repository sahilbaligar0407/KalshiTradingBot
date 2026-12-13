"""Paths, secrets and tunables. Everything a run depends on is here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("COPYLAB_DATA") or ROOT / "data" / "copylab")
DB_PATH = DATA / "copylab.db"
LOG_DIR = DATA / "logs"
SNAP_DIR = DATA / "snapshots"
STOP_FILE = DATA / "STOP"

POLY_DATA = "https://data-api.polymarket.com/v2"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
JEV_URL = "https://api.typesafe.ai/v1/systemone"
OPENAI_URL = "https://api.openai.com/v1"


def _load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        if k.startswith(("OPENAI", "TYPESAFE", "COPYLAB")):
            env[k] = v
    return env


ENV = _load_env()
LAYA_URL = ENV.get("COPYLAB_LAYA_URL", "http://127.0.0.1:8077/v1/systemone")
# Which /v1/systemone server matches Polymarket markets to Kalshi: "jev" or "laya".
# "auto" (default) probes openai -> jev and falls back to the keyless TF-IDF judge; or force
# one of "openai", "jev", "laya", "tfidf".
JUDGE = ENV.get("COPYLAB_JUDGE", "auto")
# One daily spend file shared with the MarketLab daemon, so both draw on the same cap.
SHARED_LEDGER = ROOT / "data" / "openai_spend.json"
# CopyLab may use at most this fraction of the shared cap; the rest is for the AI sleeves.
OPENAI_SHARE = float(ENV.get("COPYLAB_OPENAI_SHARE", "0.5"))


@dataclass(frozen=True)
class Settings:
    # --- schedule
    cycle_minutes: int = 60
    # "Morning" sleeves decide once a day, on the first cycle at/after this UTC hour
    # (13 UTC = 8 am EST / 9 am EDT).
    morning_hour_utc: int = 13
    catalogue_refresh_hours: float = 6.0
    trader_rescore_hours: float = 24.0

    # --- leaderboard / holdings
    boards: tuple[str, ...] = ("day", "week", "month", "all")
    top_n: int = int(ENV.get("COPYLAB_TOP_N", "100"))
    # A position counts as "held" only above this current value (dust is not a view).
    min_position_usd: float = 5.0
    # "focused" wallets: at most this many open positions (bigger books are market makers).
    focused_max_positions: int = 300
    max_positions_per_wallet_fetch: int = 6000

    # --- matching
    retrieval_candidates: int = 5
    retrieval_min_cosine: float = 0.10
    # Jev conditions judged per cycle (each condition is one call with up to 4 candidates).
    judge_budget_per_cycle: int = int(ENV.get("COPYLAB_JUDGE_BUDGET", "4000"))
    judge_concurrency: int = int(ENV.get("COPYLAB_JUDGE_CONCURRENCY", "8"))

    # --- paper trading
    bankroll: float = 100.0
    stake_usd: float = 2.0
    daily_new_money_usd: float = 20.0
    kalshi_fee_rate: float = 0.07
    min_tradeable_price: float = 0.02
    max_tradeable_price: float = 0.98

    # --- LLM
    openai_model: str = ENV.get("COPYLAB_OPENAI_MODEL") or ENV.get("OPENAI_MODEL") or "gpt-6-luna"
    # Same cap as MarketLab's OPENAI_DAILY_BUDGET_USD (one shared ledger, SHARED_LEDGER).
    openai_daily_budget_usd: float = float(
        ENV.get("COPYLAB_OPENAI_DAILY_BUDGET_USD") or ENV.get("OPENAI_DAILY_BUDGET_USD") or "0.90"
    )

    @property
    def openai_key(self) -> str:
        return ENV.get("OPENAI_API_KEY", "")

    @property
    def jev_key(self) -> str:
        return ENV.get("TYPESAFE_API_KEY", "")


SETTINGS = Settings()


def ensure_dirs() -> None:
    for d in (DATA, LOG_DIR, SNAP_DIR):
        d.mkdir(parents=True, exist_ok=True)
