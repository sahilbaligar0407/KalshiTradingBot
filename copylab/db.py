"""SQLite store. One file, WAL mode, written only by the CopyLab daemon."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from copylab.config import DB_PATH, ensure_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS sleeves (
    sleeve_id TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    params TEXT NOT NULL,
    created_at TEXT NOT NULL,
    cash REAL NOT NULL,
    bankroll REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    day TEXT NOT NULL DEFAULT '',
    day_spent REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS snapshots (
    snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    is_morning INTEGER NOT NULL,
    n_wallets INTEGER, n_outcomes INTEGER, n_matched INTEGER, n_candidates INTEGER,
    n_buys INTEGER, n_judged INTEGER, seconds REAL
);

CREATE TABLE IF NOT EXISTS wallet_boards (
    snap_id INTEGER NOT NULL, wallet TEXT NOT NULL,
    rank_day INTEGER, rank_week INTEGER, rank_month INTEGER, rank_all INTEGER,
    n_open INTEGER, open_value REAL, name TEXT,
    PRIMARY KEY (snap_id, wallet)
);

CREATE TABLE IF NOT EXISTS poly_markets (
    condition_id TEXT PRIMARY KEY,
    title TEXT, outcome0 TEXT, outcome1 TEXT, end_date TEXT, slug TEXT, event_slug TEXT,
    first_seen TEXT, judged_at TEXT, judge TEXT,
    best_ticker TEXT, best_orient INTEGER, best_score REAL, best_exact INTEGER,
    n_candidates INTEGER
);

-- orient 0: Kalshi YES == Polymarket outcome 0;  orient 1: Kalshi YES == outcome 1.
CREATE TABLE IF NOT EXISTS judgments (
    condition_id TEXT NOT NULL, ticker TEXT NOT NULL, judge TEXT NOT NULL,
    orient INTEGER, score REAL, exact INTEGER, probs TEXT, cosine REAL, created_at TEXT,
    PRIMARY KEY (condition_id, ticker, judge)
);

CREATE TABLE IF NOT EXISTS kalshi_markets (
    ticker TEXT PRIMARY KEY, event_ticker TEXT, series TEXT, event_title TEXT, title TEXT,
    yes_sub TEXT, rules TEXT, close_time TEXT, category TEXT,
    status TEXT, result TEXT, updated_at TEXT
);

-- One row per (snapshot, Kalshi target): the shared candidate table every sleeve filters.
CREATE TABLE IF NOT EXISTS candidates (
    snap_id INTEGER NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL,
    match_score REAL, exact INTEGER, ask REAL, bid REAL, days_to_res REAL,
    poly_price REAL, avg_entry REAL, value_usd REAL,
    holders TEXT,          -- JSON {wallet: value_usd} (net of hedges)
    sources TEXT,          -- JSON [[condition_id, outcome_index, score, exact], ...]
    PRIMARY KEY (snap_id, ticker, side)
);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sleeve_id TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL,
    qty REAL NOT NULL, entry_price REAL NOT NULL, cost REAL NOT NULL, fee REAL NOT NULL,
    opened_at TEXT NOT NULL, snap_id INTEGER, reason TEXT,
    status TEXT NOT NULL DEFAULT 'open',      -- open | sold | settled
    exit_price REAL, exit_fee REAL, closed_at TEXT, pnl REAL
);
CREATE INDEX IF NOT EXISTS ix_pos_sleeve ON positions(sleeve_id, status);
CREATE INDEX IF NOT EXISTS ix_pos_ticker ON positions(ticker, status);

CREATE TABLE IF NOT EXISTS equity (
    ts TEXT NOT NULL, sleeve_id TEXT NOT NULL,
    cash REAL, mtm REAL, equity REAL, n_open INTEGER, n_closed INTEGER, realized REAL,
    PRIMARY KEY (ts, sleeve_id)
);

CREATE TABLE IF NOT EXISTS trader_scores (
    day TEXT NOT NULL, wallet TEXT NOT NULL, name TEXT,
    n INTEGER, pnl REAL, cost REAL, roi REAL, win_rate REAL, halves_ok INTEGER,
    n_open INTEGER, score REAL, rank INTEGER,
    PRIMARY KEY (day, wallet)
);

CREATE TABLE IF NOT EXISTS llm_picks (
    day TEXT NOT NULL, provider TEXT NOT NULL, pool TEXT NOT NULL,
    ticker TEXT NOT NULL, side TEXT NOT NULL, rank INTEGER, p REAL, reason TEXT,
    PRIMARY KEY (day, provider, pool, ticker, side)
);

CREATE TABLE IF NOT EXISTS llm_spend (day TEXT PRIMARY KEY, usd REAL NOT NULL);
"""


def connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=60, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value)),
    )
