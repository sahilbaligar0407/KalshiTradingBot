"""The CopyLab daemon: an hourly trading cycle plus a background matching worker."""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from copylab import kalshi, poly
from copylab.config import JEV_URL, JUDGE, LAYA_URL, OPENAI_SHARE, SETTINGS, SHARED_LEDGER, SNAP_DIR, STOP_FILE
from copylab.db import connect, get_meta, set_meta
from copylab.families import (
    LEVELS,
    Candidate,
    consensus_grid,
    control_grid,
    copy_grid,
    edge_ok,
    level_ok,
    precompute_counts,
    sleeve_id,
    tradeable,
)
from copylab.matcher import KalshiIndex, OpenAIJudge, TfidfJudge, PolyCondition, SystemOneJudge, judge_many, poly_doc
from copylab.net import Net

log = logging.getLogger("copylab.engine")
S = SETTINGS


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(t: datetime | None = None) -> str:
    return (t or utcnow()).isoformat(timespec="seconds")


class Engine:
    def __init__(self) -> None:
        self.conn = connect()
        self.net = Net()
        # Pick scorers (llm_pick sleeves). Laya runs locally on the GPU; Jev is TypeSafe's API.
        self.scorers = {
            "laya": SystemOneJudge(self.net, "laya", LAYA_URL),
            "jev": SystemOneJudge(self.net, "jev", JEV_URL, S.jev_key, model="jev-latest"),
        }
        # Market matching: Jev by default. Laya could not tell matching pairs from wrong ones
        # in the 2026-11-08 test (0.81-0.99 "same bet" on wrong pairs), see docs/COPYLAB.md.
        self.judge = self.scorers[JUDGE] if JUDGE in self.scorers else self.scorers["jev"]
        self.openai: OpenAIJudge | None = None
        self.index: KalshiIndex | None = None
        self.index_at = 0.0
        self.pending: dict[str, tuple[float, PolyCondition]] = {}
        self.judged: set[str] = {
            r[0] for r in self.conn.execute("SELECT condition_id FROM poly_markets WHERE judge=?", (self.judge.name,))
        }
        self.sleeves: dict[str, dict[str, Any]] = {}
        self.stop = False

    # ------------------------------------------------------------------ setup

    async def init_openai(self) -> None:
        if not S.openai_key:
            log.info("openai: no key; openai llm_pick sleeves will stay idle")
            return

        from decimal import Decimal

        from marketlab.ai.cloud import SpendLedger  # one ledger file shared with the daemon

        ledger = SpendLedger(SHARED_LEDGER, Decimal(str(S.openai_daily_budget_usd)))
        share = Decimal(str(OPENAI_SHARE))

        def spend(usd: float) -> bool:
            # usd == 0 is the pre-call check: stay under our share of the cap, and keep
            # room for one worst-case call so a burst cannot push the day past the cap.
            if usd:
                ledger.add_spend(Decimal(str(usd)))
            return ledger.spent_today() + Decimal("0.004") < ledger.daily_cap * share

        judge = OpenAIJudge(self.net, S.openai_key, S.openai_model, spend)
        j = await judge.chat_json("Reply with JSON.", 'Return {"ok": true}.', max_tokens=20)
        if j and j.get("ok"):
            self.openai = judge
            log.info("openai: %s ready", S.openai_model)
        else:
            log.warning("openai: key rejected or model unavailable; openai llm_pick sleeves idle")

    async def pick_judge(self) -> None:
        """Choose the market-matching judge. ``auto``: openai -> jev -> keyless tfidf."""
        want = JUDGE
        if want == "auto":
            want = "tfidf"
            if self.openai is not None:
                want = "openai"
            elif S.jev_key:
                probe = await self.scorers["jev"].ask({"a": "x"}, {"q": {"type": "yesno", "instructions": "Is 1 less than 2?"}})
                if probe is not None:
                    want = "jev"
                else:
                    log.warning("jev unavailable (no credits?); falling back to tfidf matching")
            else:
                log.info("no openai/jev judge usable; matching with keyless tfidf")
        if want == "openai" and self.openai is not None:
            self.judge = self.openai
        elif want == "tfidf" or want == "openai":
            self.judge = TfidfJudge()
        else:
            self.judge = self.scorers.get(want, self.scorers["jev"])
        self.judged = {
            r[0] for r in self.conn.execute("SELECT condition_id FROM poly_markets WHERE judge=?", (self.judge.name,))
        }
        log.info("matching judge: %s", self.judge.name)

    def load_sleeves(self) -> None:
        self.sleeves = {}
        for r in self.conn.execute("SELECT * FROM sleeves WHERE status='active'"):
            d = dict(r)
            d["params"] = json.loads(d["params"])
            self.sleeves[d["sleeve_id"]] = d

    def ensure_sleeves(self, grid: list[tuple[str, dict[str, Any]]]) -> int:
        now = iso()
        added = 0
        for family, params in grid:
            sid = sleeve_id(family, params)
            if sid in self.sleeves:
                continue
            exists = self.conn.execute("SELECT 1 FROM sleeves WHERE sleeve_id=?", (sid,)).fetchone()
            if exists:
                continue
            self.conn.execute(
                "INSERT INTO sleeves(sleeve_id,family,params,created_at,cash,bankroll) VALUES(?,?,?,?,?,?)",
                (sid, family, json.dumps(params, sort_keys=True), now, S.bankroll, S.bankroll),
            )
            added += 1
        if added:
            self.load_sleeves()
        return added

    # ------------------------------------------------------------------ catalogue

    async def refresh_catalogue(self) -> None:
        t = time.time()
        markets = await kalshi.catalogue(self.net)
        if len(markets) < 1000:
            log.warning("catalogue too small (%d); keeping the old index", len(markets))
            return
        self.index = await asyncio.to_thread(KalshiIndex, markets)
        self.index_at = time.time()
        rows = [
            (m.ticker, m.event_ticker, m.series, m.event_title, m.title, m.yes_sub, m.rules, m.close_time, m.category, m.status, iso())
            for m in markets
        ]
        self.conn.execute("BEGIN")
        self.conn.executemany(
            "INSERT INTO kalshi_markets(ticker,event_ticker,series,event_title,title,yes_sub,rules,close_time,category,status,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET status=excluded.status, close_time=excluded.close_time, updated_at=excluded.updated_at",
            rows,
        )
        self.conn.execute("COMMIT")
        log.info("catalogue: %d markets indexed in %.0fs", len(markets), time.time() - t)

    # ------------------------------------------------------------------ matching worker

    async def judge_worker(self) -> None:
        while not self.stop:
            if self.index is None or not self.pending:
                await asyncio.sleep(15)
                continue
            batch = sorted(self.pending.items(), key=lambda kv: -kv[1][0])[:64]
            for cid, _ in batch:
                self.pending.pop(cid, None)
            conds = [c for _, (_, c) in batch]
            docs = [poly_doc(c.title, c.outcome0, c.outcome1, c.slug, c.end_date) for c in conds]
            cands = await asyncio.to_thread(
                self.index.candidates, docs, [c.end_date for c in conds], S.retrieval_candidates, [c.slug for c in conds]
            )
            verdicts = await judge_many(self.judge, list(zip(conds, cands)))
            now = iso()
            self.conn.execute("BEGIN")
            for c, cl in zip(conds, cands):
                vs = verdicts.get(c.condition_id)
                if vs is None and cl:
                    continue  # judge failed; retry next time it is seen
                best = max(vs or [], key=lambda v: (v.score, v.exact), default=None)
                for v in vs or []:
                    self.conn.execute(
                        "INSERT OR REPLACE INTO judgments VALUES(?,?,?,?,?,?,?,?,?)",
                        (c.condition_id, v.ticker, self.judge.name, v.orient, v.score, int(v.exact), json.dumps(v.probs), v.cosine, now),
                    )
                self.conn.execute(
                    "UPDATE poly_markets SET judged_at=?, judge=?, best_ticker=?, best_orient=?, best_score=?, best_exact=?, n_candidates=? WHERE condition_id=?",
                    (
                        now,
                        self.judge.name,
                        best.ticker if best else None,
                        best.orient if best else None,
                        best.score if best else None,
                        int(best.exact) if best else None,
                        len(cl),
                        c.condition_id,
                    ),
                )
                self.judged.add(c.condition_id)
            self.conn.execute("COMMIT")

    # ------------------------------------------------------------------ trader scores

    async def rescore(self, books: dict[str, poly.WalletBook]) -> list[dict[str, Any]]:
        day = utcnow().date().isoformat()
        sem = asyncio.Semaphore(8)

        async def one(w: str) -> tuple[str, dict[str, Any]]:
            async with sem:
                rows = await poly.closed_rows(self.net, w)
            return w, poly.score_record(rows + books[w].settled)

        results = await asyncio.gather(*(one(w) for w in books))
        scored = []
        for w, rec in results:
            b = books[w]
            eligible = rec["n"] >= 20 and rec["pnl"] > 0 and rec["halves_ok"] and 1 <= len(b.open) <= S.focused_max_positions
            scored.append({"wallet": w, "name": b.name, "n_open": len(b.open), "eligible": eligible, **rec})
        scored.sort(key=lambda r: (r["eligible"], r["score"]), reverse=True)
        self.conn.execute("BEGIN")
        for i, r in enumerate(scored):
            self.conn.execute(
                "INSERT OR REPLACE INTO trader_scores VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (day, r["wallet"], r["name"], r["n"], r["pnl"], r["cost"], r["roi"], r["win_rate"], r["halves_ok"], r["n_open"], r["score"], i + 1 if r["eligible"] else None),
            )
        self.conn.execute("COMMIT")
        set_meta(self.conn, "scored_at", time.time())
        elig = [r for r in scored if r["eligible"]]
        log.info("scored %d wallets, %d eligible to copy", len(scored), len(elig))
        return elig

    def todays_ranked(self) -> list[str]:
        row = self.conn.execute("SELECT max(day) FROM trader_scores").fetchone()
        if not row or not row[0]:
            return []
        return [
            r[0]
            for r in self.conn.execute(
                "SELECT wallet FROM trader_scores WHERE day=? AND rank IS NOT NULL ORDER BY rank", (row[0],)
            )
        ]

    # ------------------------------------------------------------------ build the candidate table

    def build_outcomes(self, books: dict[str, poly.WalletBook]):
        """(condition, outcome) -> holders, after dropping wallets that hold both sides."""
        outcomes: dict[tuple[str, int], dict[str, tuple[float, float, int]]] = defaultdict(dict)
        meta: dict[str, PolyCondition] = {}
        for w, b in books.items():
            per_cond: dict[str, list[poly.Holding]] = defaultdict(list)
            for h in b.open:
                if h.value >= S.min_position_usd and h.condition_id:
                    per_cond[h.condition_id].append(h)
            for cid, hs in per_cond.items():
                if len({h.outcome_index for h in hs}) > 1:
                    continue
                h = hs[0]
                outcomes[(cid, h.outcome_index)][w] = (h.value, h.avg_price, h.first_entry_at)
                if cid not in meta:
                    o0, o1 = (h.outcome, h.opposite_outcome) if h.outcome_index == 0 else (h.opposite_outcome, h.outcome)
                    meta[cid] = PolyCondition(cid, h.title, o0, o1, h.end_date, h.slug, h.event_slug)
        return outcomes, meta

    def register_conditions(self, outcomes, meta) -> None:
        now = iso()
        weight: dict[str, float] = defaultdict(float)
        for (cid, _oi), hs in outcomes.items():
            weight[cid] += len(hs) * 10 + sum(v for v, _, _ in hs.values()) / 1e4
        self.conn.execute("BEGIN")
        for cid, c in meta.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO poly_markets(condition_id,title,outcome0,outcome1,end_date,slug,event_slug,first_seen) VALUES(?,?,?,?,?,?,?,?)",
                (cid, c.title, c.outcome0, c.outcome1, c.end_date, c.slug, c.event_slug, now),
            )
        self.conn.execute("COMMIT")
        # Kalshi lists new contracts daily (games a few days out), so a still-held market that
        # had no twin is asked again once a day, after the newer markets it might match.
        stale = iso(datetime.fromtimestamp(time.time() - 86400, UTC))
        for (cid,) in self.conn.execute(
            "SELECT condition_id FROM poly_markets WHERE judge=? AND judged_at < ? AND (best_score IS NULL OR best_score < 60)",
            (self.judge.name, stale),
        ).fetchall():
            if cid in meta:
                self.judged.discard(cid)
        for cid, c in meta.items():
            if cid not in self.judged:
                self.pending[cid] = (weight[cid], c)

    def build_candidates(self, outcomes, meta) -> list[Candidate]:
        best = {
            r[0]: (r[1], int(r[2]), float(r[3]), bool(r[4]))
            for r in self.conn.execute(
                "SELECT condition_id,best_ticker,best_orient,best_score,best_exact FROM poly_markets "
                "WHERE judge=? AND best_ticker IS NOT NULL AND best_score >= 60",
                (self.judge.name,),
            )
        }
        targets: dict[tuple[str, str], Candidate] = {}
        for (cid, oi), hs in outcomes.items():
            b = best.get(cid)
            if not b:
                continue
            ticker, orient, score, exact = b
            side = "yes" if orient == oi else "no"
            c = targets.get((ticker, side))
            if c is None:
                c = targets[(ticker, side)] = Candidate(ticker, side, score, exact, None, None, None, "", title=meta[cid].title if cid in meta else "")
            c.sources.append((cid, oi, score, exact))
            c.score = max(c.score, score)
            c.exact = c.exact or exact
            for lvl in LEVELS:
                if level_ok(lvl, score, exact):
                    lh = c.holders.setdefault(lvl, {})
                    for w, (v, avg, t) in hs.items():
                        if w in lh:
                            v0, a0, t0 = lh[w]
                            lh[w] = (v0 + v, (v0 * a0 + v * avg) / (v0 + v), min(t0, t))
                        else:
                            lh[w] = (v, avg, t)
        # A wallet on both sides of one Kalshi contract is hedged there, not a holder.
        for (ticker, side), c in targets.items():
            other = targets.get((ticker, "no" if side == "yes" else "yes"))
            if other:
                for lvl, lh in c.holders.items():
                    both = set(lh) & set(other.holders.get(lvl, {}))
                    for w in both:
                        lh.pop(w, None)
        return list(targets.values())

    # ------------------------------------------------------------------ positions

    def open_positions(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.conn.execute("SELECT * FROM positions WHERE status='open'"):
            out[r["sleeve_id"]].append(dict(r))
        return out

    def traded_tickers(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for r in self.conn.execute("SELECT sleeve_id, ticker FROM positions"):
            out[r[0]].add(r[1])
        return out

    def settle_and_mark(self, quotes: dict[str, kalshi.Quote]) -> dict[str, float]:
        """Settle finished contracts; return mark-to-market value of open positions per sleeve."""
        now = iso()
        mtm: dict[str, float] = defaultdict(float)
        self.conn.execute("BEGIN")
        for r in self.conn.execute("SELECT * FROM positions WHERE status='open'").fetchall():
            q = quotes.get(r["ticker"])
            if q is None:
                mtm[r["sleeve_id"]] += r["cost"]  # no quote this cycle: carry at cost
                continue
            if q.result in ("yes", "no"):
                payout = r["qty"] * (1.0 if q.result == r["side"] else 0.0)
                pnl = payout - r["cost"] - r["fee"]
                self.conn.execute(
                    "UPDATE positions SET status='settled', exit_price=?, exit_fee=0, closed_at=?, pnl=? WHERE id=?",
                    (1.0 if q.result == r["side"] else 0.0, now, pnl, r["id"]),
                )
                self.conn.execute("UPDATE sleeves SET cash=cash+? WHERE sleeve_id=?", (payout, r["sleeve_id"]))
                if r["sleeve_id"] in self.sleeves:
                    self.sleeves[r["sleeve_id"]]["cash"] += payout
                continue
            bid = q.bid(r["side"]) or 0.0
            mtm[r["sleeve_id"]] += r["qty"] * bid
        self.conn.execute("COMMIT")
        return mtm

    def snapshot_equity(self, mtm: dict[str, float]) -> None:
        now = iso()
        stats = {
            r[0]: (r[1], r[2], r[3] or 0.0)
            for r in self.conn.execute(
                "SELECT sleeve_id, sum(status='open'), sum(status!='open'), sum(CASE WHEN status!='open' THEN pnl END) FROM positions GROUP BY sleeve_id"
            )
        }
        rows = []
        for sid, s in self.sleeves.items():
            n_open, n_closed, realized = stats.get(sid, (0, 0, 0.0))
            rows.append((now, sid, s["cash"], mtm.get(sid, 0.0), s["cash"] + mtm.get(sid, 0.0), n_open, n_closed, realized))
        self.conn.execute("BEGIN")
        self.conn.executemany("INSERT OR REPLACE INTO equity VALUES(?,?,?,?,?,?,?,?)", rows)
        self.conn.execute("COMMIT")

    # ------------------------------------------------------------------ decisions

    async def llm_picks(self, cands: list[Candidate], day: str) -> dict[tuple[str, str], list[tuple[str, str]]]:
        """(provider, level) -> ranked [(ticker, side)] for today, computed once a day."""
        out: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for provider in ("laya", "jev", "openai"):
            for lvl in ("90", "70"):
                rows = self.conn.execute(
                    "SELECT ticker, side FROM llm_picks WHERE day=? AND provider=? AND pool=? ORDER BY rank", (day, provider, lvl)
                ).fetchall()
                if rows:
                    out[(provider, lvl)] = [(r[0], r[1]) for r in rows]
                    continue
                pool = [
                    c
                    for c in cands
                    if c.counts.get((lvl, "union", "all"), (0,))[0] >= 2 and tradeable(c, 0.05, 0.95)
                ]
                pool.sort(key=lambda c: -c.counts[(lvl, "union", "all")][0])
                pool = pool[:120]
                picks: list[tuple[str, str, float, str]] = []
                if provider in self.scorers and pool:
                    picks = await self._scored_picks(pool, lvl, self.scorers[provider])
                elif provider == "openai" and pool and self.openai is not None:
                    picks = await self._openai_picks(pool, lvl)
                if not picks:
                    out[(provider, lvl)] = []
                    continue
                self.conn.execute("BEGIN")
                for rank, (t, s, p, why) in enumerate(picks):
                    self.conn.execute(
                        "INSERT OR REPLACE INTO llm_picks VALUES(?,?,?,?,?,?,?,?)", (day, provider, lvl, t, s, rank + 1, p, why[:300])
                    )
                self.conn.execute("COMMIT")
                out[(provider, lvl)] = [(t, s) for t, s, _, _ in picks]
        return out

    def _pick_state(self, c: Candidate, lvl: str) -> dict[str, Any]:
        row = self.conn.execute("SELECT event_title,title,yes_sub,rules FROM kalshi_markets WHERE ticker=?", (c.ticker,)).fetchone()
        n, val, avg = c.counts[(lvl, "union", "all")]
        return {
            "kalshi_contract": {
                "event": row[0] if row else "",
                "contract": row[1] if row else c.ticker,
                "yes_means": row[2] if row else "",
                "rules": (row[3] if row else "")[:500],
            },
            "position": f"buy {c.side.upper()} at {c.ask:.2f} (pays $1 if the contract resolves {c.side.upper()})",
            "top_traders_holding": n,
            "their_average_entry": round(avg, 3),
            "their_total_usd": round(val),
            "days_to_resolution": round(c.days, 1) if c.days is not None else None,
        }

    async def _scored_picks(self, pool: list[Candidate], lvl: str, scorer: SystemOneJudge) -> list[tuple[str, str, float, str]]:
        sem = asyncio.Semaphore(8)
        scored: list[tuple[float, Candidate, float]] = []

        async def one(c: Candidate) -> None:
            q = {
                "wins": {
                    "type": "noul",
                    "instructions": f"Will this contract resolve {c.side.upper()}, so that buying {c.side.upper()} pays out?",
                }
            }
            async with sem:
                ans = await scorer.ask(self._pick_state(c, lvl), q)
            p = ((ans or {}).get("wins") or {}).get("noul")
            if isinstance(p, int | float):
                scored.append((float(p) - (c.ask or 1), c, float(p)))

        await asyncio.gather(*(one(c) for c in pool))
        scored.sort(key=lambda x: -x[0])
        return [(c.ticker, c.side, p, f"p={p:.2f} ask={c.ask:.2f}") for edge, c, p in scored if edge >= 0.03][:10]

    async def _openai_picks(self, pool: list[Candidate], lvl: str) -> list[tuple[str, str, float, str]]:
        lines = []
        for i, c in enumerate(pool[:80]):
            st = self._pick_state(c, lvl)
            lines.append(
                {
                    "id": i,
                    "contract": f"{st['kalshi_contract']['event']} - {st['kalshi_contract']['contract']} ({st['kalshi_contract']['yes_means']})",
                    "buy": c.side.upper(),
                    "ask": c.ask,
                    "holders": st["top_traders_holding"],
                    "avg_entry": st["their_average_entry"],
                    "usd": st["their_total_usd"],
                    "days": st["days_to_resolution"],
                }
            )
        system = (
            "You pick prediction-market bets. Each row is a Kalshi contract that several of Polymarket's "
            "top-100 traders currently hold, with the price we would pay now. Choose up to 10 rows with "
            "the best expected value at that price, best first. Reply JSON: "
            '{"picks": [{"id": 3, "p": 0.71, "reason": "..."}]} where p is your probability it pays out.'
        )
        j = await self.openai.chat_json(system, json.dumps(lines), max_tokens=900)
        out = []
        for row in (j or {}).get("picks") or []:
            try:
                c = pool[int(row["id"])]
                out.append((c.ticker, c.side, float(row.get("p", 0)), str(row.get("reason", ""))))
            except (KeyError, ValueError, IndexError, TypeError):
                continue
        return out[:10]

    def wants(
        self,
        s: dict[str, Any],
        cands: list[Candidate],
        by_key: dict[tuple[str, str], Candidate],
        wallet_targets: dict[str, list[Candidate]],
        ranked: list[str],
        picks: dict[tuple[str, str], list[tuple[str, str]]],
        morning: bool,
        day: str,
    ) -> list[tuple[Candidate, str]]:
        fam, p = s["family"], s["params"]
        lo, hi = S.min_tradeable_price, S.max_tradeable_price
        out: list[tuple[float, Candidate, str]] = []
        if fam in ("consensus", "fade"):
            if p["cadence"] == "morning" and not morning:
                return []
            key = (p["min_match"], p["board"], p["wallets"])
            for c in cands:
                n, val, avg = c.counts.get(key, (0, 0.0, 0.0))
                if n < p["min_holders"]:
                    continue
                if fam == "fade":
                    c2 = by_key.get((c.ticker, "no" if c.side == "yes" else "yes"))
                    target = c2 if c2 is not None else _flip(c)
                    if not tradeable(target, lo, hi):
                        continue
                    out.append((n * 1e7 + val, target, f"fade {n} holders"))
                    continue
                if not tradeable(c, lo, hi):
                    continue
                if p["price"] == "edge" and not edge_ok(c, avg):
                    continue
                out.append((n * 1e7 + val, c, f"{n} holders ${val:,.0f} avg {avg:.2f}"))
        elif fam == "random":
            if not morning:
                return []
            key = (p["min_match"], p["board"], "all")
            pool = [c for c in cands if c.counts.get(key, (0,))[0] >= p["min_holders"] and tradeable(c, 0.05, 0.95)]
            pool.sort(key=lambda c: c.key)
            rng = random.Random(f"{p['seed']}-{day}")
            chosen = rng.sample(pool, min(p["picks"], len(pool)))
            out = [(-i, c, "random") for i, c in enumerate(chosen)]
        elif fam == "llm_pick":
            if not morning:
                return []
            for i, key in enumerate(picks.get((p["provider"], p["min_match"]), [])[: p["k"]]):
                c = by_key.get(key)
                if c is not None and tradeable(c, lo, hi):
                    out.append((-i, c, f"{p['provider']} pick #{i + 1}"))
        elif fam in ("copy_single", "copy_group", "copy_topk"):
            lvl = p["min_match"]
            if fam == "copy_single":
                wallets = [p["wallet"]]
                need = 1
            elif fam == "copy_group":
                wallets = p["wallets"]
                need = 2 if p["mode"] == "quorum2" else 1
            else:
                wallets = ranked[: p["k"]]
                if len(wallets) < p["k"]:
                    return []
                need = (p["k"] // 2 + 1) if p["mode"] == "majority" else 1
            created = datetime.fromisoformat(s["created_at"]).timestamp()
            seen: dict[tuple[str, str], Candidate] = {}
            for w in wallets:
                for c in wallet_targets.get(w, []):
                    seen[c.key] = c
            for c in seen.values():
                hs = c.holders.get(lvl, {})
                held = [w for w in wallets if w in hs]
                if len(held) < need or not tradeable(c, lo, hi):
                    continue
                if fam == "copy_single" and p["seed"] == "new_only" and hs[held[0]][2] <= created:
                    continue
                val = sum(hs[w][0] for w in held)
                out.append((len(held) * 1e7 + val, c, f"copy {len(held)}/{len(wallets)} ${val:,.0f}"))
        out.sort(key=lambda x: -x[0])
        return [(c, why) for _, c, why in out]

    # ------------------------------------------------------------------ the cycle

    async def cycle(self) -> None:
        t0 = time.time()
        now = utcnow()
        day = now.date().isoformat()
        morning = now.hour >= S.morning_hour_utc and get_meta(self.conn, "morning_day") != day
        if self.index is None or time.time() - self.index_at > S.catalogue_refresh_hours * 3600:
            await self.refresh_catalogue()

        roster = get_meta(self.conn, "roster") or []
        books, boards = await poly.snapshot_books(self.net, [r["wallet"] for r in roster])
        ok_books = sum(1 for b in books.values() if b.ok)
        log.info("books: %d wallets (%d ok), %d open positions", len(books), ok_books, sum(len(b.open) for b in books.values()))
        if ok_books < 0.5 * max(len(books), 1):
            log.warning("too many wallet fetches failed; skipping this cycle's decisions")
            return

        snap_id = self.conn.execute(
            "INSERT INTO snapshots(ts,is_morning) VALUES(?,?)", (iso(now), int(morning))
        ).lastrowid
        wallet_info = {w: (b.ranks, len(b.open)) for w, b in books.items()}
        self.conn.execute("BEGIN")
        self.conn.executemany(
            "INSERT INTO wallet_boards VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (snap_id, w, b.ranks.get("day"), b.ranks.get("week"), b.ranks.get("month"), b.ranks.get("all"), len(b.open), sum(h.value for h in b.open), b.name)
                for w, b in books.items()
            ],
        )
        self.conn.execute("COMMIT")
        if morning:
            path = SNAP_DIR / f"books_{day}.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump({w: {"ranks": b.ranks, "name": b.name, "open": [asdict(h) for h in b.open]} for w, b in books.items()}, f)

        # Track records: rescore daily; the copy roster is frozen at the first scoring.
        scored_at = get_meta(self.conn, "scored_at", 0)
        if time.time() - scored_at > S.trader_rescore_hours * 3600:
            elig = await self.rescore(books)
            if not roster and elig:
                roster = [{"wallet": r["wallet"], "rank": i + 1, "name": r["name"]} for i, r in enumerate(elig[:20])]
                set_meta(self.conn, "roster", roster)
                set_meta(self.conn, "roster_at", iso())
                log.info("copy roster frozen: %s", ", ".join(f"{r['rank']}:{r['name'] or r['wallet'][:10]}" for r in roster))
        added = self.ensure_sleeves(consensus_grid() + control_grid() + (copy_grid(roster) if roster else []))
        if added:
            log.info("created %d sleeves (%d active)", added, len(self.sleeves))

        outcomes, meta = self.build_outcomes(books)
        self.register_conditions(outcomes, meta)
        cands = self.build_candidates(outcomes, meta)

        open_pos = self.open_positions()
        tickers = {c.ticker for c in cands} | {p["ticker"] for ps in open_pos.values() for p in ps}
        quotes = await kalshi.quotes(self.net, list(tickers))
        for c in cands:
            q = quotes.get(c.ticker)
            if q:
                c.ask, c.bid, c.status = q.ask(c.side), q.bid(c.side), q.status
                c.days = kalshi.days_until(q.close_time, now)
        await asyncio.to_thread(precompute_counts, cands, wallet_info, S.focused_max_positions)
        cands = [c for c in cands if c.counts]

        self.conn.execute("BEGIN")
        self.conn.executemany(
            "INSERT OR REPLACE INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    snap_id, c.ticker, c.side, c.score, int(c.exact), c.ask, c.bid, c.days, None,
                    c.counts.get(("60", "union", "all"), (0, 0, 0))[2],
                    c.counts.get(("60", "union", "all"), (0, 0, 0))[1],
                    json.dumps({w: round(v[0], 2) for w, v in c.holders.get("60", {}).items()}),
                    json.dumps(c.sources),
                )
                for c in cands
            ],
        )
        self.conn.execute("COMMIT")

        mtm = self.settle_and_mark(quotes)

        by_key = {c.key: c for c in cands}
        wallet_targets: dict[str, list[Candidate]] = defaultdict(list)
        for c in cands:
            for w in c.holders.get("60", {}):
                wallet_targets[w].append(c)
        ranked = self.todays_ranked()
        picks = await self.llm_picks(cands, day) if morning else {}

        n_buys = await self.execute(cands, by_key, wallet_targets, ranked, picks, morning, day, snap_id, open_pos, books, quotes)
        mtm = self.settle_and_mark(quotes)
        self.snapshot_equity(mtm)
        if morning:
            set_meta(self.conn, "morning_day", day)
        secs = time.time() - t0
        self.conn.execute(
            "UPDATE snapshots SET n_wallets=?, n_outcomes=?, n_matched=?, n_candidates=?, n_buys=?, n_judged=?, seconds=? WHERE snap_id=?",
            (len(books), len(outcomes), len(self.judged), len(cands), n_buys, self.judge.calls, secs, snap_id),
        )
        log.info(
            "cycle %d done in %.0fs: morning=%s outcomes=%d judged=%d pending=%d candidates=%d buys=%d",
            snap_id, secs, morning, len(outcomes), len(self.judged), len(self.pending), len(cands), n_buys,
        )

    async def execute(self, cands, by_key, wallet_targets, ranked, picks, morning, day, snap_id, open_pos, books, quotes) -> int:
        traded = self.traded_tickers()
        plans: dict[str, list[tuple[Candidate, str]]] = {}
        demand: dict[str, int] = defaultdict(int)
        for sid, s in self.sleeves.items():
            if s["day"] != day:
                s["day"], s["day_spent"] = day, 0.0
            room = min(s["cash"], S.daily_new_money_usd - s["day_spent"])
            if room < 0.5:
                continue
            want = []
            for c, why in self.wants(s, cands, by_key, wallet_targets, ranked, picks, morning, day):
                if c.ticker in traded[sid]:
                    continue
                want.append((c, why))
                if len(want) >= int(room / S.stake_usd) + 3:
                    break
            if want:
                plans[sid] = want
                for c, _ in want:
                    demand[c.ticker] += 1

        # One order book per contract per cycle, most-wanted first.
        books_k: dict[str, dict[str, list[tuple[float, float]]] | None] = {}
        sem = asyncio.Semaphore(8)

        async def fetch(t: str) -> None:
            async with sem:
                books_k[t] = await kalshi.asks_book(self.net, t)

        top = sorted(demand, key=lambda t: -demand[t])[:800]
        await asyncio.gather(*(fetch(t) for t in top))

        now = iso()
        n_buys = 0
        self.conn.execute("BEGIN")
        for sid, want in plans.items():
            s = self.sleeves[sid]
            for c, why in want:
                room = min(s["cash"], S.daily_new_money_usd - s["day_spent"])
                stake = min(S.stake_usd, room)
                if stake < 0.5:
                    break
                ob = books_k.get(c.ticker)
                if not ob or not ob.get(c.side):
                    continue
                qty, cost = kalshi.walk(ob[c.side], stake, S.max_tradeable_price)
                if qty < 1:
                    continue
                f = kalshi.fee(qty, cost / qty)
                self.conn.execute(
                    "INSERT INTO positions(sleeve_id,ticker,side,qty,entry_price,cost,fee,opened_at,snap_id,reason) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (sid, c.ticker, c.side, qty, cost / qty, cost, f, now, snap_id, why),
                )
                s["cash"] -= cost + f
                s["day_spent"] += cost + f
                traded[sid].add(c.ticker)
                n_buys += 1
            self.conn.execute(
                "UPDATE sleeves SET cash=?, day=?, day_spent=? WHERE sleeve_id=?", (s["cash"], s["day"], s["day_spent"], sid)
            )

        # copy_single with exit=mirror: sell when the copied wallet no longer holds it.
        for sid, s in self.sleeves.items():
            if s["family"] != "copy_single" or s["params"].get("exit") != "mirror":
                continue
            w = s["params"]["wallet"]
            b = books.get(w)
            if b is None or not b.ok:
                continue
            still = {c.key for c in wallet_targets.get(w, [])}
            for pos in open_pos.get(sid, []):
                if (pos["ticker"], pos["side"]) in still:
                    continue
                q = quotes.get(pos["ticker"])
                if q is None or q.result:
                    continue
                bid = q.bid(pos["side"]) or 0.0
                proceeds = pos["qty"] * bid
                f = kalshi.fee(pos["qty"], bid) if bid > 0 else 0.0
                pnl = proceeds - f - pos["cost"] - pos["fee"]
                self.conn.execute(
                    "UPDATE positions SET status='sold', exit_price=?, exit_fee=?, closed_at=?, pnl=? WHERE id=? AND status='open'",
                    (bid, f, now, pnl, pos["id"]),
                )
                s["cash"] += proceeds - f
                self.conn.execute("UPDATE sleeves SET cash=? WHERE sleeve_id=?", (s["cash"], sid))
        self.conn.execute("COMMIT")
        return n_buys

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        self.load_sleeves()
        await self.init_openai()
        await self.pick_judge()
        worker = asyncio.create_task(self.judge_worker())
        try:
            while not self.stop:
                started = time.time()
                try:
                    await self.cycle()
                except Exception:
                    log.exception("cycle failed")
                    try:
                        self.conn.execute("ROLLBACK")
                    except Exception:  # noqa: BLE001
                        pass
                # Next cycle on the next hour boundary (+2 min), checking the stop file meanwhile.
                period = S.cycle_minutes * 60
                next_at = (int(started // period) + 1) * period + 120
                while time.time() < next_at and not self.stop:
                    if STOP_FILE.exists():
                        log.info("stop file found; exiting")
                        self.stop = True
                        break
                    if worker.done():
                        log.error("judge worker died: %s; restarting it", worker.exception())
                        worker = asyncio.create_task(self.judge_worker())
                    await asyncio.sleep(10)
        finally:
            self.stop = True
            worker.cancel()
            await self.net.close()


def _flip(c: Candidate) -> Candidate:
    """The other side of a contract when no holder sits on it (prices from the same quote)."""
    return Candidate(
        c.ticker, "no" if c.side == "yes" else "yes", c.score, c.exact,
        ask=(round(1 - c.bid, 4) if c.bid else None), bid=(round(1 - c.ask, 4) if c.ask else None),
        days=c.days, status=c.status, title=c.title,
    )
