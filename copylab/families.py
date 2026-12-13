"""The algo grid. Every sleeve is (family, params); its id is a hash of both, so a restart
finds the same sleeve and its bankroll.

Families
--------
consensus   buy what >= min_holders of a leaderboard's top 100 hold, on a Kalshi twin
            whose match clears min_match.  board x min_holders x min_match x price rule x
            cadence x wallet filter = 1200 sleeves.
fade        the opposite side of a consensus pick (control: is the crowd worth fading?)
random      random picks from a consensus pool (control: does selection matter at all?)
llm_pick    an AI picks the best k from the consensus pool (Laya or Jev scores each
            contract's chance of paying out; OpenAI reads the whole list).
copy_single blindly copy one wallet with a strong realized record (frozen roster).
copy_group  copy a fixed pair/triple from the roster: anything any of them holds (union) or
            what at least two of them hold (quorum2).
copy_topk   copy today's top-k scored wallets: union, or majority agreement.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from typing import Any

BOARDS = ("day", "week", "month", "all", "union")
LEVELS = ("exact", "90", "80", "70", "60")
WALLET_FILTERS = ("all", "focused")


def sleeve_id(family: str, params: dict[str, Any]) -> str:
    h = hashlib.sha1(json.dumps([family, params], sort_keys=True).encode()).hexdigest()[:10]
    return f"{family}-{h}"


def consensus_grid() -> list[tuple[str, dict[str, Any]]]:
    out = []
    for board, mh, lvl, price, cad, wf in itertools.product(
        BOARDS, (1, 2, 3, 5, 7, 10), LEVELS, ("blind", "edge"), ("morning", "hourly"), WALLET_FILTERS
    ):
        out.append(
            ("consensus", {"board": board, "min_holders": mh, "min_match": lvl, "price": price, "cadence": cad, "wallets": wf})
        )
    return out


def control_grid() -> list[tuple[str, dict[str, Any]]]:
    out = []
    for mh, lvl in itertools.product((3, 5, 10), ("exact", "80")):
        out.append(
            ("fade", {"board": "union", "min_holders": mh, "min_match": lvl, "price": "blind", "cadence": "morning", "wallets": "focused"})
        )
    for seed in (1, 2, 3):
        out.append(("random", {"seed": seed, "picks": 5, "board": "union", "min_holders": 2, "min_match": "80"}))
    for provider, lvl, k in itertools.product(("laya", "jev", "openai"), ("90", "70"), (3, 5, 10)):
        out.append(("llm_pick", {"provider": provider, "min_match": lvl, "k": k}))
    return out


def copy_grid(roster: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """roster: [{"wallet", "rank", "name"}] best first, frozen at the first launch."""
    out = []
    for r in roster[:20]:
        for lvl, seed, exit_ in itertools.product(("90", "70"), ("book", "new_only"), ("hold", "mirror")):
            out.append(
                ("copy_single", {"wallet": r["wallet"], "rank": r["rank"], "min_match": lvl, "seed": seed, "exit": exit_})
            )
    top = roster[:8]
    for size in (2, 3):
        for combo in itertools.combinations(top, size):
            # quorum2 on a pair means both must hold it.
            for mode, lvl in itertools.product(("union", "quorum2"), ("90", "70")):
                out.append(
                    (
                        "copy_group",
                        {
                            "wallets": [c["wallet"] for c in combo],
                            "ranks": [c["rank"] for c in combo],
                            "mode": mode,
                            "min_match": lvl,
                        },
                    )
                )
    for k, mode, lvl in itertools.product((2, 3, 5, 10, 20), ("union", "majority"), ("90", "70")):
        out.append(("copy_topk", {"k": k, "mode": mode, "min_match": lvl}))
    return out


# ----------------------------------------------------------------------------- candidates


@dataclass
class Candidate:
    ticker: str
    side: str
    score: float
    exact: bool
    ask: float | None
    bid: float | None
    days: float | None
    status: str
    # level -> wallet -> (value_usd, avg_price, first_entry_at)
    holders: dict[str, dict[str, tuple[float, float, int]]] = field(default_factory=dict)
    sources: list[tuple[str, int, float, bool]] = field(default_factory=list)
    title: str = ""
    # (level, board, wallet_filter) -> (count, value, avg_entry)
    counts: dict[tuple[str, str, str], tuple[int, float, float]] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return (self.ticker, self.side)


def level_ok(level: str, score: float, exact: bool) -> bool:
    return exact if level == "exact" else score >= float(level)


def tradeable(c: Candidate, lo: float, hi: float) -> bool:
    return c.status == "active" and c.ask is not None and lo <= c.ask <= hi


def wallet_in(board: str, wf: str, ranks: dict[str, int], n_open: int, focused_max: int) -> bool:
    if board == "union":
        if not ranks:
            return False
    elif board not in ranks:
        return False
    return wf == "all" or n_open <= focused_max


def precompute_counts(cands: list[Candidate], wallet_info: dict[str, tuple[dict[str, int], int]], focused_max: int) -> None:
    for c in cands:
        for lvl, hs in c.holders.items():
            for board in BOARDS:
                for wf in WALLET_FILTERS:
                    n = 0
                    val = 0.0
                    wsum = 0.0
                    for w, (v, avg, _t) in hs.items():
                        ranks, n_open = wallet_info.get(w, ({}, 0))
                        if wallet_in(board, wf, ranks, n_open, focused_max):
                            n += 1
                            val += v
                            wsum += v * avg
                    if n:
                        c.counts[(lvl, board, wf)] = (n, val, wsum / val if val else 0.0)


def edge_ok(c: Candidate, avg_entry: float) -> bool:
    return c.ask is not None and 0.05 <= c.ask <= 0.90 and c.ask <= avg_entry + 0.10
