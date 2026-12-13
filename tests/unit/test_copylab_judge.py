"""CopyLab's keyless TF-IDF judge and the shared spend ledger."""

from __future__ import annotations

import asyncio
from decimal import Decimal

from copylab.kalshi import KMarket
from copylab.matcher import PolyCondition, TfidfJudge
from marketlab.ai.cloud import SpendLedger


def _mk(ticker: str, yes_sub: str) -> KMarket:
    kw = {f: "" for f in KMarket.__dataclass_fields__}
    kw.update(ticker=ticker, yes_sub=yes_sub)
    return KMarket(**kw)


def test_tfidf_judge_picks_orientation_and_never_exact():
    c = PolyCondition("c1", "Knicks vs Cavaliers", "Knicks", "Cavaliers", "2026-11-07", "nba-nyk-cle-2026-11-07", "e")
    out = asyncio.run(TfidfJudge().judge(c, [(_mk("A", "Cavaliers"), 0.9), (_mk("B", "Lakers"), 0.9)]))
    assert [(v.ticker, v.orient) for v in out] == [("A", 1)]
    assert out[0].score <= 85 and not out[0].exact


def test_two_processes_share_one_cap(tmp_path):
    path = tmp_path / "s.json"
    a, b = SpendLedger(path, Decimal("0.10")), SpendLedger(path, Decimal("0.10"))
    a.add_spend(Decimal("0.04"))
    b.add_spend(Decimal("0.05"))
    assert a.spent_today() == Decimal("0.09") == b.spent_today()
