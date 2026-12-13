"""Polymarket condition -> Kalshi contract matching: TF-IDF retrieval, then an AI judge.

Retrieval is lexical over each Kalshi market's event title, title, YES label and rules,
plus synthetic tokens that line up game listings across venues:
``KXNBAGAME-26NOV07NYKCLE`` and ``nba-nyk-cle-2026-11-07`` both yield ``d26nov07``,
``tnykcle`` and ``lgnba``.

The judge (Laya running locally by default; Jev or OpenAI optional) grades each candidate in both
orientations - Kalshi YES == Polymarket outcome 0, or == outcome 1 - as exact / close /
related / none. The match score is 100*P(exact) + 85*P(close) + 65*P(related) for the
better orientation, so sleeves can draw lines at exact, 90, 80, 70 or 60.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from copylab.config import OPENAI_URL, SETTINGS
from copylab.kalshi import KMarket, parse_ts
from copylab.net import Net

log = logging.getLogger("copylab.match")

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_STOP = set(
    "the a an of to in on for will be by and or is at vs win wins winner market resolves yes no "
    "if then this that it as with from game which who what when".split()
)
_KX_EVENT = re.compile(r"^(\d{2}[A-Z]{3}\d{2})(\d{4})?([A-Z]{2,})$")
_POLY_GAME = re.compile(r"^([a-z0-9]+)-([a-z0-9]+)-([a-z0-9]+)-(\d{4})-(\d{2})-(\d{2})")


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


def kalshi_doc(m: KMarket) -> str:
    toks = _words(f"{m.event_title} {m.title} {m.yes_sub} {m.rules[:300]}")
    series = m.series.lower().removeprefix("kx")
    toks.append(f"lg{series}")
    for suffix in ("game", "match", "series", "total", "spread"):
        if series.endswith(suffix) and len(series) > len(suffix):
            toks.append(f"lg{series[: -len(suffix)]}")
    parts = m.event_ticker.split("-", 1)
    if len(parts) == 2:
        mm = _KX_EVENT.match(parts[1])
        if mm:
            toks.append(f"d{mm.group(1).lower()}")
            toks.append(f"t{mm.group(3).lower()}")
    return " ".join(toks)


def poly_doc(title: str, outcome0: str, outcome1: str, slug: str, end_date: str) -> str:
    toks = _words(title)
    for o in (outcome0, outcome1):
        if o.lower() not in ("yes", "no", "over", "under"):
            toks += _words(o)
    mm = _POLY_GAME.match(slug or "")
    if mm:
        lg, a, b, y, mo, d = mm.groups()
        toks += [f"lg{lg}", f"t{a}{b}", f"t{b}{a}"]
        try:
            toks.append(f"d{y[2:]}{_MON[int(mo) - 1]}{d}")
        except (ValueError, IndexError):
            pass
    return " ".join(toks)


class KalshiIndex:
    def __init__(self, markets: list[KMarket]) -> None:
        self.markets = markets
        self.vec = TfidfVectorizer(
            token_pattern=r"[^ ]+", sublinear_tf=True, min_df=1, max_df=0.2, dtype=np.float32
        )
        self.matrix = self.vec.fit_transform([kalshi_doc(m) for m in markets]).T.tocsr()
        now = datetime.now(UTC).timestamp()
        self.close = np.array(
            [(parse_ts(m.close_time).timestamp() if parse_ts(m.close_time) else now + 3e7) for m in markets],
            dtype=np.float64,
        )
        self.by_ticker = {m.ticker: m for m in markets}
        # Game listings by (date, teams): KXNBAGAME-26NOV07NYKCLE -> ("26nov07", "nykcle").
        self.games: dict[tuple[str, str], list[int]] = {}
        for i, m in enumerate(markets):
            parts = m.event_ticker.split("-", 1)
            mm = _KX_EVENT.match(parts[1]) if len(parts) == 2 else None
            if mm:
                self.games.setdefault((mm.group(1).lower(), mm.group(3).lower()), []).append(i)

    def _game_hits(self, slug: str, sim=None) -> list[int]:
        """Kalshi markets of the same game, best-typed first, for a Polymarket game slug."""
        mm = _POLY_GAME.match(slug or "")
        if not mm:
            return []
        _lg, a, b, y, mo, d = mm.groups()
        rest = slug[mm.end() :]
        try:
            base = datetime(int(y), int(mo), int(d), tzinfo=UTC)
        except ValueError:
            return []
        hits: list[int] = []
        for shift in (0, -1, 1):
            t = datetime.fromtimestamp(base.timestamp() + shift * 86400, UTC)
            date = f"{t:%y}{_MON[t.month - 1]}{t:%d}"
            for teams in (a + b, b + a):
                hits += self.games.get((date, teams), [])
            if hits:
                break
        if "spread" in rest or "handicap" in rest:
            want = ("SPREAD",)
        elif "total" in rest:
            want = ("TOTAL",)
        elif rest:
            want = ()
        else:
            want = ("GAME", "MATCH")

        partial = ("1H", "2H", "1Q", "2Q", "3Q", "4Q", "TEAM", "1P", "2P", "3P", "F5", "1ST", "MAP", "SET")

        def rank(i: int) -> tuple[int, int, float]:
            s = self.markets[i].series.upper()
            typed = 0 if want and any(s.endswith(w) for w in want) else 1
            part = 1 if any(p in s.removeprefix("KX") for p in partial) else 0
            return (typed, part, -(float(sim[i]) if sim is not None else 0.0))

        return sorted(set(hits), key=rank)

    def candidates(
        self, docs: list[str], end_dates: list[str], k: int, slugs: list[str] | None = None
    ) -> list[list[tuple[KMarket, float]]]:
        out: list[list[tuple[KMarket, float]]] = []
        q = self.vec.transform(docs)
        now = datetime.now(UTC).timestamp()
        for start in range(0, q.shape[0], 64):
            sims = (q[start : start + 64] @ self.matrix).toarray()
            for row, sim in enumerate(sims):
                end = _end_ts(end_dates[start + row])
                score = sim.copy()
                if end is not None:
                    days = np.abs(self.close - end) / 86400
                    score = score / (1 + days / 14)
                    if (end - now) / 86400 < 30:
                        score[days > 45] = 0
                game = self._game_hits(slugs[start + row], sim) if slugs else []
                # Same-game listings first (best-typed), then lexical candidates.
                picked: list[int] = list(game[: max(2, k // 2 + 1)])
                top = np.argpartition(-score, k * 2)[: k * 2] if len(score) > k * 2 else np.arange(len(score))
                for i in sorted(top, key=lambda i: -score[i]):
                    if len(picked) >= k:
                        break
                    if i not in picked and sim[i] >= SETTINGS.retrieval_min_cosine:
                        picked.append(int(i))
                out.append([(self.markets[i], float(sim[i])) for i in picked])
        return out


def _end_ts(end_date: str) -> float | None:
    if not end_date or end_date.startswith("1970"):
        return None
    try:
        return datetime.fromisoformat(end_date[:10]).replace(tzinfo=UTC).timestamp() + 86400
    except ValueError:
        return None


# ----------------------------------------------------------------------------- judges

GRADES = ("exact", "close", "related")
WEIGHT = {"exact": 100.0, "close": 85.0, "related": 65.0}


@dataclass
class Verdict:
    ticker: str
    orient: int
    score: float
    exact: bool
    probs: dict[str, float]
    cosine: float


def score_probs(probs: dict[str, float]) -> tuple[int, float, bool]:
    best = (0, -1.0, False)
    for o in (0, 1):
        s = sum(WEIGHT[g] * float(probs.get(f"{g}_{o}", 0.0)) for g in GRADES)
        if s > best[1]:
            top = max(probs, key=lambda key: probs[key]) if probs else ""
            best = (o, s, top == f"exact_{o}" and probs.get(top, 0) >= 0.5)
    return best


@dataclass
class PolyCondition:
    condition_id: str
    title: str
    outcome0: str
    outcome1: str
    end_date: str
    slug: str
    event_slug: str


def _kalshi_view(m: KMarket) -> dict:
    return {
        "event": m.event_title,
        "contract": m.title,
        "yes_means": m.yes_sub,
        "rules": m.rules[:600],
        "closes": m.close_time,
    }


class SystemOneJudge:
    """Any server speaking TypeSafe's ``/v1/systemone`` protocol: Laya (local, default) or Jev."""

    def __init__(self, net: Net, name: str, url: str, key: str = "", model: str = "") -> None:
        self.net = net
        self.name = name
        self.url = url
        self.key = key
        self.model = model
        self.calls = 0
        self.failures = 0

    async def ask(self, state: dict, questions: dict) -> dict | None:
        body: dict = {"state": state, "questions": questions}
        if self.model:
            body["model"] = self.model
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        self.calls += 1
        status, data = await self.net.post_json(self.url, body, headers, timeout=60)
        answers = (data or {}).get("answers") if status == 200 else None
        if not isinstance(answers, dict):
            self.failures += 1
            if self.failures <= 5 or self.failures % 100 == 0:
                log.warning("%s failed status=%s body=%s", self.name, status, str(data)[:300])
            return None
        return answers

    async def judge(self, c: PolyCondition, cands: list[tuple[KMarket, float]]) -> list[Verdict]:
        if not cands:
            return []
        o0, o1 = c.outcome0 or "Yes", c.outcome1 or "No"
        state = {
            "polymarket": {
                "question": c.title,
                "outcome_0": o0,
                "outcome_1": o1,
                "ends": c.end_date,
                "slug": c.slug,
            },
            "kalshi_candidates": {f"k{i}": _kalshi_view(m) for i, (m, _) in enumerate(cands)},
        }
        questions = {}
        for i, (_m, _s) in enumerate(cands):
            questions[f"k{i}"] = {
                "type": "choice",
                "instructions": (
                    f"Compare Kalshi candidate k{i} with the Polymarket market. Which Polymarket "
                    "outcome does buying Kalshi YES on k{i} replicate, and how closely?"
                ).replace("{i}", str(i)),
                "criteria": {
                    "exact_0": f"Kalshi YES on k{i} pays exactly when Polymarket resolves '{o0}': the same bet",
                    "close_0": f"Kalshi YES on k{i} resolves like Polymarket '{o0}' in every realistic scenario; only a technicality differs (source, cut-off time, rounding, overtime rule)",
                    "related_0": f"Kalshi YES on k{i} is strongly related to and moves with Polymarket '{o0}' but can resolve differently (another stage, threshold, margin, date range)",
                    "exact_1": f"Kalshi YES on k{i} pays exactly when Polymarket resolves '{o1}': the same bet",
                    "close_1": f"Kalshi YES on k{i} resolves like Polymarket '{o1}' in every realistic scenario; only a technicality differs",
                    "related_1": f"Kalshi YES on k{i} is strongly related to and moves with Polymarket '{o1}' but can resolve differently",
                    "none": f"k{i} is a different event or question",
                },
            }
        answers = await self.ask(state, questions)
        if answers is None:
            return []
        out = []
        for i, (m, cos) in enumerate(cands):
            probs = ((answers.get(f"k{i}") or {}).get("probabilities")) or {}
            probs = {k: float(v) for k, v in probs.items() if isinstance(v, int | float)}
            if not probs:
                continue
            orient, score, exact = score_probs(probs)
            out.append(Verdict(m.ticker, orient, score, exact, probs, cos))
        return out


class OpenAIJudge:
    name = "openai"
    # USD per 1M tokens (input, output); unknown models are charged as gpt-4.1.
    PRICES = {
        "gpt-6-luna": (0.1, 0.5), "gpt-5.4-nano": (0.2, 1.25), "gpt-4o-mini": (0.15, 0.6),
        "gpt-4.1-mini": (0.4, 1.6), "gpt-4.1-nano": (0.1, 0.4), "gpt-4.1": (2.0, 8.0),
    }

    def __init__(self, net: Net, key: str, model: str, spend) -> None:
        self.net = net
        self.key = key
        self.model = model
        self.spend = spend  # callable(usd) -> bool (False = over budget)
        self.calls = 0
        self.failures = 0

    async def chat_json(self, system: str, user: str, max_tokens: int = 800) -> dict | None:
        if not self.spend(0.0):
            return None
        status, data = await self.net.post_json(
            f"{OPENAI_URL}/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                # Accepted by every chat model; reasoning models bill reasoning as output.
                "max_completion_tokens": max(max_tokens, 1200),
            },
            {"Authorization": f"Bearer {self.key}"},
        )
        self.calls += 1
        if status != 200 or not data:
            self.failures += 1
            if self.failures <= 5:
                log.warning("openai failed status=%s body=%s", status, str(data)[:300])
            return None
        usage = data.get("usage") or {}
        pin, pout = next((v for k, v in self.PRICES.items() if self.model.startswith(k)), self.PRICES["gpt-4.1"])
        self.spend((usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout) / 1e6)
        try:
            return json.loads(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, ValueError):
            return None

    async def judge(self, c: PolyCondition, cands: list[tuple[KMarket, float]]) -> list[Verdict]:
        if not cands:
            return []
        system = (
            "You map Polymarket markets to Kalshi contracts for a copy-trading system. For each "
            "Kalshi candidate decide which Polymarket outcome buying Kalshi YES replicates "
            "(orientation 0 or 1) and grade it: exact (same bet), close (same in every realistic "
            "scenario, technicality differs), related (correlated but can resolve differently), "
            "none. Give similarity 0-100 (100 = identical payout). Reply JSON: "
            '{"candidates": [{"key": "k0", "orientation": 0, "grade": "exact", "similarity": 97}, ...]}'
        )
        user = json.dumps(
            {
                "polymarket": {"question": c.title, "outcome_0": c.outcome0, "outcome_1": c.outcome1, "ends": c.end_date},
                "kalshi_candidates": {f"k{i}": _kalshi_view(m) for i, (m, _) in enumerate(cands)},
            }
        )
        j = await self.chat_json(system, user)
        if j is None:
            return None  # type: ignore[return-value]  # call failed or over budget: retry later, don't cache "no match"
        out = []
        for row in (j or {}).get("candidates") or []:
            try:
                i = int(str(row["key"]).lstrip("k"))
                m, cos = cands[i]
                grade = str(row.get("grade", "none"))
                orient = int(row.get("orientation", 0))
                sim = float(row.get("similarity", 0))
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if grade == "none":
                sim = min(sim, 40.0)
            out.append(Verdict(m.ticker, orient, sim, grade == "exact" and sim >= 95, {"grade": grade}, cos))
        return out


class TfidfJudge:
    """Keyless fallback: grades by lexical overlap only, never above 'close'.

    Only trusts a candidate when it is a same-game listing or has strong cosine, and picks
    the orientation by which Polymarket outcome name the Kalshi YES label mentions. Scores
    are capped at 85, so ``exact`` sleeves never trade on it. Coarser than an LLM judge.
    """

    name = "tfidf"
    calls = 0
    failures = 0

    async def judge(self, c: PolyCondition, cands: list[tuple[KMarket, float]]) -> list[Verdict]:
        self.calls += 1
        w0, w1 = set(_words(c.outcome0)), set(_words(c.outcome1))
        out: list[Verdict] = []
        for m, cos in cands:
            yes = set(_words(m.yes_sub))
            h0, h1 = len(yes & w0), len(yes & w1)
            if h0 == h1:
                if c.outcome0.lower() == "yes" and c.outcome1.lower() == "no" and cos >= 0.45:
                    orient = 0  # a plain yes/no market: Kalshi YES lines up with Yes
                else:
                    continue  # cannot tell which side the contract replicates: skip, don't guess
            else:
                orient = 0 if h0 > h1 else 1
            if cos < 0.30:
                continue
            out.append(Verdict(m.ticker, orient, min(85.0, 40.0 + 100.0 * cos), False, {"tfidf": cos}, cos))
        return out


async def judge_many(judge, items: list[tuple[PolyCondition, list[tuple[KMarket, float]]]]) -> dict[str, list[Verdict]]:
    sem = asyncio.Semaphore(SETTINGS.judge_concurrency)
    out: dict[str, list[Verdict]] = {}

    async def one(c: PolyCondition, cands: list[tuple[KMarket, float]]) -> None:
        async with sem:
            try:
                out[c.condition_id] = await judge.judge(c, cands)
            except Exception as exc:  # noqa: BLE001 - one bad pair must not stop a pass
                log.warning("judge error %s %s", c.condition_id, exc)

    await asyncio.gather(*(one(c, cands) for c, cands in items))
    return out
