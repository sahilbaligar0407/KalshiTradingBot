# CopyLab: which Polymarket-copy algo is best?

A paper tournament of ~1,750 "copy the Polymarket leaderboard, trade it on Kalshi" algos,
started 2026-11-08 on the desktop (`Sahil-PRISM`). Code: `copylab/`. Paper only; nothing
in it can place an order.

## How it works (every hour, at :02)

1. **Leaderboards.** Top 100 of Polymarket's day / week / month / all-time PnL boards
   (Data API **v2**; v1 was retired, so MarketLab's old Polymarket adapters now get HTTP 410).
2. **Open books.** Every open position of those ~300 wallets, plus the frozen copy roster.
   Dust (< $5) is ignored, and a wallet holding both sides of a market counts on neither.
3. **Matching.** Each held Polymarket market is matched to Kalshi's full catalogue
   (~199k contracts). Retrieval is TF-IDF plus a same-game lookup
   (`nba-nyk-cle-2026-11-07` -> `KXNBAGAME-26NOV07NYKCLE`), then Jev grades the top 5
   candidates in both orientations: exact / close / related / none.
   Score = 100·P(exact) + 85·P(close) + 65·P(related). The judgments are cached, and an
   unmatched market is re-asked daily.
4. **Candidates.** Each Kalshi contract and side gets a holder count per board and wallet
   filter at each match level, plus the live Kalshi quote.
5. **Sleeves decide.** Each sleeve buys its picks at the real Kalshi ask, walking the
   book, with Kalshi's taker fee (7% × C × P × (1−P), rounded up). Then it **holds to
   settlement**. $100 bankroll, $2 per pick, at most $20 of new money per day, and each
   contract at most once per sleeve.
6. **Settlement and marks** come from Kalshi (`result`). Open positions are marked at the
   best bid, i.e. what they would sell for now.

"Morning" sleeves act once a day on the first cycle at or after 13:00 UTC (8 am EST).
"Hourly" sleeves act every cycle.

## The grid (python -m copylab status)

| family | sleeves | dimensions |
|---|---|---|
| consensus | 1200 | board (day, week, month, all, union) × min holders (1, 2, 3, 5, 7, 10) × min match (exact, 90, 80, 70, 60) × price (blind, edge: 5-90¢ and not >10¢ above the holders' entry) × cadence (morning, hourly) × wallets (all, focused: ≤300 open positions, which drops market makers) |
| copy_single | 160 | each of the 20 best realized track records (frozen 2026-11-08) × match (90, 70) × seed (copy whole book, new positions only) × exit (hold, mirror their sells) |
| copy_group | 336 | every pair and triple of the top 8 × union / quorum2 (≥2 hold it) × match (90, 70) |
| copy_topk | 20 | today's top-k scored wallets, k = 2, 3, 5, 10, 20 × union / majority × match |
| llm_pick | 18 | Laya, Jev or OpenAI picks the best k (3, 5, 10) from the consensus pool (≥2 holders) × pool match (90, 70) |
| fade, random | 9 | controls: the opposite side of consensus, and random picks from the pool |

Track record (`poly.score_record`): the last 90 days of closed **and** settled-unredeemed
positions (losers held to zero never show up as CLOSED). To be eligible: ≥20 positions,
positive PnL, both halves of the period profitable, and 1-300 open positions. Ranked by
the t-stat of per-position ROI.

## Reading the results

`python -m copylab report` prints each dimension's average effect first. Example: every
min_holders=5 sleeve against every min_holders=1 sleeve, by mean and median return and by
ROI per closed trade. Then the top sleeves and the controls. It also writes
`data/copylab/report.html` and `report_sleeves.csv`.

With ~1,750 sleeves the single best one is mostly luck. Trust a dimension that wins
across hundreds of sleeves, and anything that beats `random` and `fade`. After one week,
many positions (futures, elections) are still open, so equity is part realized and part
marked to the bid.

## Judges

- **Matching: Jev.** In the 2026-11-08 test on 12 labelled pairs, Jev put true pairs at
  0.43-0.79 and wrong ones at 0.02-0.09. Laya (`english` and `multilingual` checkpoints)
  said 0.81-0.99 "same bet" on wrong pairs, including Miami vs Notre Dame, i.e. the
  opposite team, so it would trade the wrong side. Switch with `COPYLAB_JUDGE=laya` in `.env`.
- **Laya** runs locally on the RTX 3060 (`laya-serve`, Jev-compatible `/v1/systemone` on
  127.0.0.1:8077, from `D:\Sahil\Personal\Code\PredictionMarketTrading\laya`). It scores
  pick probabilities for the `llm_pick provider=laya` sleeves, next to Jev's. A fine-tune
  on this run's settled matches is the way to make it a matcher.
- **OpenAI:** the key in `.env` returns 401, so the 6 `provider=openai` sleeves stay idle
  until a valid `OPENAI_API_KEY` is added. Model `COPYLAB_OPENAI_MODEL` (default
  gpt-4.1-mini), cap `COPYLAB_OPENAI_DAILY_BUDGET_USD` (default $3/day).

## Operating it (on the desktop, in the MarketLab folder)

- Status: `.venv\Scripts\python.exe -m copylab status`
- Report: `.venv\Scripts\python.exe -m copylab report`
- Stop: `.venv\Scripts\python.exe -m copylab stop`. The watchdog will not restart it.
- Start: run `copylab\run_forever.bat`, and Laya with `..\laya\serve_laya.bat`.
- Logs: `data\copylab\logs\copylab.log`. Data: `data\copylab\copylab.db`.

Neither process starts again by itself after a reboot until logon tasks are created
(see the setup note in the conversation from 2026-11-08).

## Laptop mode (2026-12-12)

CopyLab also runs small on the laptop, paper only, one cycle an hour. Set in `.env`
(gitignored): `COPYLAB_TOP_N=40`, `COPYLAB_JUDGE_CONCURRENCY=3`, `COPYLAB_JUDGE=auto`.

`COPYLAB_JUDGE=auto` picks the matching judge at start-up: OpenAI if the key works, else
Jev if it has credits, else the keyless TF-IDF judge (`copylab.matcher.TfidfJudge`: same-game
and lexical matches only, scores capped at 85, so `exact` sleeves never trade on it).
OpenAI matching uses the same daily ledger file as the MarketLab AI sleeves
(`data/openai_spend.json`, cap `OPENAI_DAILY_BUDGET_USD`); CopyLab stops at
`COPYLAB_OPENAI_SHARE` (default 0.5) of that cap and leaves the rest to the sleeves.

## MarketLab AI on OpenAI only (2026-12-12)

`ai.provider: openai` (in a gitignored `configs/local.yaml`, merged over `default.yaml`)
builds no local Ollama tier; the only AI arm is `openai`. Model `OPENAI_MODEL`
(default `gpt-6-luna`, $0.10 in / $0.50 out per 1M tokens), cap
`OPENAI_DAILY_BUDGET_USD` per UTC day, enforced by `SpendLedger` and persisted across
restarts. Laptop-light example `configs/local.yaml`:

    ingest:
      max_tracked_markets: 120
    ai:
      enabled: true
      provider: openai
