# Feed repair, 2026-11-15/16

PAPER mode only. Live trading was not touched: no LIVE_TRADING_ENABLED change, no order
code changed, no real order placed. Nothing was committed.

## What was broken

| Feed | Symptom | Root cause |
|---|---|---|
| Polymarket Data API (`poly_data`) | degraded, no messages | **Data API v1 retired.** Every unversioned route (`/positions`, `/closed-positions`, `/activity`, `/trades`, `/value`, `/v1/leaderboard`) returns 410 `{"error":"Data API v1 has been retired","migration":".../v2/"}`. |
| Polymarket leaderboard | 0 rows, but showed "healthy" | `data-api/v1/leaderboard` and `lb-api.polymarket.com/{profit,volume}` both 410. `snapshot_all` swallowed every board failure and the ingest loop still recorded a success. |
| Holdings snapshot | `ingest_poly_holdings_failed` every 15 min | Same v1 leaderboard 410, so no wallets and no positions. holdings_blind/edge/confirm had nothing to act on. |
| Trader scoring | `trader_scoring_failed` | `/closed-positions` 410. One failure also aborted the whole batch. |
| Kalshi REST | many 429s on `GET /markets` | Public GETs were sent unsigned. Kalshi charges public endpoints to the caller's IP budget first, and only a signed request falls through to the account Read bucket (200 tokens/s on Basic, 10 per call). Retries also skipped the token bucket, so a 429 burst was retried at full speed. |
| `markets_tracked` = 100 | | This was not a separate bug. The status file had been read during boot, before the first Kalshi sweep finished (about 4 min). After that it was 800 again. |
| `kalshi_ws` degraded | | Also a boot-time reading. For the first ~4 min the registry is empty, so there is nothing to subscribe to. Auth, the endpoint and the subscription format all work: after the sweep it reports healthy, with messages arriving every few seconds. No change was needed. |
| Polymarket market mirror | only 100 markets; 2 upcoming sports pairs | Gamma caps a page at 100 rows. `limit=500` silently returned 100, which held about 4 of Sunday's NFL moneylines. |
| Polymarket books | dozens of 404s per pass | "Approved twins" restored from the DB included October markets that had long closed. They took the whole book sample. The store never marks a Polymarket market closed. |
| Wallet activity | 903,817 `trader_actions` rows for 49,669 distinct trades | Each re-poll re-emitted and re-stored the newest 10 trades. After a restart, trades that were days old were emitted as freshly seen. |

## What changed (files)

- `marketlab/adapters/polymarket_global/data_api.py` now uses Data API v2 (`/v2/...`, as specified in `data-api.polymarket.com/v2/openapi.json`):
  - It unwraps the `{data, pagination}` envelope and pages by `cursor` (v2 has no `offset`).
  - It adds v1 camelCase aliases to the v2 snake_case rows, so every existing parser works unchanged.
  - Closed positions come from `/v2/positions?status=CLOSED&sort_by=TIMESTAMP`.
  - `sizeThreshold` becomes `filter_type=TOKENS&filter_amount`.
  - The activity iterator asks for `type=TRADE` and follows the cursor.
  - `/v2/value` is unwrapped, and the probe uses `/v2/status`.
- `marketlab/adapters/polymarket_global/leaderboard.py` now uses `/v2/leaderboard`, with `time_period`, `category`, `sort_by` (PNL/VOLUME), `limit` up to 1000 and `cursor`. v2 honours the time window, so the old lb-api "windows" (1d/7d/30d/all, pnl and vol) are served by v2 boards under the same labels. An old v1 URL in config is upgraded automatically.
- `marketlab/settings.py`: the default leaderboard URL is now v2. lb-api is marked retired.
- `marketlab/adapters/base.py`: every attempt, retries included, now waits on the rate limiter. `headers` may be a callable, so signed requests are re-signed on each retry.
- `marketlab/adapters/kalshi/rest.py`: public GETs are signed when Kalshi credentials exist. This is read-only and does not touch the order path. If signing fails, requests fall back to unsigned with a single warning.
- `marketlab/daemon/ingest.py`:
  - Trader scoring fetches the newest 200 closed positions in one call. A single failing wallet is skipped instead of aborting the batch.
  - An empty leaderboard sweep is now recorded as an error, not as healthy.
  - Wallet activity is de-duplicated. Activity older than `poly_activity_max_age_seconds` (default 3600) is not emitted as a new signal.
  - Gamma is paged by offset. A moneyline pass (`sports_market_types=moneyline`, 4 pages) feeds the structural sports matcher. Every fetched market goes into the store, which the matchers read, but only the top `poly_registry_markets` (100) go into the shared live registry, so Kalshi markets are not evicted.
  - Closed markets are skipped when choosing Polymarket books and when restoring discovered twins.
- `configs/copy_traders.yaml`: a comment notes the retirement.
- `tests/unit/test_poly_data_v2.py`: new tests for v2 field mapping, leaderboard cursor paging and params, closed positions, and value.

## Results after the restart (daemon restarted 08:19 UTC, checked 08:55 UTC)

- Heartbeat 08:55:25Z, PAPER, 800 markets tracked, 367 sleeves alive, trading allowed.
- **All 16 feeds healthy**, including `poly_data`, `poly_leaderboard` and `kalshi_ws`.
- Kalshi REST: **0 × 429** in ~35 min (it was ~8 per minute before).
- Leaderboard: 400 rows per sweep (8 categories, plus 4 windows × PNL/VOLUME).
- Holdings: 247 wallets and 9,847 open positions per snapshot.
- Trader scoring: 149 wallets rescored, 67 QUALIFIED.
- 350 new de-duplicated trader actions.
- Sports pairs with an upcoming game went from **2 to 20**.
- Polymarket books: 673 OK and 74 × 404 (they were mostly 404 before).
- Tests: `uv run pytest -m "not integration"` gave **558 passed**. `tests/integration/test_poly_live.py` gave 4 passed against the live API.

### Per-strategy status (paper activity since the 08:20 restart, to 08:55)

| Strategy | Enabled | Inputs | Orders | Fills | Forecasts | Status |
|---|---|---|---|---|---|---|
| baseline_market | yes | Kalshi books | 0 | 0 | 6,263 | OK (by design it forecasts and never trades) |
| random_control | yes | Kalshi books | 2,099 | 3 | – | OK |
| fade_control | yes | momentum and copy signals | 198 | 0 | – | OK (orders resting) |
| momentum | yes | Kalshi books | 6 | 6 | – | OK (needed its lookback to warm up) |
| mean_reversion | yes | Kalshi books | 16 | 6 | – | OK (needed its lookback to warm up) |
| book_imbalance | yes | Kalshi books | 2,162 | 8 | – | OK |
| market_maker | yes | Kalshi books | 17,697 | 33 | – | OK |
| btc_event | yes | Coinbase spot + Kalshi | 1,643 | 5 | 4,561 | OK |
| weather_forecast | yes | NWS | 12 | 0 | 168 | OK (orders resting) |
| news_probability | yes | Google News/GDELT + Ollama | 32 | 7 | 349 | OK (local and hybrid arms; see below) |
| holdings_blind | yes | **Polymarket holdings (fixed)** | 344 | 68 | – | **Restored** (it had no input) |
| holdings_edge | yes | **Polymarket holdings (fixed)** | 362 | 74 | – | **Restored** |
| holdings_confirm | yes | holdings + news/Jev | 118 | 37 | – | **Restored** |
| copy_trader | yes | **wallet activity (fixed)** + approved pairs | 3 | 0 | – | **Restored**: first copy orders placed and resting |
| copy_basket | yes | QUALIFIED roster (fixed) + activity | 0 | 0 | – | Inputs flowing. Silent until a top-score wallet buys a game that has a matched Kalshi twin. |
| cross_venue | yes | approved pairs (20 upcoming) + both books | 0 | 0 | – | Inputs present. No Polymarket/Kalshi gap at or above its 2c minimum yet (see below). |
| public_statement_event | yes | social/news | 0 | 0 | – | By design: `study_only: true` never trades |
| binary_parity | **no** | – | – | – | – | Disabled in config since 2026-10-04 |
| sports_consensus | **no** | – | – | – | – | Disabled in config since 2026-10-05 |
| ensemble | **no** | – | – | – | – | Disabled until QUALIFIED components exist |

The run started around 03:20 ET on a Sunday, so most game-winner and copy signals will
come once the NFL slate goes live.

## Still not working, or not verified

1. **OpenAI second-opinion tier returns 401 Unauthorized.** The key in `.env` is rejected. The `hybrid` news arm therefore never gets a confirmation and cannot trade. It needs a new `OPENAI_API_KEY` (not changed; keys untouched).
2. **The Jev arms for news_probability are not created**, because `JEV_BASE_URL` is unset in this repo's `.env`. Jev itself works: match discovery made 574 Jev calls and holdings_confirm uses it.
3. **cross_venue and copy_basket are not confirmed to trade yet.** Their inputs are verified, but their refusal counters live only in memory. Re-check `uv run marketlab paper leaderboard` after the Sunday games start.
4. Polymarket `/v2/positions` returns occasional 429s under load (13 of ~350 requests during the holdings burst). Retry with backoff absorbs them. Published limit: 200 requests per 10 s.
5. About 10% of Polymarket book requests still 404, for markets Gamma lists as open but whose CLOB book is gone. This is harmless.
6. The store never marks Polymarket markets closed (3,600 rows say "open"). Code now filters on close time. A proper status refresh is a follow-up.
7. Optional sources stay keyless: X, Bluesky search, Alpaca, The Odds API and the SEC user agent. This was the same in October.
