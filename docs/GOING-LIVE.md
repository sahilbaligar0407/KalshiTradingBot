# Going live with $25

This is for you to do yourself. Nothing here turns on by itself. Read all of it first.

## What is already locked in

Only one strategy can trade real money. It is momentum on btc_1h, id momentum__btc_1h__795794468aa4. It is set in configs/live.yaml under live.strategy_allowlist. Every other strategy is refused before it reaches Kalshi.

These caps are checked against your real Kalshi account on every order and they include fees.

- Total exposure never goes above $25
- One order never goes above $5
- Losing $10 in a day trips the kill switch, cancels pending orders and stops live trading until tomorrow
- No more than 20 orders a day

A second watchdog runs every 5 minutes. If your live equity falls to 50 percent of where it started, it runs the kill command and writes an alert to the TODO board. It only reads your account and never places orders.

## Step 1 Check your Kalshi key yourself

Open the .env file in the Kalshi folder in a text editor. Do not paste it anywhere. Check these two lines are filled in.

- KALSHI_API_KEY_ID should be your new key ID
- KALSHI_PRIVATE_KEY_PATH should be C:\Users\sahil\.rrender\kalshi\kalshi-rsa.key

Check the key file really exists at that path. The key must be the RSA one. The old Ed25519 key does not work here.

## Step 2 Run the doctor

```
cd C:\Users\sahil\Documents\Code\Kalshi
uv run marketlab live doctor
```

It reads your real balance and shows the allowlist and every cap. Before step 3 you should see FAIL on MARKETLAB_MODE and LIVE_TRADING_ENABLED, and that is normal. Everything else should say PASS. If any cap is larger than your balance, or the allowlist is empty, it says FAIL and live will refuse to start. Fix configs/live.yaml first.

## Step 3 Set the two .env values yourself

In .env change these two lines.

```
MARKETLAB_MODE=LIVE
LIVE_TRADING_ENABLED=YES_I_ACCEPT_REAL_LOSS
```

Run the doctor again. Now every row should say PASS.

Stop the paper daemon first with STOP_TRADING.bat, then run uv run marketlab unkill. The live run and the paper daemon cannot share the same data folder.

## Step 4 Start

```
uv run marketlab live start --acknowledge-real-money-risk
```

That flag is the last gate. Without it nothing starts.

## Step 5 Watch the LIVE panel

Open the dashboard. The red LIVE panel at the top is real money and is kept apart from the paper numbers. It shows your balance, exposure, today's profit or loss, orders today and a bar for how close you are to each cap. The bar turns orange and then red as you get close. Live orders and fills are saved in data/live_ledger.db and never mix with paper results.

## Step 6 Stop

Double click STOP_TRADING.bat, or run

```
uv run marketlab kill
```

That refuses all new orders and stops the daemon. To go back to paper, set MARKETLAB_MODE=PAPER and LIVE_TRADING_ENABLED=NO in .env. To clear the kill switch later run uv run marketlab unkill. If the 50 percent watchdog tripped, delete live_watchdog_state.json in agent-bus\tools\marketlab to set a new starting balance.

Positions you already hold are not sold when it stops. Close them yourself on Kalshi if you want out.

## Honest risk note

Momentum on btc_1h is up 42 percent on paper, but that is only 35 resolved trades. It was the best of 659 strategies tested, and when you pick the best of that many, luck is a big part of the result. Paper fills are also kinder than real ones because real orders have slippage, queue position and fees. You can lose the whole $25. The caps limit how fast it can happen but they cannot make it safe. Only put in money you are fine losing.

## Update 12/13 Kalshi order fix (do this once)

What went wrong. Kalshi turned off the old order endpoint. Every live order got HTTP 410 Gone, so nothing was placed and no money moved. The bot now uses Kalshi's new order endpoints (/portfolio/events/orders). The bot also now keeps every other strategy on paper while only the allowlisted one trades live, and each refusal is logged at most once an hour.

Run these in order.

1. Stop the running live bot. Press Ctrl+C in its PowerShell window, or double click STOP_TRADING.bat.
2. If the kill switch is on, run

```
uv run marketlab unkill
```

3. Check everything.

```
uv run marketlab live doctor
```

4. Start live again.

```
uv run marketlab live start --acknowledge-real-money-risk
```

The first real order is the proof. If the LIVE panel shows an order with a venue order id and no 410 in the alerts, the fix worked. The caps are unchanged ($25 total, $5 per order, $10 daily loss, 20 orders a day). To get the old behaviour back where non allowlisted strategies are refused at the broker, set route_non_allowlisted_to_paper to false under live in configs/live.yaml.
