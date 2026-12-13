"""CopyLab: a wide paper tournament of Polymarket-leaderboard copy algos traded on Kalshi.

Every algo ("sleeve") reads the same hourly snapshot of the top Polymarket wallets'
open positions, the same Polymarket -> Kalshi match book, and the same Kalshi quotes.
A sleeve is just a filter + sizing rule over that shared data, so thousands of them
cost almost nothing. Each sleeve paper-buys the matched Kalshi contract at the real
ask (walking the book, Kalshi taker fee charged) and holds it to settlement.

Paper only. Nothing in this package can place an order.
"""
