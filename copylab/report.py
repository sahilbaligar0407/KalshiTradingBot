"""Read-only reporting: python -m copylab status | report [--top N]

With ~1,700 sleeves the single best one is mostly luck, so the report leads with each
grid dimension's *average* effect (e.g. every min_holders=5 sleeve vs every =1 sleeve),
then the top sleeves, then the controls they must beat.
"""

from __future__ import annotations

import csv
import html
import json
import sqlite3
import statistics
from collections import defaultdict
from datetime import UTC, datetime

from copylab.config import DATA, DB_PATH


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def status() -> None:
    c = _conn()
    snap = c.execute("SELECT * FROM snapshots ORDER BY snap_id DESC LIMIT 1").fetchone()
    print("last cycle:", dict(snap) if snap else None)
    print("sleeves:", dict(c.execute("SELECT family, count(*) FROM sleeves GROUP BY family").fetchall()))
    j = c.execute(
        "SELECT count(*), sum(judged_at IS NOT NULL), sum(best_score>=90), sum(best_score>=60), sum(best_exact) FROM poly_markets"
    ).fetchone()
    print(f"polymarket conditions seen={j[0]} judged={j[1]} match>=90={j[2]} match>=60={j[3]} exact={j[4]}")
    p = c.execute(
        "SELECT count(*), sum(status='open'), sum(status='settled'), sum(status='sold'), round(sum(cost+fee),2), round(sum(coalesce(pnl,0)),2) FROM positions"
    ).fetchone()
    print(f"positions total={p[0]} open={p[1]} settled={p[2]} sold={p[3]} deployed=${p[4]} realized_pnl=${p[5]}")


def rows() -> list[dict]:
    c = _conn()
    ts = c.execute("SELECT max(ts) FROM equity").fetchone()[0]
    eq = {r["sleeve_id"]: dict(r) for r in c.execute("SELECT * FROM equity WHERE ts=?", (ts,))}
    trades = defaultdict(list)
    for r in c.execute("SELECT sleeve_id, status, cost, fee, pnl FROM positions"):
        trades[r[0]].append(r)
    out = []
    for s in c.execute("SELECT * FROM sleeves"):
        e = eq.get(s["sleeve_id"], {})
        ts_ = trades.get(s["sleeve_id"], [])
        closed = [t for t in ts_ if t["status"] != "open"]
        rois = [t["pnl"] / (t["cost"] + t["fee"]) for t in closed if (t["cost"] + t["fee"]) > 0]
        equity = e.get("equity", s["cash"])
        out.append(
            {
                "sleeve_id": s["sleeve_id"],
                "family": s["family"],
                "params": json.loads(s["params"]),
                "equity": equity,
                "ret_pct": (equity / s["bankroll"] - 1) * 100,
                "cash": s["cash"],
                "n_trades": len(ts_),
                "n_closed": len(closed),
                "realized": sum(t["pnl"] for t in closed),
                "win_rate": (sum(1 for t in closed if t["pnl"] > 0) / len(closed)) if closed else None,
                "trade_roi": statistics.mean(rois) if rois else None,
                "deployed": sum(t["cost"] + t["fee"] for t in ts_),
            }
        )
    return out


def _label(r: dict) -> str:
    p = dict(r["params"])
    if "wallet" in p:
        p["wallet"] = p["wallet"][:8]
    if isinstance(p.get("wallets"), list):
        p["wallets"] = [w[:6] for w in p["wallets"]]
    return f"{r['family']} " + " ".join(f"{k}={v}" for k, v in sorted(p.items()) if k not in ("ranks",))


def marginals(rs: list[dict]) -> list[tuple]:
    out = []
    fams = defaultdict(list)
    for r in rs:
        fams[r["family"]].append(r)
    for fam, group in sorted(fams.items()):
        keys = sorted({k for r in group for k in r["params"] if k not in ("wallet", "wallets", "ranks")})
        for k in keys:
            by = defaultdict(list)
            for r in group:
                by[json.dumps(r["params"].get(k))].append(r)
            if len(by) < 2:
                continue
            for v, g in sorted(by.items()):
                traded = [x for x in g if x["n_trades"]]
                rois = [x["trade_roi"] for x in g if x["trade_roi"] is not None]
                out.append(
                    (
                        fam, k, v, len(g), len(traded),
                        statistics.mean(x["ret_pct"] for x in g),
                        statistics.median(x["ret_pct"] for x in g),
                        statistics.mean(rois) * 100 if rois else None,
                        sum(x["n_trades"] for x in g) / len(g),
                    )
                )
    return out


def main(argv: list[str]) -> None:
    top = int(argv[argv.index("--top") + 1]) if "--top" in argv else 30
    rs = rows()
    rs.sort(key=lambda r: -r["ret_pct"])
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    with open(DATA / "report_sleeves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sleeve", "family", "params", "equity", "ret_pct", "trades", "closed", "realized", "win_rate", "trade_roi", "deployed"])
        for r in rs:
            w.writerow([r["sleeve_id"], r["family"], json.dumps(r["params"]), round(r["equity"], 2), round(r["ret_pct"], 2), r["n_trades"], r["n_closed"], round(r["realized"], 2), r["win_rate"], r["trade_roi"], round(r["deployed"], 2)])

    ms = marginals(rs)
    print(f"CopyLab report {stamp}: {len(rs)} sleeves, {sum(1 for r in rs if r['n_trades'])} have traded\n")
    print("Dimension effects (mean / median return %, mean ROI per closed trade %, trades per sleeve):")
    last = None
    for fam, k, v, n, nt, mean, med, roi, tps in ms:
        if (fam, k) != last:
            print(f"  {fam}.{k}")
            last = (fam, k)
        roi_s = f"{roi:+6.1f}%" if roi is not None else "     -"
        print(f"     {v:>12}  n={n:4d} traded={nt:4d}  mean {mean:+6.2f}%  median {med:+6.2f}%  tradeROI {roi_s}  trades/sleeve {tps:5.1f}")
    print(f"\nTop {top} sleeves by equity:")
    for r in rs[:top]:
        print(f"  {r['ret_pct']:+7.2f}%  ${r['equity']:7.2f}  trades={r['n_trades']:3d} closed={r['n_closed']:3d}  {_label(r)}")
    print("\nControls:")
    for r in rs:
        if r["family"] in ("random", "fade"):
            print(f"  {r['ret_pct']:+7.2f}%  trades={r['n_trades']:3d}  {_label(r)}")

    # HTML copy for the browser.
    def tr(cells):
        return "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in cells) + "</tr>"

    body = [f"<h1>CopyLab</h1><p>{stamp} &middot; {len(rs)} sleeves</p><h2>Dimension effects</h2><table>"]
    body.append(tr(["family", "dimension", "value", "sleeves", "traded", "mean ret %", "median ret %", "ROI/closed trade %", "trades/sleeve"]))
    for fam, k, v, n, nt, mean, med, roi, tps in ms:
        body.append(tr([fam, k, v, n, nt, f"{mean:+.2f}", f"{med:+.2f}", f"{roi:+.1f}" if roi is not None else "-", f"{tps:.1f}"]))
    body.append("</table><h2>All sleeves</h2><table>")
    body.append(tr(["return %", "equity", "trades", "closed", "realized", "win rate", "sleeve"]))
    for r in rs:
        wr = f"{r['win_rate']:.0%}" if r["win_rate"] is not None else "-"
        body.append(tr([f"{r['ret_pct']:+.2f}", f"{r['equity']:.2f}", r["n_trades"], r["n_closed"], f"{r['realized']:+.2f}", wr, _label(r)]))
    body.append("</table>")
    page = (
        "<!doctype html><meta charset=utf-8><title>CopyLab report</title><style>body{font:13px system-ui;margin:16px}"
        "table{border-collapse:collapse}td{border-bottom:1px solid #ddd;padding:2px 8px;white-space:nowrap}</style>" + "".join(body)
    )
    (DATA / "report.html").write_text(page, encoding="utf-8")
    print(f"\nwrote {DATA / 'report.html'} and report_sleeves.csv")
