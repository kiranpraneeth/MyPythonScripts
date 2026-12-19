#!/usr/bin/env python3
"""
Options Screener v1 — cash-secured puts (defined risk, read-only, no trading).

For each ticker: volatility context (realized-vol rank, IV vs HV) and the best
cash-secured-put candidates per expiry window, filtered by delta, DTE,
liquidity, earnings, and account-level guardrails (options_core/risk.py).

Requirements:
    pip install yfinance pandas numpy

Usage:
    python options_screener.py --tickers AAPL MSFT KO --capital 50000
    python options_screener.py --tickers KO PEP --capital 25000 --export-html csp.html
    python options_screener.py --tickers AAPL --min-dte 30 --max-dte 50 --max-delta 0.25

Notes:
  * "HV rank" is a PROXY for IV rank (free data has no IV history).
  * Delta is computed with Black-Scholes from the quoted IV.
  * Educational screening tool, not advice. Options can lose more than premium.
"""
import argparse
import html
import math
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime

try:
    import pandas as pd
    import yfinance as yf
except ImportError:
    print("Missing dependency. Run:  pip install yfinance pandas numpy")
    sys.exit(1)

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    ANSI = {"g": Fore.GREEN, "y": Fore.YELLOW, "r": Fore.RED, "": ""}
    BOLD, CYAN, RESET = Style.BRIGHT, Fore.CYAN, Style.RESET_ALL
except ImportError:
    ANSI = {"g": "", "y": "", "r": "", "": ""}
    BOLD = CYAN = RESET = ""

from options_core.greeks import prob_otm_put, put_delta
from options_core.tickers import load_ticker_file, normalize_ticker
from options_core.risk import GUARDRAILS, check_csp, stress_loss_csp
from options_core.volatility import hv_rank


@dataclass
class Candidate:
    expiry: str
    dte: int
    strike: float
    bid: float
    ask: float
    mid: float
    iv: float
    delta: float
    prob_otm: float
    oi: int
    spread_pct: float
    annualized: float       # premium / collateral annualized
    breakeven: float
    collateral: float
    stress_loss: float      # $ per contract under the stress drop
    ok: bool
    flags: list = field(default_factory=list)


@dataclass
class TickerResult:
    ticker: str
    price: float = float("nan")
    hv30: float = float("nan")
    hv_rank: float = float("nan")
    atm_iv: float = float("nan")
    iv_hv: float = float("nan")
    next_earnings: date = None
    candidates: list = field(default_factory=list)
    error: str = ""


def next_earnings_date(t: "yf.Ticker"):
    try:
        cal = t.calendar
        d = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if d:
            d = d[0] if isinstance(d, (list, tuple)) else d
            return d if isinstance(d, date) else pd.Timestamp(d).date()
    except Exception:
        pass
    return None


def screen_ticker(ticker: str, capital: float, g) -> TickerResult:
    r = TickerResult(ticker)
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="1y")["Close"].dropna()
        if len(hist) < 90:
            r.error = "not enough price history"
            return r
        r.price = float(hist.iloc[-1])
        r.hv30, r.hv_rank = hv_rank(hist)
        r.next_earnings = next_earnings_date(t)

        expiries = t.options
        if not expiries:
            r.error = "no listed options"
            return r

        today = date.today()
        atm_ivs = []
        for exp in expiries:
            dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
            if dte < g.min_dte or dte > g.max_dte:
                continue
            puts = t.option_chain(exp).puts
            T = dte / 365.0

            # ATM IV reference (nearest strike to spot)
            atm = puts.iloc[(puts["strike"] - r.price).abs().argsort()[:1]]
            if len(atm) and atm["impliedVolatility"].iloc[0] > 0.01:
                atm_ivs.append(float(atm["impliedVolatility"].iloc[0]))

            for _, row in puts.iterrows():
                K, bid, ask = float(row["strike"]), float(row["bid"] or 0), float(row["ask"] or 0)
                iv = float(row["impliedVolatility"] or 0)
                if K >= r.price or bid <= 0 or ask <= 0 or iv < 0.01:
                    continue
                d = put_delta(r.price, K, T, iv)
                if math.isnan(d) or not (g.min_abs_delta <= abs(d) <= g.max_abs_delta):
                    continue
                mid = (bid + ask) / 2
                oi = int(row["openInterest"]) if pd.notna(row["openInterest"]) else 0
                spread = (ask - bid) / mid
                flags = []
                if oi < g.min_open_interest:
                    flags.append(f"OI {oi} < {g.min_open_interest}")
                if spread > g.max_spread_pct:
                    flags.append(f"spread {spread:.0%}")
                if (g.skip_if_earnings_before_expiry and r.next_earnings
                        and today <= r.next_earnings <= datetime.strptime(exp, "%Y-%m-%d").date()):
                    flags.append(f"earnings {r.next_earnings}")
                collateral = K * 100
                ok_risk, why = check_csp(capital, K, mid, r.price, g)
                flags += why
                r.candidates.append(Candidate(
                    expiry=exp, dte=dte, strike=K, bid=bid, ask=ask, mid=mid, iv=iv,
                    delta=d, prob_otm=prob_otm_put(r.price, K, T, iv), oi=oi,
                    spread_pct=spread, annualized=(mid / K) * (365 / dte),
                    breakeven=K - mid, collateral=collateral,
                    stress_loss=stress_loss_csp(K, mid, g.stress_drop_pct, r.price) * 100,
                    ok=not flags, flags=flags))

        if atm_ivs:
            r.atm_iv = sum(atm_ivs) / len(atm_ivs)
            if r.hv30 and not math.isnan(r.hv30):
                r.iv_hv = r.atm_iv / r.hv30
        # best first: passing candidates, then highest annualized yield
        r.candidates.sort(key=lambda c: (not c.ok, -c.annualized))
    except Exception as e:  # network / data quirks: report, don't crash the run
        r.error = f"{type(e).__name__}: {e}"[:120]
    return r


# ── colour grading (g = favourable for a put seller, y = ok, r = weak) ───────

def grade(metric: str, v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if metric == "hv_rank":    return "g" if v >= 50 else "y" if v >= 25 else "r"
    if metric == "iv_hv":      return "g" if v >= 1.2 else "y" if v >= 1.0 else "r"
    if metric == "delta":      return "g" if abs(v) <= 0.20 else "y"
    if metric == "prob_otm":   return "g" if v >= 0.80 else "y" if v >= 0.70 else "r"
    if metric == "annualized": return "g" if v >= 0.20 else "y" if v >= 0.10 else "r"
    if metric == "oi":         return "g" if v >= 1000 else "y" if v >= 100 else "r"
    if metric == "spread":     return "g" if v <= 0.05 else "y" if v <= 0.10 else "r"
    return ""


def col(text: str, g: str) -> str:
    return f"{ANSI[g]}{text}{RESET}" if g else text


# ── output ────────────────────────────────────────────────────────────────────

def vol_note(r: TickerResult) -> str:
    if math.isnan(r.hv_rank):
        return "n/a"
    if r.hv_rank >= 50 and (math.isnan(r.iv_hv) or r.iv_hv >= 1.0):
        return "rich premium"
    if r.hv_rank < 25:
        return "cheap premium"
    return "neutral"


NOTE_GRADE = {"rich premium": "g", "neutral": "y", "cheap premium": "r", "n/a": ""}


def print_result(r: TickerResult, top: int):
    if math.isnan(r.price):
        print(f"\n{BOLD}{r.ticker}{RESET}")
    else:
        print(f"\n{BOLD}{r.ticker}  ${r.price:,.2f}{RESET}")
    if r.error:
        print(f"  {col('! ' + r.error, 'r')}")
        return
    ed = f" | next earnings {r.next_earnings}" if r.next_earnings else ""
    note = vol_note(r)
    print(f"  HV30 {r.hv30:.0%} | HV rank {col(f'{r.hv_rank:.0f}/100', grade('hv_rank', r.hv_rank))} | "
          f"ATM IV {r.atm_iv:.0%} | IV/HV {col(f'{r.iv_hv:.2f}', grade('iv_hv', r.iv_hv))} | "
          f"{col(note, NOTE_GRADE[note])}{ed}")
    ok = [c for c in r.candidates if c.ok][:top]
    if not ok:
        print(f"  {col('no candidates passed filters', 'r')} ({len(r.candidates)} rejected). Closest misses:")
        for c in r.candidates[:3]:
            print(f"    {c.expiry} ${c.strike:.0f}P mid {c.mid:.2f} delta {c.delta:.2f} -> "
                  f"{col('; '.join(c.flags), 'r')}")
        return
    print(f"  {CYAN}{'expiry':10} {'DTE':>3} {'strike':>8} {'mid':>6} {'delta':>6} {'P(OTM)':>6} "
          f"{'ann.%':>6} {'b/e':>8} {'collat':>8} {'OI':>6}{RESET}")
    for c in ok:
        print(f"  {c.expiry:10} {c.dte:3d} {c.strike:8.2f} {c.mid:6.2f} "
              f"{col(f'{c.delta:6.2f}', grade('delta', c.delta))} "
              f"{col(f'{c.prob_otm:6.0%}', grade('prob_otm', c.prob_otm))} "
              f"{col(f'{c.annualized:6.1%}', grade('annualized', c.annualized))} "
              f"{c.breakeven:8.2f} {c.collateral:8,.0f} "
              f"{col(f'{c.oi:6d}', grade('oi', c.oi))}")
    print(f"  {col('green', 'g')} favourable  {col('amber', 'y')} acceptable  {col('red', 'r')} weak "
          f"(for a put seller)")


def td(text, g=""):
    return f'<td class="{g}">{text}</td>' if g else f"<td>{text}</td>"


def export_html(results, path, capital, g):
    rows = []
    for r in results:
        if r.error:
            rows.append(f"<tr><td>{html.escape(r.ticker)}</td><td colspan=14>{html.escape(r.error)}</td></tr>")
            continue
        for c in [c for c in r.candidates if c.ok][:5]:
            rows.append("<tr>" + "".join([
                td(r.ticker), td(f"{r.price:,.2f}"),
                td(f"{r.hv_rank:.0f}", grade("hv_rank", r.hv_rank)),
                td(f"{r.iv_hv:.2f}", grade("iv_hv", r.iv_hv)),
                td(vol_note(r), NOTE_GRADE[vol_note(r)]),
                td(c.expiry), td(c.dte), td(f"{c.strike:.2f}"), td(f"{c.mid:.2f}"),
                td(f"{c.delta:.2f}", grade("delta", c.delta)),
                td(f"{c.prob_otm:.0%}", grade("prob_otm", c.prob_otm)),
                td(f"{c.annualized:.1%}", grade("annualized", c.annualized)),
                td(f"{c.breakeven:.2f}"), td(f"{c.collateral:,.0f}"),
                td(f"{c.oi:,}", grade("oi", c.oi))]) + "</tr>")
    head = ["Ticker", "Price", "HV rank", "IV/HV", "Premium", "Expiry", "DTE", "Strike", "Mid",
            "Delta", "P(OTM)", "Ann. yield", "Breakeven", "Collateral", "OI"]
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>CSP Screener</title>
<style>body{{font:14px system-ui;margin:2rem}}table{{border-collapse:collapse}}
th,td{{border:1px solid #ccc;padding:4px 8px;text-align:right}}th{{background:#f3f3f3}}
td:first-child,td:nth-child(5){{text-align:left}}
.g{{background:#dcfce7;color:#16a34a}}.y{{background:#fef3c7;color:#b45309}}.r{{background:#fee2e2;color:#dc2626}}</style></head><body>
<h2>Cash-secured put candidates</h2>
<p>Generated {datetime.now():%Y-%m-%d %H:%M} | account ${capital:,.0f} | DTE {g.min_dte}-{g.max_dte} |
|delta| {g.min_abs_delta}-{g.max_abs_delta} | max loss/trade {g.max_loss_pct_per_trade:.0%} under a
{g.stress_drop_pct:.0%} drop. HV rank is a proxy for IV rank. Educational only.</p>
<table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{''.join(rows)}</table></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"\nHTML report saved: {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Screen cash-secured put candidates.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--tickers", nargs="+", metavar="TICKER")
    p.add_argument("--tickers-file", metavar="FILE.txt",
                   help="Ticker file, e.g. from stock_screener.py --emit-tickers")
    p.add_argument("--capital", type=float, required=True, help="Account size in $ (drives guardrails)")
    p.add_argument("--min-dte", type=int, default=GUARDRAILS.min_dte)
    p.add_argument("--max-dte", type=int, default=GUARDRAILS.max_dte)
    p.add_argument("--min-delta", type=float, default=GUARDRAILS.min_abs_delta)
    p.add_argument("--max-delta", type=float, default=GUARDRAILS.max_abs_delta)
    p.add_argument("--top", type=int, default=5, help="Candidates shown per ticker")
    p.add_argument("--export-html", metavar="FILE.html")
    p.add_argument("--throttle", type=float, default=0.5)
    return p.parse_args()


def main():
    a = parse_args()
    tickers = [normalize_ticker(t) for t in (a.tickers or [])]
    if a.tickers_file:
        tickers += load_ticker_file(a.tickers_file)
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        sys.exit("Give --tickers and/or --tickers-file")
    g = replace(GUARDRAILS, min_dte=a.min_dte, max_dte=a.max_dte,
                min_abs_delta=a.min_delta, max_abs_delta=a.max_delta)
    print(f"Options Screener v1 — cash-secured puts | account ${a.capital:,.0f} | "
          f"DTE {g.min_dte}-{g.max_dte} | |delta| {g.min_abs_delta}-{g.max_abs_delta}")
    results = []
    for i, tk in enumerate(tickers):
        r = screen_ticker(tk, a.capital, g)
        results.append(r)
        print_result(r, a.top)
        if i < len(tickers) - 1:
            time.sleep(a.throttle)
    if a.export_html:
        export_html(results, a.export_html, a.capital, g)


if __name__ == "__main__":
    main()
