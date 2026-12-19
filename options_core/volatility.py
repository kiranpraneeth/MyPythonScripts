"""Volatility measures.

yfinance has no historical implied-vol series, so true IV Rank is not
available for free. We use realized-volatility rank as a PROXY and compare
current implied vol to realized vol (the "volatility risk premium").
"""
import math
import numpy as np
import pandas as pd


def hv_series(close: pd.Series, window: int = 30) -> pd.Series:
    """Annualized rolling realized vol from daily closes."""
    rets = np.log(close / close.shift(1))
    return rets.rolling(window).std() * math.sqrt(252)


def hv_rank(close: pd.Series, window: int = 30):
    """Returns (current_hv, rank_0_to_100) over the available history (~1y)."""
    hv = hv_series(close, window).dropna()
    if len(hv) < 60:
        return float("nan"), float("nan")
    cur, lo, hi = hv.iloc[-1], hv.min(), hv.max()
    rank = 100.0 * (cur - lo) / (hi - lo) if hi > lo else float("nan")
    return float(cur), float(rank)
