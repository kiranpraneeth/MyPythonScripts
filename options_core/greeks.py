"""Black-Scholes helpers (European approximation; fine for screening)."""
import math


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1_d2(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def put_delta(S: float, K: float, T: float, sigma: float, r: float = 0.04) -> float:
    """Put delta (negative number). T in years. Returns nan on bad input."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return float("nan")
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return _ncdf(d1) - 1.0


def prob_otm_put(S: float, K: float, T: float, sigma: float, r: float = 0.04) -> float:
    """Risk-neutral probability a put finishes out of the money, i.e. N(d2)."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return float("nan")
    _, d2 = _d1_d2(S, K, T, r, sigma)
    return _ncdf(d2)
