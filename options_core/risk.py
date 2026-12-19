"""Code-enforced guardrails (ported in spirit from ai-portfolio-manager).

These are limits the screener applies to every candidate. Edit here, not
ad hoc at the command line. Defined-risk only: cash-secured puts in v1.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Guardrails:
    max_loss_pct_per_trade: float = 0.02   # 2% of account, realistic loss assumption
    max_collateral_pct_per_trade: float = 0.15  # no single name > 15% of account tied up
    min_open_interest: int = 100
    max_spread_pct: float = 0.10           # (ask-bid)/mid
    min_dte: int = 21
    max_dte: int = 60
    min_abs_delta: float = 0.10
    max_abs_delta: float = 0.30
    skip_if_earnings_before_expiry: bool = True
    stress_drop_pct: float = 0.20          # "what if the stock falls 20%" loss test


GUARDRAILS = Guardrails()


def stress_loss_csp(strike: float, premium: float, stress_drop_pct: float, spot: float) -> float:
    """Per-share loss on a cash-secured put if spot drops stress_drop_pct (>=0)."""
    price_after = spot * (1 - stress_drop_pct)
    return max(0.0, strike - price_after - premium)


def check_csp(capital: float, strike: float, premium: float, spot: float, g: Guardrails = GUARDRAILS):
    """Return (ok, reasons). Sizes 1 contract (100 shares)."""
    reasons = []
    collateral = strike * 100
    if collateral > capital * g.max_collateral_pct_per_trade:
        reasons.append(f"collateral ${collateral:,.0f} > {g.max_collateral_pct_per_trade:.0%} of account")
    loss = stress_loss_csp(strike, premium, g.stress_drop_pct, spot) * 100
    if loss > capital * g.max_loss_pct_per_trade:
        reasons.append(f"-{g.stress_drop_pct:.0%} stress loss ${loss:,.0f} > {g.max_loss_pct_per_trade:.0%} of account")
    return (not reasons), reasons
