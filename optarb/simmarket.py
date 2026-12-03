"""A synthetic market for testing the backtest machinery: a price path and one option chain per day.

**Synthetic.** Nothing here is evidence that any strategy makes money. It exists so the backtest can be
checked against a known answer: in a world where implied vol is set to ``vrp_ratio`` times the true
conditional vol, selling premium should make money after costs when the ratio is comfortably above 1,
and lose about the costs when it is 1 or below. If the machinery couldn't tell those worlds apart,
nothing it said about real data would mean anything.

The price follows a GJR-GARCH(1,1) with Student-t shocks (fat tails, and vol that rises more after
falls than after rises), the same broad shape as an equity index. Each day's chain lists Friday expiries
out to ``max_days``, prices European options with Black-Scholes at ``vrp_ratio`` times the true expected
vol over that expiry's life plus a downward skew, and quotes a bid/ask around that. The expected vol comes
from the GARCH's own mean reversion (today's variance decays toward the long-run level), so a ratio of
1.0 really is fair for every expiry, not just the shortest one.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd

from optarb.models import ExerciseStyle, OptionQuote, OptionsChain, Right, Underlying
from optarb.pricing import bsm_price
from optarb.providers.synthetic import _half_spread, _round, _skew_vol

TRADING_DAYS = 252
OMEGA, ALPHA, GAMMA, BETA, NU = 2e-6, 0.03, 0.10, 0.90, 5.0
PERSISTENCE = ALPHA + 0.5 * GAMMA + BETA
LONG_RUN_VAR = OMEGA / (1 - PERSISTENCE)  # daily


def term_vol(spot_vol: float, days: int) -> float:
    """Annualized vol over the next ``days`` trading days expected by the GARCH, given today's spot vol."""
    v0 = spot_vol**2 / TRADING_DAYS
    n = max(int(days), 1)
    k = np.arange(n)
    mean_var = LONG_RUN_VAR + (PERSISTENCE**k) * (v0 - LONG_RUN_VAR)
    return math.sqrt(float(mean_var.mean()) * TRADING_DAYS)


def simulate_path(n_days: int, seed: int = 1, spot0: float = 100.0, start: date = date(2020, 1, 2)) -> pd.DataFrame:
    """Daily closes and true conditional vol (annualized) from a GJR-GARCH(1,1) with t(5) shocks."""
    rng = np.random.default_rng(seed)
    omega, alpha, gamma, beta, nu = OMEGA, ALPHA, GAMMA, BETA, NU
    var = LONG_RUN_VAR
    closes, vols, s = [], [], spot0
    for _ in range(n_days):
        vols.append(math.sqrt(var * TRADING_DAYS))
        z = rng.standard_t(nu) / math.sqrt(nu / (nu - 2))
        r = math.sqrt(var) * z + 0.0002
        s *= math.exp(r)
        closes.append(s)
        var = omega + (alpha + gamma * (r < 0)) * r * r + beta * var
    days = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame({"close": closes, "true_vol": vols}, index=days.rename("date"))


def _fridays(after: date, max_days: int) -> list[date]:
    d = after + timedelta(days=(4 - after.weekday()) % 7 or 7)
    out = []
    while (d - after).days <= max_days:
        out.append(d)
        d += timedelta(days=7)
    return out


def chain_for_day(
    day: date,
    spot: float,
    true_vol: float,
    vrp_ratio: float,
    symbol: str = "SIMX",
    max_days: int = 63,
    n_strikes: int = 41,
    rate: float = 0.0,
    tick: float = 0.01,
) -> OptionsChain:
    """Chain as of 3 pm New York on ``day`` (20:00 UTC). ``true_vol`` is today's annualized conditional vol."""
    asof = datetime.combine(day, time(20, 0), tzinfo=UTC)
    step = max(round(spot * 0.01, 0), 1.0)
    center = round(spot / step) * step
    strikes = [center + step * (i - n_strikes // 2) for i in range(n_strikes)]
    probe = OptionsChain(Underlying(symbol, spot, spot), asof, ExerciseStyle.EUROPEAN)
    quotes = []
    for exp in _fridays(day, max_days):
        T = probe.year_fraction(exp)
        base = vrp_ratio * term_vol(true_vol, int(np.busday_count(day, exp)) or 1)
        for K in strikes:
            m = K / spot
            sigma = _skew_vol(base, m, T)
            for right in (Right.CALL, Right.PUT):
                fair = bsm_price(spot, K, T, rate, sigma, right)
                half = _half_spread(fair, m, T, tick)
                bid = _round(max(fair - half, 0.0), tick, up=False)
                ask = _round(fair + half, tick, up=True)
                if ask <= bid:
                    ask = round(bid + tick, 2)
                quotes.append(OptionQuote(K, exp, right, bid, ask, last=round(fair, 2), vendor_iv=round(sigma, 4)))
    half = max(0.01, round(spot * 0.0001, 2))
    return OptionsChain(
        Underlying(symbol, spot - half, spot + half, spot), asof, ExerciseStyle.EUROPEAN, quotes, source="synthetic"
    )


def simulate_market(
    n_days: int = 500,
    warmup_days: int = 400,
    vrp_ratio: float = 1.2,
    seed: int = 1,
    every: int = 1,
    **chain_kwargs,
) -> tuple[list[OptionsChain], pd.DataFrame]:
    """(chains, history). History covers warmup and trading days; chains cover the trading days only."""
    path = simulate_path(n_days + warmup_days, seed)
    chains = []
    idx = path.index
    for i in range(warmup_days, len(idx), every):
        prev = path.iloc[i - 1]
        # the vol known at 3 pm is the conditional vol for today, which the GARCH sets from yesterday
        chains.append(
            chain_for_day(
                idx[i].date(), float(prev["close"]), float(path.iloc[i]["true_vol"]), vrp_ratio, **chain_kwargs
            )
        )
    return chains, path
