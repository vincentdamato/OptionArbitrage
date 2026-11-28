"""Forecasts of realized volatility over an option's life, from daily price history only.

The edge in selling options is the gap between the volatility the market charges (implied) and the
volatility that then shows up (realized). To score a trade before it happens you need a forecast of
the second one, made with nothing but data available at the time. Three are here:

* ``trailing``: close-to-close volatility over the last ``window`` days. The naive baseline.
* ``ewma``: RiskMetrics exponentially weighted variance (lambda 0.94). Reacts fast, no fitting.
* ``har``: the heterogeneous autoregressive model of Corsi (2009), fit by OLS directly on the target
  horizon: average variance over the next h days regressed on daily, weekly (5 day) and monthly
  (22 day) realized variance. Fit only on data before the forecast date.

All forecasts are annualized vols over ``horizon`` trading days. Daily variance comes from squared
close-to-close log returns, or from the Garman-Klass range estimator when open, high and low are
there, which is less noisy.

Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of
Financial Econometrics 7(2), 174-196.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
EWMA_LAMBDA = 0.94
METHODS = ("trailing", "ewma", "har")


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close.astype(float)).diff().dropna()


def daily_variance(history: pd.DataFrame) -> pd.Series:
    """One variance estimate per day, in daily units.

    Garman-Klass (with the overnight gap added) when open/high/low are present, else squared log returns.
    """
    close = history["close"].astype(float)
    r = np.log(close).diff()
    cols = {"open", "high", "low"}
    if cols.issubset(history.columns) and history[list(cols)].notna().all().all():
        o, h, lo = (history[c].astype(float) for c in ("open", "high", "low"))
        gap = np.log(o / close.shift(1)) ** 2
        gk = 0.5 * np.log(h / lo) ** 2 - (2 * math.log(2) - 1) * np.log(close / o) ** 2
        v = gap + gk.clip(lower=0)
    else:
        v = r**2
    return v.dropna()


def ewma_variance(returns: pd.Series, lam: float = EWMA_LAMBDA, seed_window: int = 21) -> pd.Series:
    """sigma^2 for day t+1 using returns up to and including day t (daily units)."""
    r = returns.to_numpy(dtype=float)
    out = np.empty_like(r)
    var = float(np.mean(r[:seed_window] ** 2)) if len(r) >= seed_window else float(np.mean(r**2))
    for i, x in enumerate(r):
        var = lam * var + (1 - lam) * x * x
        out[i] = var
    return pd.Series(out, index=returns.index)


def _har_design(v: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "d": v,
            "w": v.rolling(5).mean(),
            "m": v.rolling(22).mean(),
        }
    )


def har_coefficients(v: pd.Series, horizon: int) -> np.ndarray | None:
    """OLS of mean variance over the next ``horizon`` days on [1, daily, weekly, monthly]. Uses all of ``v``."""
    X = _har_design(v)
    y = v[::-1].rolling(horizon).mean()[::-1].shift(-1)  # mean of v[t+1 .. t+h]
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    if len(data) < 250:
        return None
    A = np.column_stack([np.ones(len(data)), data[["d", "w", "m"]].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, data["y"].to_numpy(), rcond=None)
    return beta


def forecast_vol(history: pd.DataFrame, horizon: int, method: str = "har", window: int = 21) -> float:
    """Annualized vol forecast for the next ``horizon`` trading days, from ``history`` (oldest first).

    ``history`` needs a ``close`` column; ``open``, ``high`` and ``low`` sharpen the HAR inputs.
    Only rows in ``history`` are used, so slice it to the forecast date to stay out of the future.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    horizon = max(int(horizon), 1)
    r = log_returns(history["close"])
    if len(r) < window + 1:
        raise ValueError("not enough history for a forecast")
    if method == "trailing":
        return float(r.iloc[-window:].std(ddof=1) * math.sqrt(TRADING_DAYS))
    if method == "ewma":
        return float(math.sqrt(ewma_variance(r).iloc[-1] * TRADING_DAYS))
    v = daily_variance(history)
    beta = har_coefficients(v, horizon)
    if beta is None:  # too little history to fit: fall back to EWMA
        return forecast_vol(history, horizon, "ewma")
    x = _har_design(v).iloc[-1]
    var = beta[0] + beta[1] * x["d"] + beta[2] * x["w"] + beta[3] * x["m"]
    floor = 0.25 * float(v.iloc[-252:].mean())  # a regression can go near zero after a calm spell
    return float(math.sqrt(max(var, floor) * TRADING_DAYS))


def realized_vol_ahead(history: pd.DataFrame, horizon: int) -> pd.Series:
    """Close-to-close vol realized over the next ``horizon`` days, aligned to the forecast date."""
    r = log_returns(history["close"])
    fwd = (r**2)[::-1].rolling(horizon).sum()[::-1].shift(-1)
    return np.sqrt(fwd / horizon * TRADING_DAYS)


def standardized_residuals(returns: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """z_t = r_t / sigma_t, with sigma_t the EWMA vol known the day before. Keeps fat tails, removes clustering."""
    var = ewma_variance(returns, lam).shift(1)
    z = returns / np.sqrt(var)
    return z.dropna()
