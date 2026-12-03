"""Real-world (not risk-neutral) distribution of the underlying at expiry, by filtered historical simulation.

The option chain already gives a risk-neutral distribution. Trading on it alone tells you nothing,
because at mid every trade is worth zero under the measure that priced it. A trade has positive
expected value only if the *physical* distribution differs from what the chain charges. So we need
an honest physical distribution, and the two common shortcuts are both wrong for this job:

* A lognormal at the forecast vol has thin tails. It makes short puts look far better than they are,
  because the crash tail is exactly what put buyers pay for.
* Raw historical returns ignore the current vol regime.

Filtered historical simulation (Barone-Adesi, Giannopoulos and Vosper, 1999) does both. Take the
underlying's own daily returns, divide each by the EWMA vol known the day before (the standardized
residuals keep the fat left tail and the skew of real history), then rebuild paths by drawing those
residuals at random and scaling them by a vol that updates along the path with the same EWMA rule,
starting from today's forecast. Vol clustering inside the option's life is kept that way, which matters
for a short-vol position.

Drift is the other trap. By default the simulated paths grow at the rate the chain implies (r - q),
so the equity risk premium is not counted as an option edge. Pass ``drift="historical"`` to keep the
average return of the history instead, and see how much of a short put's EV is just being long stocks.

Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of
derivative securities. Journal of Futures Markets 19(5), 583-602.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from optarb.forecast import EWMA_LAMBDA, TRADING_DAYS, log_returns, standardized_residuals


@dataclass(frozen=True)
class TerminalDistribution:
    """Simulated ``S_T`` for one horizon. ``spot`` is today's price."""

    spot: float
    horizon_days: int
    vol: float  # starting annualized vol of the simulation
    samples: np.ndarray  # S_T, one per path

    @property
    def log_returns(self) -> np.ndarray:
        return np.log(self.samples / self.spot)

    def realized_vol_of_paths(self) -> float:
        """Annualized vol implied by the dispersion of log S_T, for a sanity check."""
        return float(np.std(self.log_returns) / math.sqrt(self.horizon_days / TRADING_DAYS))


def simulate(
    history: pd.DataFrame,
    spot: float,
    horizon_days: int,
    start_vol: float,
    n_paths: int = 20_000,
    seed: int = 0,
    drift: str = "carry",
    carry: float = 0.0,
    lam: float = EWMA_LAMBDA,
    max_residuals: int | None = None,
) -> TerminalDistribution:
    """Draw ``n_paths`` values of S after ``horizon_days`` trading days.

    ``start_vol`` is the annualized vol forecast for the coming days. ``carry`` is the annualized
    r - q used when ``drift="carry"``. ``max_residuals`` limits the draw to the most recent residuals.
    """
    if drift not in ("carry", "historical", "zero"):
        raise ValueError("drift must be 'carry', 'historical' or 'zero'")
    h = max(int(horizon_days), 1)
    r = log_returns(history["close"])
    z = standardized_residuals(r, lam).to_numpy()
    z = z[np.isfinite(z)]
    if max_residuals:
        z = z[-max_residuals:]
    if len(z) < 250:
        raise ValueError("need at least a year of daily history to simulate")
    mean_z = z.mean()
    z = (z - mean_z) / z.std()  # unit variance, zero mean: the scale comes from start_vol
    rng = np.random.default_rng(seed)
    var = np.full(n_paths, (start_vol / math.sqrt(TRADING_DAYS)) ** 2)
    total = np.zeros(n_paths)
    for _ in range(h):
        x = rng.choice(z, size=n_paths) * np.sqrt(var)
        total += x
        var = lam * var + (1 - lam) * x * x
    # convexity: E[exp(total)] should match the chosen drift, so remove the realized mean of exp(total)
    total -= math.log(float(np.mean(np.exp(total))))
    years = h / TRADING_DAYS
    if drift == "carry":
        mu = carry * years
    elif drift == "historical":
        mu = float(r.mean()) * h + 0.5 * float(r.var()) * h  # arithmetic mean growth of the history
    else:
        mu = 0.0
    return TerminalDistribution(spot, h, start_vol, spot * np.exp(total + mu))
