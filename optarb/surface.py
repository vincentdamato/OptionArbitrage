"""An arbitrage-free implied vol surface built from one snapshot's own bid and ask.

Every input comes from the chain itself, with public methods:

1. **Forward and discount factor per expiry** from put-call parity, ``C - P = DF * (F - K)``
   (``optarb.forwards``). No assumed rate or dividend.
2. **Implied vol at the bid, mid and ask** of each out-of-the-money quote with Black-76 on that forward
   (Black 1976). Puts below the forward, calls at or above it, so every point is the liquid side.
3. **SVI per expiry** (Gatheral 2004), the "raw" form ``w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))``
   in total variance ``w = iv^2 T`` against log-moneyness ``k = ln(K / F)``, fitted to the mids with weights
   from the bid/ask width in vol. Each slice is then checked for butterfly arbitrage with the density
   condition ``g(k) >= 0`` of Gatheral and Jacquier (2014), and neighbouring slices for calendar arbitrage
   (total variance must not fall as maturity rises at any ``k``).
4. **SSVI across expiries** (Gatheral and Jacquier 2014), ``w(k, theta) = theta / 2 * (1 + rho phi k +
   sqrt((phi k + rho)^2 + 1 - rho^2))`` with the power-law ``phi(theta) = eta / (theta^g (1 + theta)^(1 - g))``.
   ATM total variance ``theta`` is made non-decreasing in maturity, and the fit is held to ``g <= 1/2`` and
   ``eta (1 + |rho|) <= 2``. Under those limits their Theorems 4.1 and 4.2 rule out calendar and butterfly
   arbitrage, so this surface is the one the rest of the package reads. The same numerical checks are run on
   it anyway and reported.

What a fit can't do: make a bad quote good. A slice needs enough two-sided out-of-the-money quotes, and the
report says how many fitted vols land inside each quote's own bid/ask vol band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from optarb.forwards import fit_forward
from optarb.models import ExerciseStyle, OptionsChain, Right
from optarb.pricing import black76_implied_vol

K_GRID = np.linspace(-1.0, 1.0, 201)  # log-moneyness grid for the arbitrage checks


# --- market data per expiry ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SliceData:
    """Out-of-the-money quotes for one expiry, in total variance against log-moneyness."""

    expiration: date
    T: float
    forward: float
    discount_factor: float
    strike: np.ndarray
    k: np.ndarray
    w_mid: np.ndarray
    w_bid: np.ndarray  # nan where the bid is zero or below intrinsic
    w_ask: np.ndarray
    weight: np.ndarray

    @property
    def n(self) -> int:
        return len(self.k)


def slice_data(
    chain: OptionsChain, expiration: date, min_quotes: int = 6, max_spread_pct: float = 60.0
) -> SliceData | None:
    """Black-76 vols at bid, mid and ask for every two-sided out-of-the-money quote of one expiry."""
    if chain.exercise_style is not ExerciseStyle.EUROPEAN:
        return None
    fit = fit_forward(chain, expiration)
    if fit is None or fit.T <= 0:
        return None
    F, df, T = fit.forward, fit.discount_factor, fit.T
    rows = []
    for q in chain.quotes:
        if q.expiration != expiration or q.bid <= 0 or q.ask <= q.bid or q.spread_pct > max_spread_pct:
            continue
        if (q.right is Right.PUT and q.strike >= F) or (q.right is Right.CALL and q.strike < F):
            continue
        iv = black76_implied_vol(q.mid, F, q.strike, T, df, q.right)
        if iv is None or not 0.01 < iv < 5:
            continue
        lo = black76_implied_vol(q.bid, F, q.strike, T, df, q.right)
        hi = black76_implied_vol(q.ask, F, q.strike, T, df, q.right)
        rows.append((q.strike, iv, lo if lo is not None else np.nan, hi if hi is not None else np.nan))
    if len(rows) < min_quotes:
        return None
    K, iv, lo, hi = (np.array(c, dtype=float) for c in zip(*sorted(rows), strict=True))
    width = np.where(np.isfinite(hi - lo), hi - lo, 2 * iv)
    weight = 1.0 / np.maximum(width, 0.002) ** 2
    return SliceData(expiration, T, F, df, K, np.log(K / F), iv**2 * T, lo**2 * T, hi**2 * T, weight / weight.max())


# --- SVI per expiry -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k: np.ndarray | float) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k: np.ndarray) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k: np.ndarray) -> np.ndarray:
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5


def density_g(w: np.ndarray, dw: np.ndarray, d2w: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Gatheral and Jacquier (2014), section 2: the risk-neutral density is non-negative where g(k) >= 0."""
    w = np.maximum(w, 1e-12)
    return (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2


def fit_svi(s: SliceData) -> SVI:
    """Weighted least squares on total variance, from a few starting points for ``m``, keeping the minimum
    total variance ``a + b s sqrt(1 - rho^2)`` non-negative (Gatheral 2004)."""
    k, w, wt = s.k, s.w_mid, np.sqrt(s.weight)
    wmax = float(w.max())
    best = None

    def resid(p: np.ndarray) -> np.ndarray:
        a, b, rho, m, sig = p
        model = SVI(a, b, rho, m, sig).w(k)
        floor = a + b * sig * math.sqrt(max(1 - rho * rho, 0.0))
        return np.append((model - w) * wt / wmax, 10.0 * min(floor, 0.0) / wmax)

    lo = [-wmax, 1e-6, -0.999, 2 * k.min() - 0.1, 1e-4]
    hi = [wmax, 10.0, 0.999, 2 * k.max() + 0.1, 2.0]
    for m0 in (k[np.argmin(w)], 0.0, 0.1, -0.1):
        x0 = [max(w.min() * 0.5, 1e-6), 0.1, -0.5, float(np.clip(m0, lo[3] + 1e-6, hi[3] - 1e-6)), 0.1]
        r = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=2000)
        if best is None or r.cost < best.cost:
            best = r
    return SVI(*map(float, best.x))


# --- SSVI across expiries -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SSVI:
    rho: float
    eta: float
    gamma: float
    T: np.ndarray  # maturities of the fitted slices, ascending
    theta: np.ndarray  # ATM total variance at each, non-decreasing

    def phi(self, theta: np.ndarray | float) -> np.ndarray:
        theta = np.maximum(np.asarray(theta, dtype=float), 1e-12)
        return self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))

    def theta_at(self, T: float) -> float:
        """ATM total variance at maturity T: linear in T between fitted slices (so still non-decreasing),
        flat vol before the first and after the last."""
        if self.T[0] >= T:
            return float(self.theta[0] * T / self.T[0])
        if self.T[-1] <= T:
            return float(self.theta[-1] * T / self.T[-1])
        return float(np.interp(T, self.T, self.theta))

    def w(self, k: np.ndarray | float, theta: float) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        p = self.phi(theta)
        return theta / 2 * (1 + self.rho * p * k + np.sqrt((p * k + self.rho) ** 2 + 1 - self.rho**2))

    def derivatives(self, k: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = float(self.phi(theta))
        root = np.sqrt((p * k + self.rho) ** 2 + 1 - self.rho**2)
        w = theta / 2 * (1 + self.rho * p * k + root)
        dw = theta / 2 * p * (self.rho + (p * k + self.rho) / root)
        d2w = theta / 2 * p * p * (1 - self.rho**2) / root**3
        return w, dw, d2w

    def iv(self, k: np.ndarray | float, T: float) -> np.ndarray:
        return np.sqrt(np.maximum(self.w(k, self.theta_at(T)), 0.0) / T)


def _atm_theta(s: SliceData, svi: SVI) -> float:
    return float(max(svi.w(0.0), 1e-8))


def fit_ssvi(slices: list[SliceData], svis: list[SVI]) -> SSVI:
    """Global fit of rho, eta and gamma with theta from each slice's ATM point, made non-decreasing.
    eta is written as ``2 s / (1 + |rho|)`` with s in (0, 1], so the no-arbitrage limit holds by construction."""
    order = np.argsort([s.T for s in slices])
    slices = [slices[i] for i in order]
    svis = [svis[i] for i in order]
    T = np.array([s.T for s in slices])
    theta = np.maximum.accumulate(np.array([_atm_theta(s, v) for s, v in zip(slices, svis, strict=True)]))
    k = np.concatenate([s.k for s in slices])
    w = np.concatenate([s.w_mid for s in slices])
    wt = np.sqrt(np.concatenate([s.weight for s in slices]))
    th = np.concatenate([np.full(s.n, t) for s, t in zip(slices, theta, strict=True)])
    scale = np.concatenate([np.full(s.n, t) for s, t in zip(slices, theta, strict=True)])

    def build(p: np.ndarray) -> SSVI:
        rho, sc, g = p
        return SSVI(float(rho), float(2 * sc / (1 + abs(rho))), float(g), T, theta)

    def resid(p: np.ndarray) -> np.ndarray:
        model = build(p)
        phi = model.phi(th)
        mw = th / 2 * (1 + model.rho * phi * k + np.sqrt((phi * k + model.rho) ** 2 + 1 - model.rho**2))
        return (mw - w) * wt / scale

    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        r = least_squares(resid, [rho0, 0.5, 0.4], bounds=([-0.999, 1e-3, 1e-3], [0.999, 1.0, 0.5]), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    return build(best.x)


# --- the surface and its checks -----------------------------------------------------------------------------


@dataclass
class Surface:
    symbol: str
    slices: list[SliceData]
    svi: list[SVI]
    ssvi: SSVI | None
    skipped: list[date] = field(default_factory=list)  # expiries with too few clean quotes to fit

    def iv(self, expiration: date, strike: float, model: str = "ssvi") -> float | None:
        s = next((s for s in self.slices if s.expiration == expiration), None)
        if s is None:
            return None
        k = math.log(strike / s.forward)
        if model == "svi":
            v = self.svi[self.slices.index(s)]
            return float(math.sqrt(max(float(v.w(k)), 0.0) / s.T))
        return float(self.ssvi.iv(k, s.T)) if self.ssvi is not None else None

    def _w(self, i: int, k: np.ndarray, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if model == "svi":
            v = self.svi[i]
            return v.w(k), v.dw(k), v.d2w(k)
        return self.ssvi.derivatives(k, self.ssvi.theta_at(self.slices[i].T))

    def butterfly_min_g(self, i: int, model: str = "ssvi", quoted_only: bool = False) -> float:
        """Smallest g(k) on the wide grid, or only across the quoted strikes; negative is butterfly arbitrage."""
        k = K_GRID
        if quoted_only:
            s = self.slices[i]
            k = np.linspace(s.k.min(), s.k.max(), 101)
        w, dw, d2w = self._w(i, k, model)
        return float(density_g(w, dw, d2w, k).min())

    def calendar_min_gap(self, i: int, model: str = "ssvi") -> float | None:
        """Smallest w(k, T_i) - w(k, T_{i-1}) on the grid; negative is calendar arbitrage. None for the first."""
        if i == 0:
            return None
        return float((self._w(i, K_GRID, model)[0] - self._w(i - 1, K_GRID, model)[0]).min())

    def table(self) -> pd.DataFrame:
        rows = []
        for i, s in enumerate(self.slices):
            svi = self.svi[i]
            fit_iv = np.sqrt(np.maximum(self.ssvi.w(s.k, self.ssvi.theta_at(s.T)), 0) / s.T) if self.ssvi else None
            svi_iv = np.sqrt(np.maximum(svi.w(s.k), 0) / s.T)
            mid_iv = np.sqrt(s.w_mid / s.T)
            lo, hi = np.sqrt(s.w_bid / s.T), np.sqrt(s.w_ask / s.T)

            def inside(f: np.ndarray, lo=lo, hi=hi) -> float:
                return float(np.nanmean((f >= lo - 1e-4) & (f <= hi + 1e-4)))

            row = {
                "expiration": s.expiration,
                "days": round(s.T * 365, 1),
                "forward": s.forward,
                "quotes": s.n,
                "atm iv": float(self.ssvi.iv(0.0, s.T)) if self.ssvi else float(np.sqrt(svi.w(0.0) / s.T)),
                "skew (dIV/dk at the money)": atm_skew(self, i),
                "25d risk reversal": risk_reversal_25d(self, i),
                "svi rmse (vol pts)": 100 * float(np.sqrt(np.mean((svi_iv - mid_iv) ** 2))),
                "svi inside bid/ask": inside(svi_iv),
                "svi butterfly ok, quoted strikes": self.butterfly_min_g(i, "svi", quoted_only=True) >= -1e-6,
                "svi butterfly ok, k -1 to 1": self.butterfly_min_g(i, "svi") >= -1e-6,
                "svi calendar ok": (g := self.calendar_min_gap(i, "svi")) is None or g >= -1e-6,
            }
            if self.ssvi is not None:
                row |= {
                    "ssvi rmse (vol pts)": 100 * float(np.sqrt(np.mean((fit_iv - mid_iv) ** 2))),
                    "ssvi inside bid/ask": inside(fit_iv),
                    "ssvi butterfly ok, k -1 to 1": self.butterfly_min_g(i) >= -1e-6,
                    "ssvi calendar ok": (g := self.calendar_min_gap(i)) is None or g >= -1e-6,
                }
            rows.append(row)
        return pd.DataFrame(rows)


def _iv_fn(surface: Surface, i: int):
    s = surface.slices[i]
    if surface.ssvi is not None:
        th = surface.ssvi.theta_at(s.T)
        return lambda k: math.sqrt(max(float(surface.ssvi.w(k, th)), 0.0) / s.T)
    v = surface.svi[i]
    return lambda k: math.sqrt(max(float(v.w(k)), 0.0) / s.T)


def atm_skew(surface: Surface, i: int, h: float = 0.01) -> float:
    f = _iv_fn(surface, i)
    return (f(h) - f(-h)) / (2 * h)


def risk_reversal_25d(surface: Surface, i: int) -> float | None:
    """25-delta put vol minus 25-delta call vol, on forward (Black-76) delta, read off the fitted surface."""
    s = surface.slices[i]
    f = _iv_fn(surface, i)

    def k_at(call_delta: float) -> float | None:
        d1_target = norm.ppf(call_delta)

        def gap(k: float) -> float:
            sig = f(k) * math.sqrt(s.T)
            return (-k + sig * sig / 2) / sig - d1_target

        try:
            return brentq(gap, -2.0, 2.0)
        except ValueError:
            return None

    kp, kc = k_at(0.75), k_at(0.25)  # a 25-delta put has call delta 0.75
    if kp is None or kc is None:
        return None
    return f(kp) - f(kc)


def build_surface(chain: OptionsChain, min_days: float = 2.0, min_quotes: int = 6) -> Surface:
    """Fit every expiry with enough clean quotes (and at least ``min_days`` to go: the last day's smile is
    dominated by the bid/ask), then the SSVI surface across them."""
    slices, svis, skipped = [], [], []
    for exp in chain.expirations:
        s = slice_data(chain, exp, min_quotes=min_quotes)
        if s is None or min_days > s.T * 365:
            skipped.append(exp)
            continue
        slices.append(s)
        svis.append(fit_svi(s))
    ssvi = fit_ssvi(slices, svis) if len(slices) >= 2 else None
    if ssvi is not None:
        order = np.argsort([s.T for s in slices])
        slices, svis = [slices[i] for i in order], [svis[i] for i in order]
    return Surface(chain.symbol, slices, svis, ssvi, skipped)


def write_report(surface: Surface, path) -> str:
    from pathlib import Path

    from optarb.iv_study import _md

    tab = surface.table()
    lines = [f"# Vol surface: {surface.symbol}", ""]
    if surface.ssvi is not None:
        p = surface.ssvi
        lines += [f"SSVI: rho {p.rho:.3f}, eta {p.eta:.3f}, gamma {p.gamma:.3f} "
                  f"(eta x (1 + |rho|) = {p.eta * (1 + abs(p.rho)):.3f}, limit 2; gamma limit 0.5)", ""]  # fmt: skip
    if not tab.empty:
        lines += [_md(tab)]
    else:
        lines += ["No expiry had enough clean out-of-the-money quotes to fit."]
    if surface.skipped:
        lines += ["", "Skipped (too few clean out-of-the-money quotes, or under 2 days): "
                  + ", ".join(str(d) for d in surface.skipped)]  # fmt: skip
    lines += ["", "Methods and sources: docs/PRICING.md. Vols in decimals; rmse in vol points against mids; "
              "'inside bid/ask' is the share of quotes whose fitted vol is between the bid and ask vols."]  # fmt: skip
    text = "\n".join(lines) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
    return text
