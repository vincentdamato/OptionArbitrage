"""Cost-aware screener for option premium trades, scored on expected value after every cost.

What this is for. Pure no-arbitrage violations (``optarb.arbitrage``) are rare and usually gone after
costs. The one options edge with broad, long-run evidence behind it is the volatility risk premium:
index options, puts most of all, are priced at implied vols that are on average above the volatility
that then shows up. So the screener here looks for trades that *sell* that premium where it is wide
enough to pay for the bid/ask spread and commissions, and with defined risk so one crash can't wipe
out an account. ``docs/EVIDENCE.md`` says what the research supports and what it doesn't.

How a candidate is scored:

1. Price every leg where you could trade it: sell at the bid, buy at the ask, then commissions and fees.
2. Forecast realized vol to expiry from the underlying's own history (``optarb.forecast``).
3. Build the real-world distribution of the underlying at expiry by filtered historical simulation
   (``optarb.distribution``): fat tails and skew from real history, scaled to today's forecast, drifting
   at the chain's own carry so the equity premium isn't counted as an option edge.
4. Expected P&L, probability of profit, expected shortfall (mean of the worst 5%), max loss, the capital
   the position ties up, and EV per dollar of that capital.
5. A stress test: the same EV if realized vol comes in ``vol_stress`` (default 25%) above the forecast.
   Vol forecasts miss, and they miss high in selloffs, exactly when short premium loses.

A candidate *passes* only if EV is positive at the forecast and still positive under the stress, and
costs eat less than ``max_cost_share`` of the edge before costs. Nothing passing is a normal answer.

The screen holds trades to expiry. Early exercise and assignment on American (physically settled)
options aren't in the payoff, so those legs are flagged instead: deep in-the-money short puts, short
calls ahead of a dividend, and pin risk on anything short at expiry. European index options (SPX, XSP)
are cash settled with no early exercise, which is one reason they are the default choice here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from optarb.arbitrage import BUY, SELL, ScanConfig, _usable, fresh
from optarb.distribution import TerminalDistribution, simulate
from optarb.forecast import forecast_vol
from optarb.greeks import analyze, expiry_inputs
from optarb.models import CONTRACT_MULTIPLIER, ExerciseStyle, OptionQuote, OptionsChain, Right

DEFINED_RISK = ("put_credit_spread", "call_credit_spread", "iron_condor", "iron_butterfly")
OTHER = ("cash_secured_put", "long_straddle")
UNDEFINED_RISK = ("short_straddle", "short_strangle")
STRUCTURES = DEFINED_RISK + OTHER + UNDEFINED_RISK


@dataclass(frozen=True)
class EdgeConfig:
    structures: tuple[str, ...] = DEFINED_RISK
    min_dte: int = 5
    max_dte: int = 60
    short_delta: tuple[float, float] = (0.08, 0.35)  # |delta| range for short strikes of spreads and condors
    max_wing_steps: int = 4  # long leg up to this many listed strikes beyond the short leg
    max_width_pct: float = 0.06  # and never wider than this fraction of spot
    commission_per_contract: float = 0.65
    fee_per_contract: float = 0.0  # exchange and regulatory fees, e.g. index option fees; your broker's schedule
    exercise_fee: float = 0.0  # charged per contract on legs that finish in the money and settle physically
    vol_method: str = "ewma"  # lowest RMSE and bias on S&P 500 1999-2018; see docs/EVIDENCE.md
    vol_stress: float = 0.25
    min_iv_ratio: float = 1.10  # ATM IV / forecast needed before a short-vol trade is considered; 0 turns it off
    min_ev: float = 0.0  # dollars per package
    max_cost_share: float = 0.5
    n_paths: int = 20_000
    seed: int = 0
    drift: str = "carry"
    max_spread_pct: float = 25.0  # per leg, percent of mid
    min_open_interest: int = 0
    min_size: int = 0
    max_quote_age_seconds: float | None = None
    naked_margin_pct: float = 0.15  # broad index; single stocks and ETFs are usually 0.20
    slippage: float = 0.0  # per leg, as a share of the half-spread paid beyond the bid or ask (< 0: inside it)

    def scan_config(self) -> ScanConfig:
        return ScanConfig(
            commission_per_contract=self.commission_per_contract,
            max_spread_pct=self.max_spread_pct,
            min_open_interest=self.min_open_interest,
            min_size=self.min_size,
            max_quote_age_seconds=self.max_quote_age_seconds,
        )


@dataclass(frozen=True)
class StrategyLeg:
    action: str  # BUY or SELL
    right: Right
    strike: float
    expiration: date
    price: float  # executable: ask for BUY, bid for SELL
    mid: float
    quantity: int = 1

    @property
    def sign(self) -> int:
        return 1 if self.action == BUY else -1

    def label(self) -> str:
        return f"{self.action} {self.quantity} {self.right.value}{self.strike:g}@{self.price:.2f}"


@dataclass
class Candidate:
    structure: str
    symbol: str
    asof: datetime
    expiration: date
    trading_days: int
    legs: tuple[StrategyLeg, ...]
    entry: float  # dollars per package at executable prices; positive = credit received
    entry_mid: float
    costs: float  # commissions and fees, dollars per package, entry plus expected exercise fees
    max_loss: float  # dollars, positive; inf for undefined risk
    max_gain: float
    capital: float  # dollars tied up: max loss, strike cash for a cash-secured put, margin estimate if undefined
    ev: float = 0.0
    ev_stressed: float = 0.0
    pop: float = 0.0
    es5: float = 0.0
    atm_iv: float | None = None
    forecast_vol: float | None = None
    short_iv: float | None = None  # mean mid IV of the short legs: what the trade actually sells
    skew_25d: float | None = None  # 25-delta put IV minus 25-delta call IV for the expiry, vol points/100
    flags: tuple[str, ...] = ()
    passes: bool = False
    reasons: tuple[str, ...] = field(default=())

    @property
    def spread_cost(self) -> float:
        """What crossing the bid/ask costs versus trading at mid, dollars per package."""
        return self.entry_mid - self.entry

    @property
    def edge_before_costs(self) -> float:
        return self.ev + self.spread_cost + self.costs

    @property
    def cost_share(self) -> float:
        e = self.edge_before_costs
        return (self.spread_cost + self.costs) / e if e > 0 else math.inf

    @property
    def ev_on_capital(self) -> float:
        return self.ev / self.capital if self.capital > 0 and math.isfinite(self.capital) else 0.0

    @property
    def annualized_ev_on_capital(self) -> float:
        return self.ev_on_capital * 252.0 / max(self.trading_days, 1)

    @property
    def vol_ratio(self) -> float | None:
        if self.atm_iv and self.forecast_vol:
            return self.atm_iv / self.forecast_vol
        return None

    @property
    def short_vol_ratio(self) -> float | None:
        """IV sold at the short strikes over the forecast. Above the ATM ratio on a put spread because of skew;
        the simulated distribution carries the market's own fat left tail, so this is not all edge."""
        if self.short_iv and self.forecast_vol:
            return self.short_iv / self.forecast_vol
        return None

    def describe_legs(self) -> str:
        return "  ".join(leg.label() for leg in self.legs)

    def as_row(self) -> dict:
        return {
            "structure": self.structure,
            "expiry": self.expiration,
            "days": self.trading_days,
            "legs": self.describe_legs(),
            "entry $": round(self.entry, 2),
            "EV $": round(self.ev, 2),
            "EV stressed $": round(self.ev_stressed, 2),
            "P(profit)": round(self.pop, 3),
            "ES 5% $": round(self.es5, 2),
            "max loss $": round(self.max_loss, 2) if math.isfinite(self.max_loss) else math.inf,
            "capital $": round(self.capital, 2),
            "EV/capital ann.": round(self.annualized_ev_on_capital, 4),
            "spread cost $": round(self.spread_cost, 2),
            "fees $": round(self.costs, 2),
            "cost share": round(self.cost_share, 3) if math.isfinite(self.cost_share) else math.inf,
            "ATM IV": None if self.atm_iv is None else round(self.atm_iv, 4),
            "forecast vol": None if self.forecast_vol is None else round(self.forecast_vol, 4),
            "IV/forecast": None if self.vol_ratio is None else round(self.vol_ratio, 3),
            "short IV": None if self.short_iv is None else round(self.short_iv, 4),
            "short IV/forecast": None if self.short_vol_ratio is None else round(self.short_vol_ratio, 3),
            "25d skew": None if self.skew_25d is None else round(self.skew_25d, 4),
            "passes": self.passes,
            "flags": "; ".join(self.flags),
            "why not": "; ".join(self.reasons),
        }


# ---------------------------------------------------------------------------
# payoffs


def leg_value_at_expiry(leg: StrategyLeg, S: np.ndarray) -> np.ndarray:
    """Per-share value to the holder of the position (+ long, - short) at expiry."""
    intrinsic = np.maximum(S - leg.strike, 0.0) if leg.right is Right.CALL else np.maximum(leg.strike - S, 0.0)
    return leg.sign * leg.quantity * intrinsic


def expiry_pnl(legs: tuple[StrategyLeg, ...], entry_cash: float, S: np.ndarray, fees: float) -> np.ndarray:
    """Dollars per package: entry cash (per share) plus expiry value, times the multiplier, less fees."""
    value = sum(leg_value_at_expiry(leg, S) for leg in legs)
    return CONTRACT_MULTIPLIER * (entry_cash + value) - fees


def _payoff_extremes(legs: tuple[StrategyLeg, ...], entry_cash: float, fees: float) -> tuple[float, float]:
    """(max loss, max gain) in dollars; a payoff that keeps falling past the top strike has infinite loss."""
    strikes = sorted({leg.strike for leg in legs})
    top = strikes[-1]
    grid = np.array([0.0, *strikes, top * 2.0])
    pnl = expiry_pnl(legs, entry_cash, grid, fees)
    slope_right = sum(leg.sign * leg.quantity for leg in legs if leg.right is Right.CALL)
    max_loss = -float(pnl.min())
    max_gain = float(pnl.max())
    if slope_right < 0:
        max_loss = math.inf
    if slope_right > 0:
        max_gain = math.inf
    return max(max_loss, 0.0), max_gain


# ---------------------------------------------------------------------------
# building candidates


def trading_days_between(start: date, end: date) -> int:
    """Trading days after ``start`` up to and including ``end`` (weekends excluded, holidays not)."""
    return max(int(np.busday_count(start + timedelta(days=1), end + timedelta(days=1))), 1)


def fill_price(q: OptionQuote, action: str, slippage: float = 0.0) -> float:
    """Executable price per share: the ask to buy and the bid to sell, moved by ``slippage`` times the
    half-spread against you (or toward the mid when negative). A sale never fills below zero."""
    half = (q.ask - q.bid) / 2
    if action == BUY:
        return q.ask + slippage * half
    return max(q.bid - slippage * half, 0.0)


def _leg(q: OptionQuote, action: str, slippage: float = 0.0) -> StrategyLeg:
    return StrategyLeg(action, q.right, q.strike, q.expiration, fill_price(q, action, slippage), q.mid)


def _atm_iv(iv: pd.DataFrame, forward: float) -> float | None:
    if iv.empty or iv["iv"].isna().all():
        return None
    k = iv.loc[(iv["strike"] - forward).abs().idxmin(), "strike"]
    vals = iv.loc[(iv["strike"] == k) & iv["iv"].notna(), "iv"]
    return float(vals.mean()) if len(vals) else None


def skew_25d(iv: pd.DataFrame) -> float | None:
    """25-delta risk reversal for one expiry: put IV minus call IV, each interpolated to |delta| 0.25 from
    out-of-the-money quotes. None when either wing has no quotes on both sides of 0.25."""

    def at_25(right: str) -> float | None:
        side = iv[(iv["right"] == right) & iv["iv"].notna() & iv["delta"].notna()]
        d = side["delta"].abs().to_numpy(dtype=float)
        v = side["iv"].to_numpy(dtype=float)
        if len(d) < 2 or d.min() > 0.25 or d.max() < 0.25:
            return None
        order = np.argsort(d)
        return float(np.interp(0.25, d[order], v[order]))

    if iv.empty or "delta" not in iv:
        return None
    p, c = at_25(Right.PUT.value), at_25(Right.CALL.value)
    return None if p is None or c is None else p - c


def _width_ok(spot: float, a: float, b: float, cfg: EdgeConfig) -> bool:
    return 0 < abs(a - b) <= cfg.max_width_pct * spot


def _verticals(
    side: list[OptionQuote], deltas: dict, right: Right, spot: float, cfg: EdgeConfig, scfg: ScanConfig
) -> list[tuple[OptionQuote, OptionQuote]]:
    """(short, long) credit verticals with the short strike out of the money in the delta band."""
    lo, hi = cfg.short_delta
    out = []
    strikes = [q.strike for q in side]
    for i, short in enumerate(side):
        d = deltas.get((short.right, short.strike))
        if d is None or not (lo <= abs(d) <= hi) or not _usable(short, SELL, scfg):
            continue
        rng = (
            range(i - 1, max(i - 1 - cfg.max_wing_steps, -1), -1)
            if right is Right.PUT
            else range(i + 1, min(i + 1 + cfg.max_wing_steps, len(side)))
        )
        for j in rng:
            long = side[j]
            if not _width_ok(spot, strikes[i], strikes[j], cfg) or not _usable(long, BUY, scfg):
                continue
            out.append((short, long))
    return out


def build_candidates(chain: OptionsChain, cfg: EdgeConfig, iv_table: pd.DataFrame | None = None) -> list[Candidate]:
    """Every candidate structure on the chain within the config's expiry, delta and width limits (unscored)."""

    def leg(q: OptionQuote, action: str) -> StrategyLeg:
        return _leg(q, action, cfg.slippage)

    scfg = cfg.scan_config()
    chain = fresh(chain, scfg)
    spot = chain.underlying.mid
    iv_table = analyze(chain, spread_iv=False) if iv_table is None else iv_table
    inputs = expiry_inputs(chain)
    fees_per_leg = cfg.commission_per_contract + cfg.fee_per_contract
    out: list[Candidate] = []
    for exp in chain.expirations:
        dte = (exp - chain.asof.date()).days
        if dte < cfg.min_dte or dte > cfg.max_dte or exp not in inputs:
            continue
        days = trading_days_between(chain.asof.date(), exp)
        sub = iv_table[iv_table["expiration"] == exp] if not iv_table.empty else iv_table
        deltas = {
            (Right(r), float(k)): float(d)
            for r, k, d in zip(sub.get("right", []), sub.get("strike", []), sub.get("delta", []), strict=False)
            if d is not None and not (isinstance(d, float) and math.isnan(d))
        }
        fwd = inputs[exp].forward
        atm = _atm_iv(sub, fwd)
        otm = (
            sub[
                ((sub["right"] == Right.PUT.value) & (sub["strike"] <= fwd))
                | ((sub["right"] == Right.CALL.value) & (sub["strike"] >= fwd))
            ]
            if not sub.empty
            else sub
        )
        rr = skew_25d(otm)
        iv_at = {(Right(r), float(k)): float(v) for r, k, v in zip(sub.get("right", []), sub.get("strike", []),
                                                                    sub.get("iv", []), strict=False)
                 if v is not None and not (isinstance(v, float) and math.isnan(v))}  # fmt: skip
        puts = chain.side(exp, Right.PUT)
        calls = chain.side(exp, Right.CALL)
        put_v = _verticals(puts, deltas, Right.PUT, spot, cfg, scfg)
        call_v = _verticals(calls, deltas, Right.CALL, spot, cfg, scfg)

        def add(structure: str, legs: tuple[StrategyLeg, ...], capital: float | None = None) -> None:
            entry_ps = -sum(leg.sign * leg.quantity * leg.price for leg in legs)
            entry_mid_ps = -sum(leg.sign * leg.quantity * leg.mid for leg in legs)
            fees = fees_per_leg * sum(leg.quantity for leg in legs)
            max_loss, max_gain = _payoff_extremes(legs, entry_ps, fees)
            if capital is None:
                capital = max_loss
            shorts = [iv_at.get((leg.right, leg.strike)) for leg in legs if leg.action == SELL]  # noqa: B023
            shorts = [v for v in shorts if v is not None]
            out.append(
                Candidate(
                    structure,
                    chain.symbol,
                    chain.asof,
                    exp,  # noqa: B023 - add() is only called inside this iteration
                    days,  # noqa: B023
                    legs,
                    CONTRACT_MULTIPLIER * entry_ps,
                    CONTRACT_MULTIPLIER * entry_mid_ps,
                    fees,
                    max_loss,
                    max_gain,
                    capital,
                    atm_iv=atm,  # noqa: B023
                    short_iv=float(np.mean(shorts)) if shorts else None,
                    skew_25d=rr,  # noqa: B023
                )
            )

        if "put_credit_spread" in cfg.structures:
            for s, lg in put_v:
                add("put_credit_spread", (leg(s, SELL), leg(lg, BUY)))
        if "call_credit_spread" in cfg.structures:
            for s, lg in call_v:
                add("call_credit_spread", (leg(s, SELL), leg(lg, BUY)))
        if "iron_condor" in cfg.structures:
            for ps, pl in put_v:
                for cs, cl in call_v:
                    dp, dc = deltas.get((Right.PUT, ps.strike)), deltas.get((Right.CALL, cs.strike))
                    if dp is None or dc is None or abs(abs(dp) - abs(dc)) > 0.05:
                        continue
                    if abs((ps.strike - pl.strike) - (cl.strike - cs.strike)) > 1e-9:
                        continue
                    add("iron_condor", (leg(ps, SELL), leg(pl, BUY), leg(cs, SELL), leg(cl, BUY)))
        atm_put = min(puts, key=lambda q: abs(q.strike - fwd)) if puts else None
        atm_call = next((c for c in calls if atm_put is not None and c.strike == atm_put.strike), None)
        have_atm = atm_put is not None and atm_call is not None
        if "iron_butterfly" in cfg.structures and have_atm:
            k = atm_put.strike
            if _usable(atm_put, SELL, scfg) and _usable(atm_call, SELL, scfg):
                for wing in [p for p in puts if p.strike < k][-cfg.max_wing_steps :]:
                    c_wing = next((c for c in calls if abs((c.strike - k) - (k - wing.strike)) < 1e-9), None)
                    if c_wing is None or not _width_ok(spot, k, wing.strike, cfg):
                        continue
                    if _usable(wing, BUY, scfg) and _usable(c_wing, BUY, scfg):
                        add(
                            "iron_butterfly",
                            (leg(atm_put, SELL), leg(wing, BUY), leg(atm_call, SELL), leg(c_wing, BUY)),
                        )
        if "cash_secured_put" in cfg.structures:
            lo, hi = cfg.short_delta
            for p in puts:
                d = deltas.get((Right.PUT, p.strike))
                if d is not None and lo <= abs(d) <= hi and _usable(p, SELL, scfg):
                    add("cash_secured_put", (leg(p, SELL),), capital=CONTRACT_MULTIPLIER * p.strike - 100 * p.bid)
        long_ok = have_atm and _usable(atm_put, BUY, scfg) and _usable(atm_call, BUY, scfg)
        if long_ok and "long_straddle" in cfg.structures:
            add("long_straddle", (leg(atm_call, BUY), leg(atm_put, BUY)))
        naked = cfg.naked_margin_pct * spot * CONTRACT_MULTIPLIER
        short_ok = have_atm and _usable(atm_put, SELL, scfg) and _usable(atm_call, SELL, scfg)
        if short_ok and "short_straddle" in cfg.structures:
            add("short_straddle", (leg(atm_call, SELL), leg(atm_put, SELL)), capital=naked)
        if "short_strangle" in cfg.structures:
            for ps, _ in put_v:
                for cs, _ in call_v:
                    dp, dc = deltas.get((Right.PUT, ps.strike)), deltas.get((Right.CALL, cs.strike))
                    if dp is not None and dc is not None and abs(abs(dp) - abs(dc)) <= 0.05:
                        add("short_strangle", (leg(ps, SELL), leg(cs, SELL)), capital=naked)
    # de-duplicate (the strangle loop sees each short pair once per wing)
    seen, unique = set(), []
    for c in out:
        key = (c.structure, c.expiration, tuple((leg.action, leg.right, leg.strike) for leg in c.legs))
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


# ---------------------------------------------------------------------------
# scoring


def _assignment_flags(c: Candidate, chain: OptionsChain, rate: float) -> tuple[str, ...]:
    if chain.exercise_style is ExerciseStyle.EUROPEAN:
        return ()
    S = chain.underlying.mid
    T = chain.year_fraction(c.expiration)
    flags = []
    for leg in c.legs:
        if leg.action != SELL:
            continue
        intrinsic = max(leg.strike - S, 0.0) if leg.right is Right.PUT else max(S - leg.strike, 0.0)
        extrinsic = leg.mid - intrinsic
        if leg.right is Right.PUT and intrinsic > 0 and extrinsic < leg.strike * (1 - math.exp(-rate * T)):
            flags.append(f"short put {leg.strike:g} deep in the money: early assignment likely")
        if leg.right is Right.CALL and chain.underlying.dividend_yield > 0:
            flags.append(f"short call {leg.strike:g}: check ex-dividend dates; assignment risk before a dividend")
    if any(leg.action == SELL for leg in c.legs):
        flags.append("physically settled: close before expiry to avoid pin and assignment risk")
    return tuple(flags)


def score(
    candidates: list[Candidate],
    chain: OptionsChain,
    history: pd.DataFrame,
    cfg: EdgeConfig,
) -> list[Candidate]:
    """Fill in EV, stress EV, P(profit), ES and pass/fail. ``history`` must end on or before the chain date."""
    last = pd.Timestamp(history.index[-1])
    if last.date() > chain.asof.date():
        raise ValueError("history runs past the snapshot date; slice it to avoid look-ahead")
    spot = chain.underlying.mid
    inputs = expiry_inputs(chain)
    dists: dict[date, tuple[TerminalDistribution, TerminalDistribution, float]] = {}
    for c in candidates:
        if c.expiration not in dists:
            inp = inputs[c.expiration]
            fv = forecast_vol(history, c.trading_days, cfg.vol_method)
            kw = dict(n_paths=cfg.n_paths, seed=cfg.seed, drift=cfg.drift, carry=inp.rate - inp.carry_yield)
            base = simulate(history, spot, c.trading_days, fv, **kw)
            stressed = simulate(history, spot, c.trading_days, fv * (1 + cfg.vol_stress), **kw)
            dists[c.expiration] = (base, stressed, fv)
        base, stressed, fv = dists[c.expiration]
        entry_ps = c.entry / CONTRACT_MULTIPLIER
        entry_fees = (cfg.commission_per_contract + cfg.fee_per_contract) * sum(leg.quantity for leg in c.legs)
        american = chain.exercise_style is ExerciseStyle.AMERICAN

        def pnl(S: np.ndarray, c=c, entry_ps=entry_ps, entry_fees=entry_fees, american=american) -> np.ndarray:
            p = expiry_pnl(c.legs, entry_ps, S, entry_fees)
            if american and cfg.exercise_fee:
                itm = sum(
                    ((leg.strike < S) if leg.right is Right.CALL else (leg.strike > S)) * leg.quantity for leg in c.legs
                )
                p = p - cfg.exercise_fee * itm
            return p

        p = pnl(base.samples)
        c.ev = float(p.mean())
        c.ev_stressed = float(pnl(stressed.samples).mean())
        c.pop = float((p > 0).mean())
        worst = np.sort(p)[: max(int(0.05 * len(p)), 1)]
        c.es5 = float(worst.mean())
        c.forecast_vol = fv
        c.flags = _assignment_flags(c, chain, inputs[c.expiration].rate)
        reasons = []
        if c.ev <= cfg.min_ev:
            reasons.append("EV not above minimum")
        if c.ev_stressed <= 0:
            reasons.append(f"EV negative if realized vol is {cfg.vol_stress:.0%} above forecast")
        if c.cost_share > cfg.max_cost_share:
            reasons.append("costs take too much of the edge")
        if not math.isfinite(c.max_loss):
            reasons.append("undefined risk")
        short_vol = c.structure != "long_straddle"
        if short_vol and cfg.min_iv_ratio and (c.vol_ratio is None or c.vol_ratio < cfg.min_iv_ratio):
            reasons.append(f"ATM IV under {cfg.min_iv_ratio:.2f}x the vol forecast")
        c.reasons = tuple(reasons)
        c.passes = not reasons
    return candidates


def screen(chain: OptionsChain, history: pd.DataFrame, cfg: EdgeConfig | None = None) -> list[Candidate]:
    """Build, score and rank. Passing candidates first, by annualized EV per dollar of capital."""
    cfg = cfg or EdgeConfig()
    cands = score(build_candidates(chain, cfg), chain, history, cfg)
    return sorted(cands, key=lambda c: (not c.passes, -c.annualized_ev_on_capital))


def to_frame(candidates: list[Candidate]) -> pd.DataFrame:
    return pd.DataFrame([c.as_row() for c in candidates])


def expiry_summary(candidates: list[Candidate]) -> pd.DataFrame:
    """Per expiry: ATM IV against the forecast, and how many candidates passed."""
    rows = {}
    for c in candidates:
        r = rows.setdefault(
            c.expiration,
            {
                "expiry": c.expiration,
                "days": c.trading_days,
                "ATM IV": c.atm_iv,
                "forecast vol": c.forecast_vol,
                "25d skew": c.skew_25d,
                "candidates": 0,
                "passing": 0,
            },
        )
        r["candidates"] += 1
        r["passing"] += int(c.passes)
    df = pd.DataFrame(list(rows.values()))
    if not df.empty:
        df["IV/forecast"] = df["ATM IV"] / df["forecast vol"]
        df = df.sort_values("expiry", ignore_index=True)
    return df
