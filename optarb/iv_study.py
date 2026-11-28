"""The real-IV study: does selling index vol pay when the market's implied vol is high against the forecast?

``vrp-study`` asked how rich IV *would have to be* for short vol to pay, using price history alone. This
study asks the question the screener's gate depends on, using the option prices themselves: on each day
with a snapshot it

1. picks the expiry nearest ``target_dte`` calendar days,
2. reads at-the-money implied vol from the mid prices, and the 25-delta skew,
3. forecasts vol to that expiry from the price history *before* that day,
4. sells the at-the-money straddle at the bids, pays commissions, and settles it at intrinsic on the
   expiry date's close from the history.

It then groups the trades by IV / forecast. If the screener's gate (1.10 by default) is worth anything, the
straddles sold above it should earn more per dollar of premium than those sold below it, and the realized
over implied ratio should sit below 1 more often. A straddle is used, not the screener's spreads, because
it is the cleanest single read of the vol premium and needs no choice of wings.

Daily entries with month-long holds overlap, so neighbouring trades share most of their path. The t-stat
reported is on a thinned set with one trade per holding period, which is the honest count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from optarb.forecast import TRADING_DAYS, forecast_vol, log_returns
from optarb.greeks import analyze, expiry_inputs
from optarb.history import before
from optarb.models import ExerciseStyle, OptionsChain
from optarb.strategies import _atm_iv, skew_25d
from optarb.tradingcal import NEW_YORK

BUCKETS = (0.0, 0.9, 1.0, 1.1, 1.25, np.inf)


@dataclass(frozen=True)
class IVStudyConfig:
    target_dte: int = 30
    min_dte: int = 20
    max_dte: int = 45
    vol_method: str = "ewma"
    commission: float = 0.65  # dollars per contract per leg, charged on entry only (held to expiry)
    gate: float = 1.10
    min_history_days: int = 300


def _trade(chain: OptionsChain, history: pd.DataFrame, cfg: IVStudyConfig) -> dict | None:
    day = chain.asof.astimezone(NEW_YORK).date()
    exps = [(e, (e - day).days) for e in chain.expirations if cfg.min_dte <= (e - day).days <= cfg.max_dte]
    if not exps:
        return None
    exp, dte = min(exps, key=lambda x: abs(x[1] - cfg.target_dte))
    inputs = expiry_inputs(chain)
    if exp not in inputs:
        return None
    fwd = inputs[exp].forward
    sub = chain.replace_quotes([q for q in chain.quotes if q.expiration == exp])
    iv = analyze(sub, spread_iv=False)
    atm = _atm_iv(iv, fwd)
    if atm is None:
        return None
    otm = iv[((iv["right"] == "P") & (iv["strike"] <= fwd)) | ((iv["right"] == "C") & (iv["strike"] >= fwd))]
    pairs = [(c, p) for c, p in chain.pairs(exp) if c.bid > 0 and p.bid > 0]
    if not pairs:
        return None
    call, put = min(pairs, key=lambda cp: abs(cp[0].strike - fwd))
    past = before(history, chain.asof)
    if len(past) < cfg.min_history_days:
        return None
    closes = history["close"]
    on_or_before = closes.loc[: pd.Timestamp(exp)]
    if on_or_before.empty or on_or_before.index[-1].date() <= day:
        return None  # expiry not reached in the history yet
    settle_day = on_or_before.index[-1]
    if (pd.Timestamp(exp) - settle_day).days > 4:
        return None  # history has a gap at expiry
    S_T = float(on_or_before.iloc[-1])
    horizon = max(int(np.busday_count(day, exp)), 1)
    fc = forecast_vol(past, horizon, cfg.vol_method)
    r = log_returns(closes.loc[pd.Timestamp(day) : settle_day])
    realized = float(np.sqrt((r**2).sum() / max(len(r), 1) * TRADING_DAYS)) if len(r) else math.nan
    K = call.strike
    credit = call.bid + put.bid
    fees = 2 * cfg.commission / 100.0
    pnl = credit - abs(S_T - K) - fees
    return {
        "date": day,
        "expiry": exp,
        "dte": dte,
        "spot": chain.underlying.mid,
        "forward": fwd,
        "strike": K,
        "atm_iv": atm,
        "forecast": fc,
        "iv_over_forecast": atm / fc if fc > 0 else math.nan,
        "realized": realized,
        "realized_over_iv": realized / atm if atm > 0 else math.nan,
        "skew_25d": skew_25d(otm),
        "credit": credit,
        "settle": S_T,
        "pnl": pnl,
        "pnl_over_credit": pnl / credit if credit > 0 else math.nan,
        "spread_paid": (call.ask - call.bid + put.ask - put.bid) / 2,
    }


def trades(chains: list[OptionsChain], history: pd.DataFrame, cfg: IVStudyConfig | None = None) -> pd.DataFrame:
    cfg = cfg or IVStudyConfig()
    rows = []
    for c in sorted(chains, key=lambda c: c.asof):
        if c.exercise_style is not ExerciseStyle.EUROPEAN:  # early exercise would break the settle
            continue
        row = _trade(c, history, cfg)
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def thinned(df: pd.DataFrame) -> pd.DataFrame:
    """One trade per holding period: the next entry only after the previous one has expired."""
    keep, free = [], None
    for i, r in df.sort_values("date").iterrows():
        if free is None or r["date"] >= free:
            keep.append(i)
            free = r["expiry"]
    return df.loc[keep]


def _tstat(x: pd.Series) -> float | None:
    x = x.dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return None
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    labels = [f"{a:g}-{b:g}" if np.isfinite(b) else f">{a:g}" for a, b in zip(BUCKETS[:-1], BUCKETS[1:], strict=True)]
    cut = pd.cut(df["iv_over_forecast"], BUCKETS, labels=labels, right=False)
    g = df.groupby(cut, observed=False)
    out = pd.DataFrame(
        {
            "trades": g.size(),
            "mean IV/forecast": g["iv_over_forecast"].mean(),
            "realized/IV": g["realized_over_iv"].mean(),
            "win rate": g["pnl"].apply(lambda s: (s > 0).mean() if len(s) else np.nan),
            "P&L / credit": g["pnl_over_credit"].mean(),
            "worst P&L / credit": g["pnl_over_credit"].min(),
        }
    )
    out.index.name = "IV / forecast"
    return out.reset_index()


def gate_table(df: pd.DataFrame, gate: float) -> pd.DataFrame:
    rows = []
    for name, sub in (("all", df), (f"IV/forecast >= {gate:g}", df[df["iv_over_forecast"] >= gate]),
                      (f"IV/forecast < {gate:g}", df[df["iv_over_forecast"] < gate])):  # fmt: skip
        th = thinned(sub) if len(sub) else sub
        rows.append(
            {
                "set": name,
                "trades": len(sub),
                "non-overlapping": len(th),
                "mean P&L / credit": sub["pnl_over_credit"].mean() if len(sub) else np.nan,
                "t-stat (non-overlapping)": _tstat(th["pnl_over_credit"]) if len(th) else None,
                "mean IV - realized": (sub["atm_iv"] - sub["realized"]).mean() if len(sub) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        if isinstance(v, (int, np.integer)):
            return f"{int(v):,}"
        if isinstance(v, (float, np.floating)):
            return f"{v:,.3f}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(df: pd.DataFrame, out_dir: str | Path, cfg: IVStudyConfig | None = None, source: str = "") -> Path:
    cfg = cfg or IVStudyConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "straddles.csv", index=False)
    lines = ["# Real-IV study: ATM straddles sold at the bid, held to expiry", ""]
    if "synthetic" in source:
        lines += ["**Synthetic data.** This checks the machinery against a known answer; it is not evidence.", ""]
    if df.empty:
        lines.append("No trades: the snapshots need expiries reached in the price history and 300 days before.")
    else:
        lines += [
            f"Source: {source or 'unknown'}. {len(df)} trades from {df['date'].min()} to {df['date'].max()}, "
            f"expiries near {cfg.target_dte} days, forecast {cfg.vol_method}, commissions ${cfg.commission:.2f} "
            "per contract per leg.",
            "",
            "## By IV / forecast",
            "",
            _md(bucket_table(df)),
            "",
            f"## Does the {cfg.gate:g} gate separate winners?",
            "",
            _md(gate_table(df, cfg.gate)),
            "",
            "P&L / credit is per dollar of premium taken in; a straddle's worst case is several times the credit. "
            "Realized/IV below 1 means the market's implied vol was above what followed. The t-stat counts only "
            "non-overlapping trades.",
            "",
            f"Median 25-delta skew: {df['skew_25d'].median():.3f} (put IV minus call IV).",
        ]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
