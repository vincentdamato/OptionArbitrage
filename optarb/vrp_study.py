"""What volatility premium does an index short-vol trade need to pay its costs? A study on real index prices.

The volatility risk premium itself (implied minus realized) can't be measured without implied vols, and
no historical option data ships with this repo. What *can* be measured on real prices alone is the other
half of the trade: how the realized path behaves against a forecast made at the time, and therefore how
rich implied vol has to be, relative to that forecast, for a short-vol trade to break even after costs.
Then the question for live data becomes one number per trade: is ATM IV above that hurdle?

Two parts, both walk-forward (each forecast uses only prices before its date):

1. **Forecast quality.** 21-trading-day vol forecasts (trailing, EWMA, HAR) against what was then
   realized: bias, RMSE, and how often realized vol came in more than 25% above the forecast (the
   screener's default stress).
2. **Break-even multiple for a short ATM straddle.** Each month, sell a 21-trading-day ATM straddle priced
   at an IV of ``m`` times a vol forecast (EWMA and HAR, separately), pay a half-spread on each leg and
   per-contract fees, hold to expiry, settle at intrinsic. The break-even ``m*`` is where the average P&L
   is zero. ATM is used because its price barely depends on the skew, which can't be known without option
   data; a straddle is delta-neutral at entry, so the result is about volatility, not about being long the
   market.

Results depend on the cost assumptions, which are inputs, not facts; the report states them. Entries run on
several monthly start offsets so the result doesn't hang on one calendar alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from optarb.forecast import TRADING_DAYS, forecast_vol, log_returns
from optarb.pricing import bsm_price

HORIZON = 21


@dataclass(frozen=True)
class StudyConfig:
    horizon: int = HORIZON
    warmup: int = 504  # two years before the first forecast
    forecast_every: int = 5  # forecast-quality grid; straddle entry dates are always forecast too
    half_spread_pct: float = 0.005  # per leg, as a fraction of that leg's price
    fees_per_contract: float = 1.25  # commission plus exchange fees, dollars, per leg
    multiplier: float = 100.0
    multiples: tuple[float, ...] = tuple(np.round(np.arange(0.80, 1.81, 0.05), 2))
    offsets: tuple[int, ...] = (0, 5, 10, 15)
    stress: float = 0.25
    yearly_multiple: float = 1.20
    forecasters: tuple[str, ...] = ("ewma", "har")  # the first one drives the curve and the yearly table
    source: str = "unknown"
    spot_scale: float = 1.0  # e.g. 0.1 to size the straddle like XSP from SPX levels


@dataclass
class StudyResult:
    config: StudyConfig
    forecasts: pd.DataFrame
    forecast_stats: pd.DataFrame
    straddles: pd.DataFrame  # one row per entry and multiple
    breakeven: pd.DataFrame  # one row per offset
    yearly: pd.DataFrame
    period: tuple[str, str] = field(default=("", ""))


def forecast_table(history: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    close = history["close"]
    r = log_returns(close)
    rows = []
    idx = history.index
    last = len(idx) - cfg.horizon
    wanted = set(range(cfg.warmup, last, cfg.forecast_every))
    for off in cfg.offsets:
        wanted |= set(range(cfg.warmup + off, last, cfg.horizon))
    for i in sorted(wanted):
        past = history.iloc[: i + 1]  # through the close of day i; the trade starts at that close
        fut = r.iloc[i : i + cfg.horizon]  # returns i+1 .. i+h (r is indexed by the later day)
        realized = math.sqrt(float((fut**2).sum()) / cfg.horizon * TRADING_DAYS)
        row = {"date": idx[i], "realized": realized}
        for m in ("trailing", "ewma", "har"):
            row[m] = forecast_vol(past, cfg.horizon, m)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def forecast_stats(fc: pd.DataFrame, stress: float) -> pd.DataFrame:
    out = []
    for m in ("trailing", "ewma", "har"):
        err = fc[m] - fc["realized"]
        qlike = (fc["realized"] ** 2 / fc[m] ** 2 - np.log(fc["realized"] ** 2 / fc[m] ** 2) - 1).mean()
        out.append(
            {
                "forecast": m,
                "bias (vol pts)": 100 * err.mean(),
                "RMSE (vol pts)": 100 * math.sqrt((err**2).mean()),
                "QLIKE": qlike,
                "corr": fc[m].corr(fc["realized"]),
                "realized / forecast, median": float((fc["realized"] / fc[m]).median()),
                f"share realized > {1 + stress:.2f}x forecast": float((fc["realized"] > (1 + stress) * fc[m]).mean()),
            }
        )
    return pd.DataFrame(out)


def straddle_trades(history: pd.DataFrame, fc: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """Short ATM straddle P&L per entry and IV multiple, in dollars per straddle and in units of premium."""
    close = history["close"]
    pos = {d: i for i, d in enumerate(history.index)}
    rows = []
    T = cfg.horizon / TRADING_DAYS
    for method in cfg.forecasters:
        rows += _straddles_for(history, fc, cfg, method, close, pos, T)
    return pd.DataFrame(rows)


def _straddles_for(history, fc, cfg, method, close, pos, T) -> list[dict]:
    rows = []
    for offset in cfg.offsets:
        dates = [
            d for d in fc.index if pos[d] >= cfg.warmup + offset and (pos[d] - cfg.warmup - offset) % cfg.horizon == 0
        ]
        for d in dates:
            i = pos[d]
            S0 = float(close.iloc[i]) * cfg.spot_scale
            ST = float(close.iloc[i + cfg.horizon]) * cfg.spot_scale
            f = float(fc.loc[d, method])
            for m in cfg.multiples:
                iv = m * f
                call = bsm_price(S0, S0, T, 0.0, iv, "C")
                put = bsm_price(S0, S0, T, 0.0, iv, "P")
                prem = call + put
                received = prem - cfg.half_spread_pct * prem
                payoff = abs(ST - S0)
                pnl = cfg.multiplier * (received - payoff) - 2 * cfg.fees_per_contract
                rows.append(
                    {
                        "forecaster": method,
                        "offset": offset,
                        "date": d,
                        "year": d.year,
                        "multiple": float(m),
                        "forecast": f,
                        "move": abs(math.log(ST / S0)),
                        "premium $": cfg.multiplier * prem,
                        "pnl $": pnl,
                        "pnl / premium": pnl / (cfg.multiplier * prem),
                    }
                )
    return rows


def _breakeven(sub: pd.DataFrame) -> float:
    g = sub.groupby("multiple")["pnl / premium"].mean()
    xs, ys = g.index.to_numpy(), g.to_numpy()
    for k in range(1, len(xs)):
        if ys[k - 1] < 0 <= ys[k]:
            return float(xs[k - 1] + (0 - ys[k - 1]) * (xs[k] - xs[k - 1]) / (ys[k] - ys[k - 1]))
    return math.nan if ys[0] < 0 else float(xs[0])


def breakeven_table(st: pd.DataFrame) -> pd.DataFrame:
    """Break-even multiple per start offset (rows) and forecaster (columns)."""
    out = {}
    for method, by_m in st.groupby("forecaster", sort=False):
        col = {str(off): _breakeven(sub) for off, sub in by_m.groupby("offset")}
        col["all"] = _breakeven(by_m)
        out[f"vs {method}"] = col
    df = pd.DataFrame(out)
    df.insert(0, "offset (days)", df.index)
    first = st[st["forecaster"] == st["forecaster"].iloc[0]]
    counts = first.drop_duplicates(["offset", "date"]).groupby("offset").size()
    df.insert(1, "entries", [int(counts.get(int(o), 0)) if o != "all" else int(counts.sum()) for o in df.index])
    return df.reset_index(drop=True)


def yearly_table(st: pd.DataFrame, multiple: float) -> pd.DataFrame:
    sub = st[np.isclose(st["multiple"], multiple)]
    g = sub.groupby("year")
    return pd.DataFrame(
        {
            "entries": g.size(),
            "mean P&L / premium": g["pnl / premium"].mean(),
            "worst P&L / premium": g["pnl / premium"].min(),
            "share losing": g["pnl / premium"].apply(lambda s: float((s < 0).mean())),
        }
    ).reset_index()


def run(history: pd.DataFrame, cfg: StudyConfig | None = None) -> StudyResult:
    cfg = cfg or StudyConfig()
    fc = forecast_table(history, cfg)
    st = straddle_trades(history, fc, cfg)
    return StudyResult(
        cfg,
        fc,
        forecast_stats(fc, cfg.stress),
        st,
        breakeven_table(st),
        yearly_table(st[st["forecaster"] == cfg.forecasters[0]], cfg.yearly_multiple),
        (f"{history.index[0]:%Y-%m-%d}", f"{history.index[-1]:%Y-%m-%d}"),
    )


def _md(df: pd.DataFrame, fmt: str = "{:,.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    ints = {c for c in cols if pd.api.types.is_integer_dtype(df[c])}
    for row in df.itertuples(index=False):
        cells = [
            str(v)
            if c in ints
            else f"{v:%Y-%m-%d}"
            if isinstance(v, pd.Timestamp)
            else fmt.format(v)
            if isinstance(v, float) and math.isfinite(v)
            else str(v)
            for c, v in zip(cols, row, strict=True)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(result: StudyResult, out_dir: str | Path) -> Path:
    cfg = result.config
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.forecasts.to_csv(out / "forecasts.csv")
    result.straddles.to_csv(out / "straddles.csv", index=False)
    st = result.straddles[result.straddles["forecaster"] == cfg.forecasters[0]]
    curve = st.groupby("multiple")["pnl / premium"].agg(["mean", "median", "min"]).reset_index()
    curve["share losing"] = st.groupby("multiple")["pnl / premium"].apply(lambda s: float((s < 0).mean())).values
    worst = st[np.isclose(st["multiple"], cfg.yearly_multiple)].nsmallest(5, "pnl / premium")[
        ["date", "forecast", "move", "pnl / premium"]
    ]
    text = f"""# Short-vol break-even study: {cfg.source}

Period {result.period[0]} to {result.period[1]}. Horizon {cfg.horizon} trading days. Every forecast uses only
prices up to its own date.

Cost assumptions (inputs, not measurements): half-spread {cfg.half_spread_pct:.2%} of each leg's price,
${cfg.fees_per_contract:.2f} per contract per leg in commissions and fees, no closing cost (held to expiry,
cash settled), zero rate and dividend in the option price.

## 1. How good are the vol forecasts?

{_md(result.forecast_stats)}

Bias is forecast minus realized, in vol points. QLIKE is the standard loss for variance forecasts (lower is
better). The last column is how often realized vol beat the screener's default stress.

## 2. How rich does implied vol need to be?

Short ATM straddle, IV set to a multiple of each forecast. Break-even multiple per start offset and forecaster:

{_md(result.breakeven)}

P&L per unit of premium received, all entries, IV as a multiple of the {cfg.forecasters[0].upper()} forecast:

{_md(curve)}

## 3. The bad years, at {cfg.yearly_multiple:.2f}x the {cfg.forecasters[0].upper()} forecast

{_md(result.yearly)}

Worst five entries at {cfg.yearly_multiple:.2f}x (forecast is annualized vol; move is |log(S_T / S_0)| over the
{cfg.horizon} days):

{_md(worst.reset_index(drop=True))}

## Reading this

The break-even multiple is the ATM IV, divided by the forecast, that a short straddle needed just to pay
the realized path and the assumed costs over this sample. It says nothing about whether implied vol was
actually that high. That needs option data: record chains with `optarb record` and compare each expiry's
`IV/forecast` from `optarb edge` against this hurdle.

The ATM straddle is the cleanest case because skew barely moves its price. Out-of-the-money structures
(put spreads, condors) depend on the skew, which this study can't see.
"""
    path = out / "report.md"
    path.write_text(text)
    return path
