"""The history test on free public data: Cboe's VIX family and strategy indexes, plus S&P 500 closes.

Without paid option chains there is no bid and ask per strike, but there are two free, long records of
what SPX options were priced at:

* **VIX** (from 1990) is the market's 30-day implied vol for the S&P 500, computed by Cboe from SPX
  option quotes. It is a variance-swap rate, not at-the-money vol: it includes the put skew, so it sits a
  little above ATM implied vol most days. The study can scale it with ``atm_ratio`` to bracket that.
* **Cboe's strategy benchmark indexes** (PUT, BXM, CNDR, BFLY and others, where Cboe publishes
  the daily file) are the returns of rule-based SPX option strategies priced from real SPX options.

This module downloads those files (no account, no key), lines them up with S&P 500 closes, and asks the
screener's question: when 30-day implied vol was high against an EWMA forecast made the day before, did
selling it pay, and what happened in 2008, 2011, 2015, 2018, 2020 and 2022?

What it can and can't tell (also written into every report):

* It can test the IV-vs-forecast gate over 35 years and every crash since 1990, on the market's own
  implied vol, and show real short-put and condor index drawdowns.
* It can't price the screener's actual trades: no strike-by-strike bid and ask, so no spread costs except
  an assumed percentage, no skew at the short strike, no choice of wings, no early exits. The straddle
  P&L here is a proxy priced at VIX (or a fraction of it), and the index returns are Cboe's, built with
  Cboe's own roll rules and prices, not what a retail order would have filled at.
"""

from __future__ import annotations

import io
import math
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from optarb.forecast import TRADING_DAYS, ewma_variance, log_returns
from optarb.iv_study import _md, _tstat, bucket_table, gate_table, thinned

CBOE = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# name -> URLs to try in order. Only public files that need no account or key.
SOURCES: dict[str, tuple[str, ...]] = {
    "VIX": (CBOE.format("VIX"), FRED.format("VIXCLS")),
    "VIX9D": (CBOE.format("VIX9D"),),
    "VIX3M": (CBOE.format("VIX3M"), FRED.format("VXVCLS")),
    "VVIX": (CBOE.format("VVIX"),),
    "SKEW": (CBOE.format("SKEW"),),
    "SPX": (CBOE.format("SPX"),),  # Cboe's own S&P 500 index history, where it publishes one
    "SP500": (FRED.format("SP500"),),  # FRED carries about the last 10 years only
    "PUT": (CBOE.format("PUT"),),
    "WPUT": (CBOE.format("WPUT"),),
    "BXM": (CBOE.format("BXM"),),
    "BXMD": (CBOE.format("BXMD"),),
    "CNDR": (CBOE.format("CNDR"),),
    "BFLY": (CBOE.format("BFLY"),),
    "CLL": (CBOE.format("CLL"),),
    "PPUT": (CBOE.format("PPUT"),),
}
STRATEGIES = {
    "PUT": "sells a one-month at-the-money SPX put each month, collateralized in T-bills",
    "WPUT": "the same, weekly",
    "BXM": "S&P 500 with a one-month at-the-money call sold against it",
    "BXMD": "S&P 500 with a one-month 30-delta call sold against it",
    "CNDR": "a one-month SPX iron condor",
    "BFLY": "a one-month SPX iron butterfly",
    "CLL": "S&P 500 with a 95% put bought and a 110% call sold",
    "PPUT": "S&P 500 with a one-month 95% put bought",
}

# Stress windows: entries in each are trades opened into the drawdown.
CRASHES: tuple[tuple[str, str, str], ...] = (
    ("1998 LTCM", "1998-07-15", "1998-10-15"),
    ("2001 9/11", "2001-08-15", "2001-10-15"),
    ("2002 bear market", "2002-06-01", "2002-10-15"),
    ("2008 Lehman", "2008-09-01", "2009-03-15"),
    ("2010 flash crash", "2010-04-15", "2010-07-15"),
    ("2011 US downgrade", "2011-07-15", "2011-10-15"),
    ("2015 August selloff", "2015-08-01", "2015-10-01"),
    ("2018 Volmageddon", "2018-01-20", "2018-04-15"),
    ("2018 Q4 selloff", "2018-10-01", "2018-12-31"),
    ("2020 Covid", "2020-02-15", "2020-04-30"),
    ("2022 bear market", "2022-01-01", "2022-10-31"),
    ("2025 tariff shock", "2025-03-15", "2025-05-15"),
)


# --- download and parse ------------------------------------------------------------------------------------


def parse_index_csv(text: str) -> pd.Series:
    """Cboe (``DATE,OPEN,HIGH,LOW,CLOSE`` or ``DATE,<NAME>``) or FRED (``observation_date,<ID>``) to a Series."""
    lines = text.lstrip("﻿").splitlines()
    # Some Cboe files open with a disclaimer; the table starts at the first line naming a date column.
    start = next((i for i, ln in enumerate(lines) if ln.split(",")[0].strip().strip('"').upper() in ("DATE",
                  "OBSERVATION_DATE", "TRADE DATE")), 0)  # fmt: skip
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [str(c).strip().strip('"').upper() for c in df.columns]
    date_col = df.columns[0]
    value_col = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    values = pd.to_numeric(df[value_col], errors="coerce")  # FRED writes "." for a holiday
    s = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates)).dropna()
    s = s[~s.index.isna() & (s > 0)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "date"
    return s


def _http_get(url: str, timeout: float = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "optarb-research"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URLs above)
        return r.read().decode("utf-8", errors="replace")


@dataclass
class FetchResult:
    saved: dict[str, tuple[Path, str, int]] = field(default_factory=dict)  # name -> (path, url, rows)
    failed: dict[str, str] = field(default_factory=dict)  # name -> last error

    def to_text(self) -> str:
        lines = [f"{n}: {rows:,} days from {url} -> {p}" for n, (p, url, rows) in self.saved.items()]
        lines += [f"{n}: not available ({err})" for n, err in self.failed.items()]
        return "\n".join(lines)


def fetch(out_dir: str | Path, names: list[str] | None = None, get: Callable[[str], str] = _http_get) -> FetchResult:
    """Download each free file once, try the next source on failure, save ``<name>.csv`` as date,close."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = FetchResult()
    for name in names or list(SOURCES):
        err = "no source"
        for url in SOURCES.get(name, ()):
            try:
                s = parse_index_csv(get(url))
            except Exception as e:  # network, HTTP or parse: try the next source
                err = f"{type(e).__name__}: {e}"[:160]
                continue
            if len(s) < 20:
                err = f"only {len(s)} rows from {url}"
                continue
            path = out / f"{name}.csv"
            s.rename("close").to_csv(path)
            res.saved[name] = (path, url, len(s))
            break
        else:
            res.failed[name] = err
    return res


def load_dir(path: str | Path) -> dict[str, pd.Series]:
    out = {}
    for p in sorted(Path(path).glob("*.csv")):
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        out[p.stem.upper()] = df.iloc[:, 0].astype(float)
    return out


def spx_closes(public: dict[str, pd.Series], extra: pd.Series | None = None) -> tuple[pd.Series, str]:
    """S&P 500 closes for the study: a CSV you give wins; otherwise ``arch``'s 1999-2018 file spliced to FRED."""
    if extra is not None and len(extra):
        return extra.sort_index(), "your S&P 500 file"
    parts, labels = [], []
    try:
        from optarb.history import sp500_from_arch

        a = sp500_from_arch()["close"]
        parts.append(a)
        labels.append(f"arch package (Yahoo Finance) {a.index[0]:%Y}-{a.index[-1]:%Y}")
    except Exception:
        a = None
    c = public.get("SPX")
    if c is not None and len(c) > 5000:
        return c.sort_index(), f"Cboe SPX {c.index[0]:%Y}-{c.index[-1]:%Y}"
    f = public.get("SP500") if public.get("SP500") is not None else c
    if f is not None and len(f):
        if a is not None:
            f = f[f.index > a.index[-1]]
        parts.append(f)
        src = "FRED SP500" if public.get("SP500") is not None else "Cboe SPX"
        labels.append(f"{src} {f.index[0]:%Y}-{f.index[-1]:%Y}" if len(f) else "")
    if not parts:
        raise ValueError("no S&P 500 closes: pip install -e '.[research]', fetch SP500, or pass --spx")
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated(keep="first")], " + ".join(x for x in labels if x)


# --- the IV-vs-forecast study -------------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicStudyConfig:
    horizon: int = 21  # trading days, about VIX's 30 calendar days
    atm_ratio: float = 1.0  # ATM vol as a fraction of VIX; 0.9 is a rough skew allowance (inferred)
    half_spread_pct: float = 0.01  # of premium, paid on the sale, as in vrp-study
    gate: float = 1.10
    min_history: int = 260


def daily_trades(spx: pd.Series, vix: pd.Series, cfg: PublicStudyConfig | None = None) -> pd.DataFrame:
    """One row per day: VIX, the EWMA forecast from closes up to that day, what was realized next, and the
    P&L of a 30-day ATM straddle sold at VIX-implied premium and settled at intrinsic.

    The forecast for day t uses returns through day t's close, the same moment VIX closes, so nothing is
    known that the market didn't know. Straddle premium is the ATM approximation 0.798 * S * sigma * sqrt(T).
    """
    cfg = cfg or PublicStudyConfig()
    spx = spx.dropna().sort_index()
    r = log_returns(spx)
    fc = np.sqrt(ewma_variance(r) * TRADING_DAYS)  # value at t: forecast for t+1 on, from returns through t
    h = cfg.horizon
    rv = np.sqrt((r**2).rolling(h).sum().shift(-h) * TRADING_DAYS / h)  # returns t+1..t+h
    fwd = spx.shift(-h) / spx - 1.0
    exp_date = pd.Series(spx.index, index=spx.index).shift(-h)
    df = pd.DataFrame({"spot": spx, "forecast": fc, "realized": rv, "fwd_return": fwd, "expiry": exp_date})
    v = (vix / 100.0).rename("vix")
    df = df.join(v, how="inner").iloc[cfg.min_history :]
    df = df.dropna(subset=["forecast", "vix"])
    df["atm_iv"] = df["vix"] * cfg.atm_ratio
    df["iv_over_forecast"] = df["atm_iv"] / df["forecast"]
    df["realized_over_iv"] = df["realized"] / df["atm_iv"]
    T = h / TRADING_DAYS
    move = df["fwd_return"].abs() / (math.sqrt(2 / math.pi) * df["atm_iv"] * math.sqrt(T))
    df["pnl_over_credit"] = (1 - cfg.half_spread_pct) - move
    df["pnl"] = df["pnl_over_credit"]  # per dollar of premium, so bucket_table's win rate works
    df["var_pnl"] = (df["atm_iv"] ** 2 - df["realized"] ** 2) / (2 * df["atm_iv"])  # vega-notional var swap
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = df["date"].dt.date
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    return df


def crash_table(df: pd.DataFrame, gate: float) -> pd.DataFrame:
    rows = []
    d = pd.to_datetime(df["date"])
    for name, a, b in CRASHES:
        sub = df[(d >= a) & (d <= b)].dropna(subset=["pnl_over_credit"])
        if sub.empty:
            continue
        gated = sub[sub["iv_over_forecast"] >= gate]
        rows.append(
            {
                "window": name,
                "entries": len(sub),
                "mean IV/forecast": sub["iv_over_forecast"].mean(),
                "share passing gate": len(gated) / len(sub),
                "mean P&L / credit": sub["pnl_over_credit"].mean(),
                "worst P&L / credit": sub["pnl_over_credit"].min(),
                "gated mean P&L / credit": gated["pnl_over_credit"].mean() if len(gated) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def decade_table(df: pd.DataFrame, gate: float) -> pd.DataFrame:
    d = df.dropna(subset=["pnl_over_credit"]).copy()
    d["period"] = [f"{(x.year // 5) * 5}-{(x.year // 5) * 5 + 4}" for x in pd.to_datetime(d["date"])]
    rows = []
    for p, sub in d.groupby("period"):
        g = sub[sub["iv_over_forecast"] >= gate]
        th = thinned(sub)
        rows.append(
            {
                "years": p,
                "days": len(sub),
                "mean VIX": sub["vix"].mean() * 100,
                "mean IV/forecast": sub["iv_over_forecast"].mean(),
                "all: P&L / credit": sub["pnl_over_credit"].mean(),
                "all: t (non-overlapping)": _tstat(th["pnl_over_credit"]),
                "gated: share of days": len(g) / len(sub),
                "gated: P&L / credit": g["pnl_over_credit"].mean() if len(g) else np.nan,
            }
        )
    return pd.DataFrame(rows)


# --- strategy indexes ---------------------------------------------------------------------------------------


def despike(s: pd.Series, tol: float = 0.15) -> tuple[pd.Series, int]:
    """Drop one-day prints that jump more than ``tol`` and come straight back: data errors, not moves."""
    s = s.dropna()
    up = s / s.shift(1) - 1
    back = s.shift(-1) / s.shift(1) - 1
    bad = (up.abs() > tol) & (back.abs() < tol / 3)
    return s[~bad], int(bad.sum())


def quality(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Coverage of each file. Spikes are counted only for the strategy indexes, the only files they are
    dropped from: VIX and its cousins really do jump 15% and fall back."""
    rows = []
    for name, s in series.items():
        s = s.dropna()
        spikes = despike(s)[1] if name in STRATEGIES else ""
        gaps = s.index.to_series().diff().dt.days
        rows.append({"file": name, "days": len(s), "from": f"{s.index[0]:%Y-%m-%d}", "to": f"{s.index[-1]:%Y-%m-%d}",
                     "longest gap (days)": int(gaps.max()) if len(gaps) > 1 else 0,
                     "gaps over 10 days": int((gaps > 10).sum()), "one-day spikes dropped": spikes})  # fmt: skip
    return pd.DataFrame(rows)


def _forward(s: pd.Series, dates: pd.DatetimeIndex, days: int = 30, slack: int = 5) -> pd.Series:
    """Return from each date to ``days`` calendar days later, only where the file has a value within
    ``slack`` days of both ends, so a gap in the file can't pass for a month."""
    s = s.dropna().sort_index()
    idx = s.index

    def at(when: pd.DatetimeIndex) -> np.ndarray:
        pos = idx.searchsorted(when, side="right") - 1
        ok = (pos >= 0) & (pos < len(idx))
        pos = np.clip(pos, 0, len(idx) - 1)
        stale = (when - idx[pos]).days > slack
        vals = s.to_numpy()[pos].astype(float)
        vals[~ok | stale] = np.nan
        return vals

    start, end = at(dates), at(dates + pd.Timedelta(days=days))
    return pd.Series(end / start - 1, index=dates)


def _max_drawdown(s: pd.Series) -> float:
    return float((s / s.cummax() - 1).min())


def _drawdown_span(s: pd.Series) -> str:
    """Peak and trough months of the worst drawdown, e.g. ``2007-10 to 2009-03``."""
    dd = s / s.cummax() - 1
    trough = dd.idxmin()
    peak = s.loc[:trough].idxmax()
    return f"{peak:%Y-%m} to {trough:%Y-%m}"


def index_table(series: dict[str, pd.Series], spx: pd.Series) -> pd.DataFrame:
    rows = []
    for name, s in [("S&P 500 (price)", spx), *[(k, v) for k, v in series.items()]]:
        s, _ = despike(s)
        if len(s) < 260:
            continue
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        monthly = s.resample("ME").last().pct_change(fill_method=None).dropna()  # no return across a gap
        rows.append(
            {
                "index": name,
                "from": f"{s.index[0]:%Y-%m-%d}",
                "annual return": (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1,
                "annual vol": monthly.std() * math.sqrt(12),  # monthly, so one bad daily print can't inflate it
                "max drawdown": _max_drawdown(s),
                "drawdown peak to trough": _drawdown_span(s),
                "worst month": monthly.min(),
                "months up": (monthly > 0).mean(),
            }
        )
    return pd.DataFrame(rows)


def index_crash_table(series: dict[str, pd.Series], spx: pd.Series) -> pd.DataFrame:
    cols = {"S&P 500": spx, **series}
    rows = []
    for name, a, b in CRASHES:
        row = {"window": name}
        for k, s in cols.items():
            w = despike(s)[0].loc[a:b]
            row[k] = (w.min() / w.iloc[0] - 1) if len(w) > 5 else np.nan  # worst point from the start
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.dropna(axis=0, how="all", subset=[c for c in out.columns if c != "window"])


def index_gate_table(series: dict[str, pd.Series], df: pd.DataFrame, gate: float, horizon: int = 21) -> pd.DataFrame:
    """Next 30 calendar days' return of each strategy index, entering at or above the gate vs below it."""
    ratio = pd.Series(df["iv_over_forecast"].to_numpy(), index=pd.to_datetime(df["date"]))
    rows = []
    for name, s in series.items():
        fwd = _forward(despike(s)[0], ratio.index, days=30).rename("fwd")
        j = pd.concat([fwd, ratio.rename("ratio")], axis=1, join="inner").dropna()
        if len(j) < 260:
            continue
        step = j.iloc[::horizon]  # about one entry a month, so the months don't overlap
        for label, mask in ((f">= {gate:g}", step["ratio"] >= gate), (f"< {gate:g}", step["ratio"] < gate)):
            x = step.loc[mask, "fwd"]
            rows.append(
                {
                    "index": name,
                    "IV/forecast": label,
                    "months": len(x),
                    "mean month": x.mean() if len(x) else np.nan,
                    "t-stat": _tstat(x),
                    "worst month": x.min() if len(x) else np.nan,
                }
            )
    return pd.DataFrame(rows)


# --- report -------------------------------------------------------------------------------------------------

CAN_CANT = """## What this test can and can't tell you

**Can:** whether 30-day S&P 500 implied vol (VIX) above an EWMA forecast went on to earn the premium
over 35 years, how often the 1.10 gate let trades into each crash, and how real rule-based SPX option
strategies (Cboe's indexes, where available) fell in each crash.

**Can't:** what the screener's own trades would have made. There is no strike-by-strike bid and ask, so
spread cost is an assumed share of premium; no skew at the short strike (VIX includes the put skew, so it
runs above ATM vol, and the straddle here is priced at VIX times the ATM ratio shown); no wings, no early
exits, no fills. Cboe's index returns use Cboe's own roll rules and prices, not a retail order. A strategy
that looks fine here can still fail on spreads; one that fails here fails on real chains too.
"""


def write_report(
    df: pd.DataFrame,
    series: dict[str, pd.Series],
    spx: pd.Series,
    out_dir: str | Path,
    cfg: PublicStudyConfig | None = None,
    spx_source: str = "",
    loaded: str = "",
) -> Path:
    cfg = cfg or PublicStudyConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "daily.csv", index=False)
    clean = df.dropna(subset=["pnl_over_credit"])
    strat = {k: v for k, v in series.items() if k in STRATEGIES}
    lines = ["# The history test on free public data", ""]
    if clean.empty:
        lines.append("No overlapping VIX and S&P 500 history: nothing to test.")
    else:
        th = thinned(clean)
        lines += [
            f"VIX from Cboe, S&P 500 closes from {spx_source or 'unknown'}. {len(clean):,} trading days, "
            f"{clean['date'].min()} to {clean['date'].max()} ({len(th)} non-overlapping 30-day trades). "
            f"Forecast EWMA (lambda 0.94); straddle priced at {cfg.atm_ratio:g} x VIX; half-spread "
            f"{cfg.half_spread_pct:.0%} of premium.",
            "",
            CAN_CANT,
            "## Selling 30-day ATM vol, by IV / forecast",
            "",
            _md(bucket_table(clean)),
            "",
            f"## Does the {cfg.gate:g} gate separate winners?",
            "",
            _md(gate_table(clean, cfg.gate)),
            "",
            "P&L / credit is per dollar of premium; a short straddle's worst case is several times the credit. "
            "Realized/IV below 1 means implied vol was above what followed. The t-stat counts only "
            "non-overlapping trades.",
            "",
            "## By five-year period",
            "",
            _md(decade_table(clean, cfg.gate)),
            "",
            "## Trades opened into each crash",
            "",
            _md(crash_table(clean, cfg.gate)),
            "",
            "Share passing gate is how often IV/forecast was at or above the gate on those entry days: the gate "
            "lets trades in when IV is high against a forecast, and in a crash the forecast lags.",
            "",
        ]
    if strat:
        lines += [
            "## Cboe strategy indexes",
            "",
            "\n".join(f"- **{k}**: {STRATEGIES[k]}" for k in strat),
            "",
            _md(index_table(strat, spx)),
            "",
            "### Worst fall from the start of each crash window",
            "",
            _md(index_crash_table(strat, spx)),
            "",
        ]
        if not clean.empty:
            lines += [
                f"### Next month's index return, entering at IV/forecast >= {cfg.gate:g} or below",
                "",
                _md(index_gate_table(strat, clean, cfg.gate, cfg.horizon)),
                "",
            ]
    else:
        lines += ["No Cboe strategy index files were available, so that section is left out.", ""]
    if series:
        lines += ["## Files used", "", _md(quality(series)), "",
                  "One-day spikes are prints that jump more than 15% and come straight back; they are dropped from the "
                  "strategy index files before the index tables (VIX and its cousins really do jump, so they "
                  "are kept). A gap means the file skips those days; forward returns are taken "
                  "only where the file has a value near both ends.", ""]  # fmt: skip
    elif loaded:
        lines += ["## Files used", "", "```", loaded, "```", ""]
    lines += [
        "Data stay on your machine (`data/` is ignored by git). Share this report, not the files: Cboe's "
        "pages say its index content may not be redistributed or stored in a database without consent.",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
