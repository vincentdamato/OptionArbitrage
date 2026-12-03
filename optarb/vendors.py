"""Turn purchased end-of-day option files into snapshots, so bought history and recorded data run through the
same screener, backtest and IV study.

Two layouts are read, from the vendors' published column names:

* **Cboe DataShop "Option EOD Summary"** (with or without Calcs): one row per contract per day, with the
  15:45 New York NBBO in ``bid_1545`` / ``ask_1545`` and the underlying in ``underlying_bid_1545`` /
  ``underlying_ask_1545``. For SPX those two underlying columns are blank or zero unless you also hold
  Cboe's index licence, so the importer falls back to ``active_underlying_price_1545`` and then
  ``implied_underlying_price_1545``.
* **ORATS** strike files (near-EOD history and the API's ``strikes`` layout): one row per strike with the
  call and the put side by side, snapped at 15:46. ORATS's stock price for an index is a put-call-parity
  forward, not the index print; it is used as the underlying here and the snapshot is marked so.

The column names are taken from the vendors' documentation and have not yet been checked against a real
file. Run ``optarb import-vendor FILE --format ... --dry-run`` on the free sample first: it prints which
columns it found and which it is missing before anything is written.

When a day lists the same expiry under two roots (SPX monthly, AM-settled, and SPXW, PM-settled, both on
the third Friday), the PM root is kept, because the backtest settles on the closing price.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from optarb.models import ExerciseStyle, OptionQuote, OptionsChain, Right, Underlying
from optarb.tradingcal import NEW_YORK

FORMATS = ("cboe", "orats")
INDEX_SYMBOLS = {"SPX", "XSP", "NDX", "RUT", "VIX", "OEX", "XEO", "DJX", "SPXW", "XSPW", "NDXP", "RUTW"}
PM_ROOTS = {"SPXW", "XSP", "NDXP", "RUTW"}

CBOE_REQUIRED = ("underlying_symbol", "quote_date", "expiration", "strike", "option_type", "bid_1545", "ask_1545")
CBOE_OPTIONAL = (
    "root", "bid_size_1545", "ask_size_1545", "underlying_bid_1545", "underlying_ask_1545",
    "active_underlying_price_1545", "implied_underlying_price_1545", "implied_volatility_1545", "delta_1545",
    "trade_volume", "open_interest", "close",
)  # fmt: skip

# ORATS uses two spellings: the history CSVs (cBidPx, stkPx, trade_date) and the API (callBidPrice, ...).
ORATS_ALIASES = {
    "ticker": ("ticker",),
    "trade_date": ("trade_date", "tradeDate"),
    "expiration": ("expirDate",),
    "strike": ("strike",),
    "spot": ("spot_px", "spotPrice", "stkPx", "stockPrice"),
    "c_bid": ("cBidPx", "callBidPrice"),
    "c_ask": ("cAskPx", "callAskPrice"),
    "p_bid": ("pBidPx", "putBidPrice"),
    "p_ask": ("pAskPx", "putAskPrice"),
    "c_iv": ("cMidIv", "callMidIv"),
    "p_iv": ("pMidIv", "putMidIv"),
    "c_oi": ("cOi", "callOpenInterest"),
    "p_oi": ("pOi", "putOpenInterest"),
    "c_vol": ("cVolu", "callVolume"),
    "p_vol": ("pVolu", "putVolume"),
    "delta": ("delta",),
    "rate": ("iRate", "residualRate"),
}
ORATS_REQUIRED = ("ticker", "trade_date", "expiration", "strike", "spot", "c_bid", "c_ask", "p_bid", "p_ask")


@dataclass(frozen=True)
class ColumnCheck:
    format: str
    found: tuple[str, ...]
    missing_required: tuple[str, ...]
    missing_optional: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing_required

    def describe(self) -> str:
        lines = [f"format: {self.format}", f"columns found: {len(self.found)}"]
        lines.append("missing required: " + (", ".join(self.missing_required) or "none"))
        lines.append("missing optional: " + (", ".join(self.missing_optional) or "none"))
        return "\n".join(lines)


def check_columns(columns: list[str], fmt: str) -> ColumnCheck:
    cols = set(columns)
    if fmt == "cboe":
        req = tuple(c for c in CBOE_REQUIRED if c not in cols)
        opt = tuple(c for c in CBOE_OPTIONAL if c not in cols)
    elif fmt == "orats":
        resolved = {k: next((a for a in v if a in cols), None) for k, v in ORATS_ALIASES.items()}
        req = tuple(k for k in ORATS_REQUIRED if resolved[k] is None)
        opt = tuple(k for k in ORATS_ALIASES if k not in ORATS_REQUIRED and resolved[k] is None)
    else:
        raise ValueError(f"unknown format {fmt!r}; use one of {FORMATS}")
    return ColumnCheck(fmt, tuple(sorted(cols)), req, opt)


def _symbol(ticker: str) -> str:
    t = str(ticker).upper().lstrip("^$")
    base = {"SPXW": "SPX", "XSPW": "XSP", "NDXP": "NDX", "RUTW": "RUT"}.get(t, t)
    return f"${base}" if base in INDEX_SYMBOLS else base


def _style(symbol: str) -> ExerciseStyle:
    return ExerciseStyle.EUROPEAN if symbol.startswith("$") else ExerciseStyle.AMERICAN


def _utc(day: date, at: time) -> datetime:
    from datetime import UTC

    return datetime.combine(day, at, NEW_YORK).astimezone(UTC)


def _num(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if not np.isfinite(f) else f


def _opt(v) -> float | None:
    f = _num(v, np.nan)
    return None if not np.isfinite(f) else f


def _int(v) -> int:
    return int(_num(v, 0.0))


def _prefer_pm(df: pd.DataFrame, root_col: str | None) -> pd.DataFrame:
    if root_col is None or root_col not in df:
        return df
    roots = df[root_col].astype(str).str.upper()
    df = df.assign(_pm=roots.isin(PM_ROOTS))
    key = ["expiration"]
    has_pm = df.groupby(key)["_pm"].transform("any")
    return df[~has_pm | df["_pm"]].drop(columns="_pm")


def cboe_chains(df: pd.DataFrame, symbol: str | None = None) -> Iterator[OptionsChain]:
    """One chain per (underlying, quote_date) from a Cboe Option EOD Summary frame."""
    df = df.copy()
    df["quote_date"] = pd.to_datetime(df["quote_date"]).dt.date
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
    for (under, day), g in df.groupby(["underlying_symbol", "quote_date"], sort=True):
        sym = symbol or _symbol(under)
        g = _prefer_pm(g, "root")
        first = g.iloc[0]
        ub, ua = _num(first.get("underlying_bid_1545")), _num(first.get("underlying_ask_1545"))
        if not (ub > 0 and ua >= ub):
            px = _num(first.get("active_underlying_price_1545")) or _num(first.get("implied_underlying_price_1545"))
            ub = ua = px
        quotes = []
        for r in g.itertuples(index=False):
            r = r._asdict()
            right = Right.CALL if str(r["option_type"]).upper().startswith("C") else Right.PUT
            quotes.append(
                OptionQuote(
                    float(r["strike"]),
                    r["expiration"],
                    right,
                    _num(r["bid_1545"]),
                    _num(r["ask_1545"]),
                    last=_num(r.get("close")),
                    volume=_int(r.get("trade_volume")),
                    open_interest=_int(r.get("open_interest")),
                    bid_size=_int(r.get("bid_size_1545")),
                    ask_size=_int(r.get("ask_size_1545")),
                    vendor_iv=_opt(r.get("implied_volatility_1545")),
                    vendor_delta=_opt(r.get("delta_1545")),  # the other Greeks' units aren't documented
                )
            )
        yield OptionsChain(Underlying(sym, ub, ua, (ub + ua) / 2), _utc(day, time(15, 45)), _style(sym), quotes,
                           source="cboe-datashop")  # fmt: skip


def orats_chains(df: pd.DataFrame, symbol: str | None = None) -> Iterator[OptionsChain]:
    """One chain per (ticker, trade date) from an ORATS strikes frame (call and put on one row)."""
    cols = {k: next((a for a in v if a in df.columns), None) for k, v in ORATS_ALIASES.items()}
    df = df.rename(columns={v: k for k, v in cols.items() if v is not None})
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
    for (ticker, day), g in df.groupby(["ticker", "trade_date"], sort=True):
        sym = symbol or _symbol(ticker)
        spot = _num(g["spot"].iloc[0])
        rate = _opt(g["rate"].iloc[0]) if "rate" in g else None
        quotes = []
        for r in g.to_dict("records"):
            K, exp = float(r["strike"]), r["expiration"]
            delta = _opt(r.get("delta"))  # ORATS reports the call delta
            for right, b, a, iv, oi, vol, d in (
                (Right.CALL, "c_bid", "c_ask", "c_iv", "c_oi", "c_vol", delta),
                (Right.PUT, "p_bid", "p_ask", "p_iv", "p_oi", "p_vol", None if delta is None else delta - 1.0),
            ):
                quotes.append(
                    OptionQuote(K, exp, right, _num(r.get(b)), _num(r.get(a)), volume=_int(r.get(vol)),
                                open_interest=_int(r.get(oi)), vendor_iv=_opt(r.get(iv)), vendor_delta=d)
                )  # fmt: skip
        yield OptionsChain(Underlying(sym, spot, spot, spot), _utc(day, time(15, 46)), _style(sym), quotes,
                           source="orats-forward-underlying", vendor_rate=rate)  # fmt: skip


def read(path: str | Path, fmt: str, tickers: set[str] | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    """Read a vendor CSV (or .zip/.gz of one), keeping only rows for ``tickers`` when given."""
    key = "underlying_symbol" if fmt == "cboe" else None
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if key is None:
            key = next((a for a in ORATS_ALIASES["ticker"] if a in chunk.columns), "ticker")
        if tickers:
            names = chunk[key].astype(str).str.upper().str.lstrip("^$")
            chunk = chunk[names.isin({t.upper().lstrip("^$") for t in tickers})]
        if len(chunk):
            parts.append(chunk)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def chains(df: pd.DataFrame, fmt: str, symbol: str | None = None) -> Iterator[OptionsChain]:
    if df.empty:
        return iter(())
    return cboe_chains(df, symbol) if fmt == "cboe" else orats_chains(df, symbol)


def daily_history(chains_: list[OptionsChain]) -> pd.DataFrame:
    """A close-only daily history from the snapshots' own underlying, for when no index history is at hand.
    It is a 15:45 price, not the 4:00 pm close, so realized vol from it is a close approximation only."""
    rows = {pd.Timestamp(c.asof.astimezone(NEW_YORK).date()): c.underlying.mid for c in chains_}
    df = pd.DataFrame({"close": pd.Series(rows, dtype=float).sort_index()})
    df.index.name = "date"
    return df
