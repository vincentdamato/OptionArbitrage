"""Daily price history for the underlying: CSV files and Schwab price-history responses.

Every function returns a DataFrame indexed by date (oldest first) with lower-case ``open``, ``high``,
``low``, ``close`` and, when known, ``volume``. Only ``close`` is required downstream.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

COLUMNS = ("open", "high", "low", "close", "volume")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "close" not in df.columns and "adj_close" in df.columns:
        df["close"] = df["adj_close"]
    if "close" not in df.columns:
        raise ValueError("price history needs a close column")
    if not isinstance(df.index, pd.DatetimeIndex):
        for name in ("date", "datetime", "timestamp"):
            if name in df.columns:
                df = df.set_index(pd.to_datetime(df.pop(name)))
                break
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    keep = [c for c in COLUMNS if c in df.columns]
    df = df[keep].apply(pd.to_numeric, errors="coerce").dropna(subset=["close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_csv(path: str | Path) -> pd.DataFrame:
    return normalize(pd.read_csv(path))


def parse_schwab_candles(payload: dict) -> pd.DataFrame:
    """Schwab ``pricehistory`` JSON: ``{"candles": [{"open", "high", "low", "close", "volume", "datetime"}]}``."""
    candles = payload.get("candles") or []
    if not candles:
        raise ValueError("no candles in the price history payload")
    df = pd.DataFrame(candles)
    df["date"] = [datetime.fromtimestamp(ms / 1000, tz=UTC).date() for ms in df["datetime"]]
    return normalize(df.drop(columns=["datetime"]))


def before(history: pd.DataFrame, when) -> pd.DataFrame:
    """Rows strictly before the day of ``when``: what was known at an intraday snapshot that day."""
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return history.loc[history.index < ts.normalize()]


def sp500_from_arch() -> pd.DataFrame:
    """S&P 500 index daily bars, 1999-2018, as bundled with the ``arch`` package (pip install arch).

    The data ship with ``arch`` for its own examples; they come from Yahoo Finance. Used here for the
    volatility-premium study because it's real index data that installs from PyPI.
    """
    try:
        from arch.data import sp500
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pip install arch (or pass --history with your own CSV)") from exc
    return normalize(sp500.load())
