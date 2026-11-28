"""The free-data history test: parsing Cboe and FRED files, the fetch fallbacks, and the study itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optarb import public
from optarb.cli import main

CBOE_VIX = """DATE,OPEN,HIGH,LOW,CLOSE
01/02/1990,17.240000,17.240000,17.240000,17.240000
01/03/1990,18.190000,18.190000,18.190000,18.190000
"""
CBOE_DISCLAIMER = """Cboe data is compiled for the convenience of site visitors
DATE,SKEW
1990-01-02,126.09
1990-01-03,123.34
"""
FRED = """observation_date,VIXCLS
1990-01-02,17.24
1990-01-03,.
1990-01-04,19.22
"""


def test_parse_cboe_fred_and_disclaimer_formats():
    s = public.parse_index_csv(CBOE_VIX)
    assert list(s) == [17.24, 18.19] and s.index[0] == pd.Timestamp("1990-01-02")
    assert list(public.parse_index_csv(CBOE_DISCLAIMER)) == [126.09, 123.34]
    f = public.parse_index_csv(FRED)
    assert list(f) == [17.24, 19.22]  # FRED's "." holiday is dropped


def _rows(n: int, start="2000-01-03") -> str:
    idx = pd.bdate_range(start, periods=n)
    return "DATE,CLOSE\n" + "\n".join(f"{d:%m/%d/%Y},{20 + i % 5}" for i, d in enumerate(idx))


def test_fetch_falls_back_to_the_next_source(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        if "cdn-api.cboe.com" in url:
            raise OSError("blocked")
        return _rows(30)

    res = public.fetch(tmp_path, ["VIX", "SKEW"], get=get)
    assert "fred.stlouisfed.org" in res.saved["VIX"][1] and res.saved["VIX"][2] == 30
    assert "SKEW" in res.failed and "blocked" in res.failed["SKEW"]
    assert set(public.load_dir(tmp_path)) == {"VIX"}


# --- the study on a market with a known premium -------------------------------------------------------------


def _market(n=3300, premium=1.25, seed=3):
    """GARCH-ish S&P with VIX set at ``premium`` times the true conditional vol, and a crash in 2008."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1997-01-02", periods=n)
    var = np.empty(n)
    r = np.empty(n)
    var[0] = 0.16**2 / 252
    for t in range(n):
        if t:
            var[t] = 0.02 * (0.18**2 / 252) + 0.08 * r[t - 1] ** 2 + 0.90 * var[t - 1]
        shock = rng.standard_t(5) / np.sqrt(5 / 3)
        if idx[t].year == 2008 and idx[t].month == 10:
            shock -= 1.5  # a month of selling
        r[t] = np.sqrt(var[t]) * shock
    spx = pd.Series(1000 * np.exp(np.cumsum(r)), index=idx)
    vix = pd.Series(100 * premium * np.sqrt(var * 252), index=idx).shift(-1).ffill()  # tomorrow's vol, today
    return spx, vix


def test_study_recovers_a_known_premium_and_sees_the_crash():
    spx, vix = _market()
    df = public.daily_trades(spx, vix)
    clean = df.dropna(subset=["pnl_over_credit"])
    assert clean["realized_over_iv"].median() < 0.95
    assert clean["pnl_over_credit"].mean() > 0
    th = public.thinned(clean)
    assert (pd.to_datetime(th["date"]).iloc[1:].to_numpy() >= pd.to_datetime(th["expiry"]).iloc[:-1].to_numpy()).all()
    crash = public.crash_table(clean, 1.10).set_index("window")
    assert crash.loc["2008 Lehman", "worst P&L / credit"] < -1  # the crash costs more than the premium
    no_premium = public.daily_trades(*_market(premium=1.0))
    assert no_premium["pnl_over_credit"].mean() < clean["pnl_over_credit"].mean()


def test_forecast_uses_only_the_past():
    spx, vix = _market(n=800)
    df = public.daily_trades(spx, vix).set_index("date")
    d = df.index[300]
    spx2 = spx.copy()
    spx2.loc[pd.Timestamp(d) + pd.Timedelta(days=1) :] *= 1.5  # a jump after day d
    df2 = public.daily_trades(spx2, vix).set_index("date")
    assert df2.loc[d, "forecast"] == pytest.approx(df.loc[d, "forecast"])


def test_index_tables_and_cli_end_to_end(tmp_path):
    spx, vix = _market()
    put = (1 + 0.6 * spx.pct_change().clip(upper=0.003).fillna(0) + 0.0002).cumprod() * 100
    data = tmp_path / "public"
    data.mkdir()
    vix.rename("close").to_csv(data / "VIX.csv")
    put.rename("close").to_csv(data / "PUT.csv")
    spx_csv = tmp_path / "spx.csv"
    spx.rename("close").rename_axis("date").to_csv(spx_csv)

    tab = public.index_table({"PUT": put}, spx)
    assert set(tab["index"]) == {"S&P 500 (price)", "PUT"} and (tab["max drawdown"] < 0).all()
    assert main(["public-study", "--data", str(data), "--spx", str(spx_csv), "--out", str(tmp_path / "r")]) == 0
    text = (tmp_path / "r" / "report.md").read_text()
    for part in ("What this test can and can't tell you", "Trades opened into each crash", "Cboe strategy indexes",
                 "2008 Lehman"):  # fmt: skip
        assert part in text
    assert main(["public-study", "--data", str(tmp_path / "empty"), "--out", str(tmp_path / "r2")]) == 2


def test_despike_and_forward_skip_bad_prints_and_gaps():
    idx = pd.bdate_range("2010-01-04", periods=200)
    s = pd.Series(100.0, index=idx)
    s.iloc[50] = 300.0  # a one-day bad print
    clean, n = public.despike(s)
    assert n == 1 and clean.max() == 100.0
    gappy = s.drop(idx[100:160])  # three months missing
    fwd = public._forward(gappy, pd.DatetimeIndex([idx[90], idx[10]]))
    assert np.isnan(fwd.iloc[0]) and fwd.iloc[1] == pytest.approx(0.0)
