"""Backtest exits and assignment, skew, vendor importers and the real-IV study."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optarb import vendors
from optarb.arbitrage import BUY, SELL
from optarb.backtest import BacktestConfig, Trade, close_value, run
from optarb.cli import main
from optarb.iv_study import IVStudyConfig, gate_table, thinned, trades
from optarb.models import ExerciseStyle, OptionQuote, OptionsChain, Right, Underlying
from optarb.simmarket import chain_for_day, simulate_market
from optarb.snapshot import load
from optarb.strategies import Candidate, EdgeConfig, StrategyLeg, screen, skew_25d

FAST = EdgeConfig(n_paths=2000)


@pytest.fixture(scope="module")
def market():
    chains, path = simulate_market(120, vrp_ratio=1.3, seed=4, every=1)
    hist = path[["close"]].copy()
    hist.index.name = "date"
    return chains, hist


# --- exits and assignment ---------------------------------------------------------------------------


def test_exits_close_trades_early_at_executable_prices(market):
    chains, hist = market
    held = run(chains, hist, BacktestConfig(edge=FAST, min_days_between_entries=10))
    managed = run(chains, hist, BacktestConfig(edge=FAST, min_days_between_entries=10, take_profit=0.5, exit_dte=3))
    exits = {t.exit for t in managed.trades if t.pnl is not None}
    assert {t.exit for t in held.trades if t.pnl is not None} == {"expiry"}
    assert exits & {"take profit", "days left"}
    s = managed.summary()
    assert s["median days held"] < held.summary()["median days held"]
    for t in managed.trades:
        if t.exit in ("take profit", "days left"):
            assert t.closed < t.expiration and t.days_held > 0


def _put_spread(exp: date, short_k: float, long_k: float, credit: float) -> Candidate:
    legs = (
        StrategyLeg(SELL, Right.PUT, short_k, exp, credit + 1.0, credit + 1.0),
        StrategyLeg(BUY, Right.PUT, long_k, exp, 1.0, 1.0),
    )
    return Candidate("put_credit_spread", "SPY", datetime(2026, 1, 2, tzinfo=UTC), exp, 20, legs,
                     credit * 100, credit * 100, 1.30, (short_k - long_k - credit) * 100, credit * 100,
                     (short_k - long_k) * 100)  # fmt: skip


def _american(day: date, spot: float, quotes: list[OptionQuote]) -> OptionsChain:
    asof = datetime(day.year, day.month, day.day, 19, 0, tzinfo=UTC)
    return OptionsChain(Underlying("SPY", spot - 0.01, spot + 0.01), asof, ExerciseStyle.AMERICAN, quotes)


def test_deep_itm_short_american_put_is_assigned():
    exp = date(2026, 2, 20)
    c = _put_spread(exp, 500, 490, 2.0)
    t = Trade(date(2026, 1, 2), exp, c.structure, "", 1, c.entry, c.max_loss, 0, 0, None, candidate=c, symbol="SPY")
    quotes = [OptionQuote(500, exp, Right.PUT, 19.95, 20.05), OptionQuote(490, exp, Right.PUT, 10.6, 10.8)]
    pnl, reason = close_value(t, _american(date(2026, 1, 20), 480.0, quotes), BacktestConfig())
    assert reason == "assigned"
    # credit 2.00, short put assigned at intrinsic 20.00, long sold at 10.60, fees 1.30 in and 1.30 out
    assert pnl == pytest.approx(100 * (2.0 - 20.0 + 10.6) - 2.6)


def test_stop_loss_fires_on_a_european_mark():
    exp = date(2026, 2, 20)
    c = _put_spread(exp, 500, 490, 2.0)
    t = Trade(date(2026, 1, 2), exp, c.structure, "", 1, c.entry, c.max_loss, 0, 0, None, candidate=c, symbol="$X")
    quotes = [OptionQuote(500, exp, Right.PUT, 9.0, 9.2), OptionQuote(490, exp, Right.PUT, 3.0, 3.1)]
    chain = OptionsChain(Underlying("$X", 501, 501), datetime(2026, 1, 20, 19, tzinfo=UTC), ExerciseStyle.EUROPEAN,
                         quotes)  # fmt: skip
    pnl, reason = close_value(t, chain, BacktestConfig(stop_loss=1.5))
    assert reason == "stop loss" and pnl == pytest.approx(100 * (2.0 - 9.2 + 3.0) - 2.6)


# --- skew ---------------------------------------------------------------------------------------------


def test_skew_is_positive_on_a_put_skewed_chain(market):
    chains, hist = market
    from optarb.history import before

    ranked = screen(chains[-1], before(hist, chains[-1].asof), FAST)
    rr = {c.skew_25d for c in ranked if c.skew_25d is not None}
    assert rr and min(rr) > 0
    puts = [c for c in ranked if c.structure == "put_credit_spread" and c.short_vol_ratio]
    assert puts and all(c.short_vol_ratio > c.vol_ratio for c in puts)  # OTM puts sell above ATM vol


def test_skew_needs_both_wings():
    iv = pd.DataFrame({"right": ["P", "P"], "strike": [90, 95], "iv": [0.3, 0.25], "delta": [-0.1, -0.2]})
    assert skew_25d(iv) is None


# --- vendor files -------------------------------------------------------------------------------------


def _source_chain() -> OptionsChain:
    c = chain_for_day(date(2026, 11, 20), 6000.0, 0.15, 1.2, symbol="$SPX", n_strikes=11, max_days=20)
    return dataclasses.replace(c, underlying=Underlying("$SPX", 6000.0, 6000.0))


def _cboe_frame(chain: OptionsChain) -> pd.DataFrame:
    rows = []
    for q in chain.quotes:
        rows.append({"underlying_symbol": "^SPX", "quote_date": "2026-11-20", "root": "SPXW",
                     "expiration": q.expiration.isoformat(), "strike": q.strike, "option_type": q.right.value,
                     "bid_1545": q.bid, "ask_1545": q.ask, "underlying_bid_1545": 0, "underlying_ask_1545": 0,
                     "active_underlying_price_1545": 6000.0, "implied_volatility_1545": q.vendor_iv,
                     "open_interest": 10})  # fmt: skip
    q0 = chain.quotes[0]  # the AM-settled monthly on the same date must lose to the PM root
    rows.append({**rows[0], "root": "SPX", "bid_1545": 999.0, "ask_1545": 1000.0, "strike": q0.strike})
    return pd.DataFrame(rows)


def test_cboe_import_round_trip_prefers_pm_root(tmp_path):
    src = _source_chain()
    df = _cboe_frame(src)
    assert vendors.check_columns(list(df.columns), "cboe").ok
    (got,) = list(vendors.chains(df, "cboe"))
    assert got.symbol == "$SPX" and got.exercise_style is ExerciseStyle.EUROPEAN
    assert got.underlying.mid == 6000.0 and got.asof == datetime(2026, 11, 20, 20, 45, tzinfo=UTC)
    assert len(got.quotes) == len(src.quotes) and max(q.ask for q in got.quotes) < 999


def test_orats_import_splits_calls_and_puts(tmp_path):
    src = _source_chain()
    book = {(q.expiration, q.strike, q.right): q for q in src.quotes}
    rows = []
    for (exp, k, right), q in book.items():
        if right is Right.CALL:
            p = book[(exp, k, Right.PUT)]
            rows.append({"ticker": "SPX", "trade_date": "11/20/2026", "expirDate": exp.strftime("%m/%d/%Y"),
                         "strike": k, "stkPx": 6000.0, "cBidPx": q.bid, "cAskPx": q.ask, "pBidPx": p.bid,
                         "pAskPx": p.ask, "cMidIv": q.vendor_iv, "pMidIv": p.vendor_iv, "delta": 0.5})  # fmt: skip
    path = tmp_path / "orats.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    assert main(["import-vendor", str(path), "--format", "orats", "--dry-run"]) == 0
    assert main(["import-vendor", str(path), "--format", "orats", "--out", str(tmp_path / "v")]) == 0
    (snap,) = list((tmp_path / "v").rglob("*.parquet"))
    got = load(snap)
    assert len(got.quotes) == len(src.quotes) and got.source == "orats-forward-underlying"
    puts = [q for q in got.quotes if q.right is Right.PUT]
    assert puts[0].vendor_delta == pytest.approx(-0.5)


def test_import_refuses_a_file_missing_required_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"underlying_symbol": ["^SPX"], "quote_date": ["2026-11-20"]}).to_csv(path, index=False)
    assert main(["import-vendor", str(path), "--format", "cboe"]) == 2


# --- real-IV study ------------------------------------------------------------------------------------


def test_iv_study_recovers_the_premium(market):
    chains, hist = market
    df = trades(chains[::3], hist, IVStudyConfig())
    assert len(df) > 10
    assert df["realized_over_iv"].median() < 0.95  # IV was set at 1.3x the true vol
    th = thinned(df)
    assert (th["date"].iloc[1:].to_numpy() >= th["expiry"].iloc[:-1].to_numpy()).all()
    g = gate_table(df, 1.10)
    assert g.loc[0, "trades"] == len(df)


def test_iv_study_settles_a_straddle_at_intrinsic():
    day, exp = date(2026, 1, 5), date(2026, 2, 6)
    idx = pd.bdate_range(end=day - timedelta(days=1), periods=320).append(pd.bdate_range(day, exp))
    close = 100 * np.exp(np.cumsum(np.full(len(idx), 0.0)))
    hist = pd.DataFrame({"close": close}, index=idx)
    hist.loc[pd.Timestamp(exp), "close"] = 104.0
    hist.iloc[1::2, 0] *= 1.003  # some variance for the forecast
    quotes = [OptionQuote(100, exp, Right.CALL, 2.0, 2.1, vendor_iv=0.2),
              OptionQuote(100, exp, Right.PUT, 2.0, 2.1, vendor_iv=0.2),
              OptionQuote(95, exp, Right.PUT, 0.6, 0.7), OptionQuote(105, exp, Right.CALL, 0.6, 0.7),
              OptionQuote(95, exp, Right.CALL, 5.5, 5.7), OptionQuote(105, exp, Right.PUT, 5.5, 5.7)]  # fmt: skip
    chain = OptionsChain(Underlying("$X", 100, 100), datetime(2026, 1, 5, 20, tzinfo=UTC), ExerciseStyle.EUROPEAN,
                         quotes)  # fmt: skip
    (row,) = trades([chain], hist).to_dict("records")
    assert row["strike"] == 100 and row["settle"] == 104.0
    assert row["pnl"] == pytest.approx(4.0 - 4.0 - 0.013)
