"""The premium screener: forecasts, the simulated distribution, strategy P&L, scoring and the backtest.

Every check runs on data with a known answer (a constant-vol random walk or the synthetic GARCH market),
so a pass shows the machinery is right, not that any strategy makes money.
"""

import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from optarb.backtest import BacktestConfig, run, write_report
from optarb.distribution import simulate
from optarb.forecast import forecast_vol, log_returns
from optarb.history import before, normalize, parse_schwab_candles
from optarb.models import Right
from optarb.simmarket import chain_for_day, simulate_market
from optarb.strategies import BUY, SELL, EdgeConfig, StrategyLeg, _payoff_extremes, expiry_pnl, screen
from optarb.vrp_study import StudyConfig
from optarb.vrp_study import run as vrp_run

VOL = 0.16


def gbm(n=900, vol=VOL, seed=3, end="2024-06-28"):
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.5 * vol**2 / 252, vol / math.sqrt(252), n)
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"close": 100 * np.exp(np.cumsum(r))}, index=idx.rename("date"))


@pytest.fixture(scope="module")
def hist():
    return gbm()


def snapshot(hist, vrp):
    day = (hist.index[-1] + pd.offsets.BDay(1)).date()
    return chain_for_day(day, float(hist["close"].iloc[-1]), VOL, vrp, max_days=35, n_strikes=31)


FAST = EdgeConfig(n_paths=4000, max_dte=35)


# forecasts and history


def test_trailing_forecast_is_the_sample_vol(hist):
    r = log_returns(hist["close"]).iloc[-21:]
    assert forecast_vol(hist, 21, "trailing") == pytest.approx(r.std(ddof=1) * math.sqrt(252), rel=1e-9)


@pytest.mark.parametrize("method", ["ewma", "har"])
def test_forecasts_find_the_true_vol(hist, method):
    assert forecast_vol(hist, 21, method) == pytest.approx(VOL, rel=0.25)


def test_forecast_ignores_the_future(hist):
    cut = hist.iloc[:600]
    spiked = hist.copy()
    spiked.iloc[600:, 0] *= np.exp(np.random.default_rng(0).normal(0, 0.05, len(hist) - 600)).cumprod()
    assert forecast_vol(cut, 21) == forecast_vol(spiked.iloc[:600], 21)


def test_before_drops_the_snapshot_day_in_new_york_time(hist):
    asof = datetime.combine(hist.index[-1].date(), datetime.min.time(), tzinfo=UTC).replace(hour=2)
    # 02:00 UTC is still the previous evening in New York: that evening's day and everything after is dropped
    assert before(hist, asof).index[-1] == hist.index[-3]
    assert before(hist, asof.replace(hour=20)).index[-1] == hist.index[-2]


def test_schwab_candles_parse():
    ms = int(datetime(2024, 1, 2, 6, tzinfo=UTC).timestamp() * 1000)
    df = parse_schwab_candles(
        {"candles": [{"open": 1, "high": 2, "low": 0.5, "close": 1.5, "volume": 10, "datetime": ms}]}
    )
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index[0] == pd.Timestamp("2024-01-02")


def test_normalize_takes_adjusted_close():
    df = normalize(pd.DataFrame({"Date": ["2024-01-03", "2024-01-02"], "Adj Close": [2.0, 1.0]}))
    assert list(df["close"]) == [1.0, 2.0]


# simulated distribution


def test_simulated_paths_keep_the_start_vol_and_carry(hist):
    d = simulate(hist, 100.0, 21, VOL, n_paths=20_000, seed=1, carry=0.04)
    lr = np.log(d.samples / 100.0)
    assert lr.std() * math.sqrt(252 / 21) == pytest.approx(VOL, rel=0.1)
    assert d.samples.mean() == pytest.approx(100 * math.exp(0.04 * 21 / 252), rel=0.003)


# payoffs


def put_spread():
    exp = date(2024, 7, 19)
    return (
        StrategyLeg(SELL, Right.PUT, 95.0, exp, 1.20, 1.25),
        StrategyLeg(BUY, Right.PUT, 90.0, exp, 0.40, 0.35),
    )


def test_put_spread_max_loss_is_width_less_credit_plus_fees():
    legs = put_spread()
    credit = 1.20 - 0.40
    max_loss, max_gain = _payoff_extremes(legs, credit, 1.30)
    assert max_loss == pytest.approx(500 - 100 * credit + 1.30)
    assert max_gain == pytest.approx(100 * credit - 1.30)
    assert expiry_pnl(legs, credit, np.array([80.0]), 1.30)[0] == pytest.approx(-max_loss)


def test_short_call_has_undefined_risk():
    leg = StrategyLeg(SELL, Right.CALL, 105.0, date(2024, 7, 19), 1.0, 1.05)
    assert _payoff_extremes((leg,), 1.0, 0.65)[0] == math.inf


# scoring


def test_rich_implied_vol_makes_short_vol_positive(hist):
    chain = snapshot(hist, 1.5)
    cfg = EdgeConfig(structures=("iron_butterfly", "short_straddle"), n_paths=4000, max_dte=35)
    ranked = screen(chain, before(hist, chain.asof), cfg)
    flies = [c for c in ranked if c.structure == "iron_butterfly"]
    assert flies and max(c.ev for c in flies) > 0
    assert not any("ATM IV under" in r for c in flies for r in c.reasons)
    straddles = [c for c in ranked if c.structure == "short_straddle"]
    assert straddles and all(not c.passes for c in straddles)  # positive or not, undefined risk never passes
    assert all("undefined risk" in c.reasons for c in straddles)
    assert flies[0].vol_ratio == pytest.approx(1.5, rel=0.3)


def test_cheap_implied_vol_passes_nothing(hist):
    chain = snapshot(hist, 0.9)
    ranked = screen(chain, before(hist, chain.asof), FAST)
    assert ranked
    assert not any(c.passes for c in ranked)
    assert np.median([c.ev for c in ranked]) < 0


def test_iv_gate_blocks_marginal_premium(hist):
    chain = snapshot(hist, 1.05)
    ranked = screen(chain, before(hist, chain.asof), FAST)
    assert all(not c.passes for c in ranked)
    assert any("ATM IV under" in r for c in ranked for r in c.reasons)


def test_history_past_the_snapshot_is_refused(hist):
    chain = snapshot(hist.iloc[:-5], 1.3)
    with pytest.raises(ValueError, match="look-ahead"):
        screen(chain, hist, FAST)


def test_entries_are_at_executable_prices(hist):
    chain = snapshot(hist, 1.3)
    for c in screen(chain, before(hist, chain.asof), FAST)[:20]:
        assert c.entry <= c.entry_mid + 1e-9  # selling at the bid and buying at the ask never beats mid


# backtest and break-even study


def test_backtest_settles_and_reports(tmp_path):
    chains, path = simulate_market(n_days=60, warmup_days=320, vrp_ratio=1.4, seed=2, every=10, n_strikes=21)
    res = run(chains, path[["close"]], BacktestConfig(edge=EdgeConfig(n_paths=2000), min_history_days=250))
    assert res.trades, "a rich-premium synthetic market should trade"
    settled = [t for t in res.trades if t.pnl is not None]
    assert settled
    for t in settled:
        assert t.pnl >= -t.max_loss * t.contracts - 1e-6
        assert t.settle_price == pytest.approx(float(path["close"].loc[: pd.Timestamp(t.expiration)].iloc[-1]))
    text = write_report(res, tmp_path).read_text()
    assert "Synthetic data" in text


def test_break_even_is_near_one_on_a_random_walk():
    h = gbm(n=3000, seed=5)
    cfg = StudyConfig(half_spread_pct=0.0, fees_per_contract=0.0, offsets=(0, 10), multiples=(0.8, 0.9, 1.0, 1.1, 1.2))
    res = vrp_run(h, cfg)
    be = res.breakeven.set_index("offset (days)").loc["all"]
    assert 0.85 < float(be["vs ewma"]) < 1.15
    assert 0.85 < float(be["vs har"]) < 1.15


def test_edge_picks_newest_snapshot_in_a_folder(tmp_path):
    from optarb.cli import _history_file, _latest_snapshot

    folder = tmp_path / "$XSP"
    folder.mkdir()
    for stamp in ("20261201T150000Z", "20261203T150000Z", "20261202T150000Z"):
        (folder / f"$XSP_{stamp}.parquet").write_bytes(b"")
    assert _latest_snapshot(tmp_path).name == "$XSP_20261203T150000Z.parquet"
    assert _latest_snapshot(folder / "$XSP_20261201T150000Z.parquet").name.endswith("20261201T150000Z.parquet")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="optarb start"):
        _latest_snapshot(empty)
    with pytest.raises(SystemExit, match="--history"):
        _history_file(str(tmp_path / "missing.csv"))


def test_edge_default_finds_recordings_from_start_or_collect(tmp_path, monkeypatch):
    from optarb.cli import _latest_snapshot

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="optarb start"):
        _latest_snapshot(None)
    (tmp_path / "data/recorded/$XSP").mkdir(parents=True)
    (tmp_path / "data/recorded/$XSP/$XSP_20261204T150000Z.parquet").write_bytes(b"")
    assert _latest_snapshot(None).name == "$XSP_20261204T150000Z.parquet"
    (tmp_path / "data/live/$XSP").mkdir(parents=True)
    (tmp_path / "data/live/$XSP/$XSP_20261205T150000Z.parquet").write_bytes(b"")
    assert _latest_snapshot(None).name == "$XSP_20261205T150000Z.parquet"
