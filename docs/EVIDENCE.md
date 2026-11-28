# Which option plays still make money after costs, and how sure we are

This note backs the `optarb edge` screener. It sorts every claim into three bins: what published work
or our own runs on real data support, what is judgment, and what nobody has tested yet. Read it before
trusting a number the screener prints.

## The pick

**Defined-risk premium selling on the broad index, in European cash-settled options (SPX, or XSP at a
tenth the size), only when at-the-money IV is clearly above a vol forecast, and only when the trade
still pays if realized vol comes in 25% above that forecast.** Structures: put credit spreads, call
credit spreads, iron condors and iron butterflies. Held to expiry and cash settled, so there is no
early assignment and no closing spread.

Not recommended for a retail account, on the evidence below: single-stock short vol, earnings straddles,
naked short straddles or strangles, and anything whose edge is smaller than the bid/ask spread.

## 1. Supported

### Index options carry a volatility risk premium; single stocks carry much less

- Carr and Wu (2009) measure variance risk premia from option prices across S&P 500, S&P 100 and Dow
  index options and 35 stocks. The index premia are strongly negative (implied above realized); for
  single stocks they are smaller and vary by name. Review of Financial Studies 22(3), 1311-1341.
  [RePEc](https://ideas.repec.org/a/oup/rfinst/v22y2009i3p1311-1341..html),
  [paper](https://engineering.nyu.edu/sites/default/files/2019-01/CarrReviewofFinStudiesMarch2009-a.pdf).
- Driessen, Maenhout and Vilkov (2009) find the index premium comes mostly from a correlation risk
  premium: implied correlation averaged 39.5% against 32.5% realized, and individual-stock variance risk
  is not priced on average. Journal of Finance 64(3), 1377-1406.
  [RePEc](https://ideas.repec.org/a/bla/jfinan/v64y2009i3p1377-1406.html). The figures above are from
  the [Netspar discussion paper](https://www.netspar.nl/wp-content/uploads/061_Driessen.pdf) version.

This is why the pick is index-only. On a single stock you are mostly selling idiosyncratic vol, which the
literature says is not systematically overpriced.

### Systematic index put writing has earned the premium, gross of costs

- Cboe's PUT index (monthly ATM SPX puts, cash-secured), per Bondarenko's 2019 study for Cboe:
  1986-2018, PUT volatility 9.95% against 14.93% for the S&P 500; VIX averaged 19.3 against 15.1
  realized vol over 1990-2018, a 4.2-point premium.
  [Cboe summary](https://www.cboe.com/insights/posts/white-paper-shows-volatility-risk-premium-facilitated-higher-risk-adjusted-returns-for-put-index).
- Over Feb 2006 to Dec 2015, per CXO's summary of Bondarenko (2016): PUT returned 6.6% a year against
  7.1% for the S&P 500 total return, with volatility 11.5% against 15.1%, Sharpe 0.52 against 0.46, and
  maximum drawdown -33% against -51%.
  [CXO Advisory](https://www.cxoadvisory.com/equity-options/performance-of-cboe-putwrite-indexes).
  These index figures exclude trading costs.
- Israelov and Nielsen (2015) split covered calls into equity, short vol and timing. The short-vol part
  earned about 1.9% a year at a Sharpe near 0.98, with under a tenth of the covered call's risk.
  Financial Analysts Journal 71(6).
  [AQR](https://www.aqr.com/Insights/Research/Journal-Article/Covered-Calls-Uncovered).

Read the Cboe numbers carefully: a put-write index beats the market on risk-adjusted terms, not on raw
return, and it still lost a third of its value once. That is the shape of every trade this screener ranks.

### Bid/ask costs wipe out most single-stock option anomalies

- Goyal and Saretto (2009) sort stocks on the gap between historical and implied vol. Their straddle
  portfolio earns large returns at mid, but per Muravyev and Pearson's summary it falls from 22.7% to
  3.9% a month at the quoted spread. Journal of Financial Economics 94(2), 310-326.
  [RePEc](https://ideas.repec.org/a/eee/jfinec/v94y2009i2p310-326.html). (The after-cost figure is
  secondhand; I didn't read it in the original.)
- Vasquez (2017), on the slope of the IV term structure: 19.6% a month before costs, 5.5% after the
  effective spread, and insignificant at 1.25 times the quoted spread. Journal of Financial and
  Quantitative Analysis 52(6), 2727-2754.
  [RePEc](https://econpapers.repec.org/RePEc:cup:jfinqa:v:52:y:2017:i:06:p:2727-2754_00),
  [summary](https://alphaarchitect.com/equity-term-structure-and-option-returns/).
- Gao, Xing and Zhang (2018): straddles bought in the four days before earnings earn 2.60% over that
  window (t = 13.92), at mid and before costs, and the effect is largest where spreads are widest.
  JFQA 53(6), 2587-2617. [RePEc](https://ideas.repec.org/a/cup/jfinqa/v53y2018i06p2587-2617_00.html).
- Muravyev and Pearson (2020): traders who time their orders pay far less than the quoted spread
  (about 1.3 cents effective against 8.1 cents quoted in their sample), so "after quoted spread"
  overstates costs for a careful trader and understates them for a market order. Review of Financial
  Studies 33(11), 4973-5014. [RePEc](https://ideas.repec.org/a/oup/rfinst/v33y2020i11p4973-5014..html).

The screener assumes you sell at the bid and buy at the ask. Muravyev and Pearson say a patient limit
order can do better; the screener deliberately doesn't count on that.

### Our own run on real index prices: the hurdle is low, the tail is not

`optarb vrp-study` on S&P 500 daily closes, 1999-2018 (the data bundled with the `arch` package, from
Yahoo Finance). Full output: [docs/results/vrp_sp500/report.md](results/vrp_sp500/report.md).
Each month it sells a 21-trading-day ATM straddle priced at IV = m times a vol forecast made from prices
up to that day (EWMA, and HAR for comparison), pays a 1% half-spread per leg and $0.65 per contract per
leg, and settles at expiry.

| Result | EWMA forecast | HAR forecast |
|---|---|---|
| Break-even multiple m (all 859 entries) | 1.00 | 1.03 |
| Break-even by start offset (0, 5, 10, 15 days) | 1.01, 1.00, 1.02, 0.97 | 1.05, 1.02, 1.05, 1.00 |
| Forecast RMSE (vol points) | 7.0 | 7.4 |
| Forecast bias, forecast minus realized (vol points) | +0.2 | -1.6 |
| Months realized came in more than 25% above forecast | 21% | 24% |

At m = 1.20 against EWMA: the mean month made 17% of the premium, the median 28%, and the worst lost 3.9
times the premium (entered Sept 2018, when the forecast was 6.5% vol). Every year from 2001 (after a two-year warmup) to 2018 was
positive on average except 2017; 2001, 2007, 2010 and 2018 were thin. The losses cluster where vol was
lowest going in, not only in the crises: a cheap-looking forecast is when the premium is smallest in
dollars and a normal-sized move hurts most.

EWMA is the screener's default because it had the lower error and almost no bias here. HAR's downward
bias (-1.6 points) makes IV look richer against it than it is.

What this supports: if ATM IV runs a few percent above a decent forecast, a held-to-expiry index straddle
pays its costs over a long sample. What it does not show: that IV was actually that high. The next run
measures that with VIX.

### 35 years on Cboe's free files: the premium was there, the gate helped a little, crashes cost several credits

`optarb public-study` on Cboe's free daily VIX and SPX files, January 1991 to October 2026: 9,010 entry
days, 430 non-overlapping 30-day trades. Each day it sells a 21-trading-day ATM straddle priced at VIX,
and again at 0.9 x VIX, because VIX includes the put skew and so runs above ATM vol. It pays a half-spread
of 1% of premium and settles on the S&P 500 close. The forecast is EWMA on closes up to that day. Run on
GitHub's runners from the free files ([workflow](../.github/workflows/public-study.yml)); what the files
are and what their terms allow is in [DATA.md](DATA.md).

| Straddle priced at | VIX | 0.9 x VIX |
|---|---|---|
| Realized / IV, across the five IV/forecast buckets | 0.77 to 0.85 | 0.85 to 0.93 |
| Mean P&L / credit, all entries (t, non-overlapping) | 0.235 (7.7) | 0.151 (4.6) |
| Entries at IV/forecast >= 1.10 | 0.245 (8.8) | 0.180 (4.0) |
| Entries at IV/forecast < 1.10 | 0.192 (4.3) | 0.099 (3.7) |
| Weakest five years, 2020-2024 (t) | 0.133 (1.5) | 0.038 (0.1) |
| Worst single trade, in credits | -7.8 | -8.8 |

Every five-year period was positive at both prices. The 1.10 gate picked slightly better entries, and
the gap widens once vol is marked down for skew, but entries below the gate were profitable too: the gate
is a filter on size of edge, not the difference between making and losing money.

| Entries opened inside | Mean P&L / credit (VIX, 0.9x) | Share passing the gate | Gated mean P&L / credit |
|---|---|---|---|
| 2008 Lehman, Sep 2008 to mid-Mar 2009 | -0.10, -0.22 | 22%, 4% | 0.05, 0.08 |
| 2018 Q4 selloff | -0.07, -0.19 | 44%, 25% | 0.01, -0.33 |
| 2020 Covid, mid-Feb to Apr 2020 | -0.63, -0.81 | 29%, 17% | -2.69, -4.82 |
| 2022 bear market | 0.01, -0.10 | 51%, 29% | 0.00, 0.21 |

The gate kept most entries out once a crash was under way, because the forecast jumps with realized vol.
It did not keep out the entries made just before: in February 2020 the forecast was calm, IV looked rich
against it, and those trades lost several times their credit. That is the case for defined risk.

Cboe's strategy indexes are real rule-based SPX option strategies, priced by Cboe, gross of retail
costs. Annual figures are from monthly returns; crash falls are from the start of each window.

| Index | Since | Annual return | Annual vol | Max drawdown, peak to trough | 2008 | 2020 |
|---|---|---|---|---|---|---|
| S&P 500 (price) | 1975 | 9.4% | 14.9% | -56.8%, 2007-10 to 2009-03 | -47.0% | -33.6% |
| PUT, one-month ATM put sold | 1991 | 9.2% | 10.7% | -37.1%, 2008-05 to 2009-03 | -34.6% | -28.9% |
| WPUT, the same weekly | 2006 | 4.6% | 9.6% | -28.6%, 2008-09 to 2008-12 | -28.5% | -25.1% |
| BXM, covered call | 2002 | 5.9% | 10.7% | -40.1%, 2007-12 to 2009-03 | -37.0% | -30.2% |
| CNDR, one-month iron condor | 1986 | 5.3% | 7.0% | -19.8%, 1987-07 to 1987-10 | -9.5% | -11.0% |
| BFLY, one-month iron butterfly | 1986 | 3.6% | 10.9% | -54.9%, 2009-12 to 2024-07 | -8.5% | -5.3% |

Two things stand out. The defined-risk indexes fell far less in every crash (CNDR at most 13% in any
window since 1998), which supports the screener's structures. But BFLY slid for 15 years, from 2009 to
2024, with no single crash to blame: an iron butterfly sold every month without a filter lost about half
its value. Entering only when VIX was at least 1.10 times the forecast helped the short-put and
covered-call indexes (PUT 0.8% a month after gated entries, t 3.4, against 0.1%, t 0.3; BXM 0.8% against
0.0%) and made no difference to CNDR (0.4% both) or BFLY (0.3% and 0.2%).

What this supports: the index vol premium existed over 35 years at the 30-day horizon, survived an assumed
spread and a skew haircut, and was positive in every five-year period. What it does not show: what the
screener's own spreads, wings and exits would have made after real bid/ask, because the free files have no
strike-by-strike quotes. That test runs on the recording.

## 2. Judgment

These are choices I made. They are reasonable, but none is proven, and you should change them if you
disagree.

- **The 1.10 IV/forecast gate.** Break-even against EWMA was 1.00 and the forecast is off by about 7 vol
  points a month, so I asked for 10% of room. The level isn't fitted to anything, and the synthetic runs
  below show it doesn't stop forecast-error trades on its own.
- **The 25% vol stress.** Realized beat the forecast by that much in about a quarter of months, so a
  trade that only pays in the other three quarters is a bet on the forecast.
- **Defined risk only.** Naked short straddles have the best EV per trade and the worst tail. On a
  retail account the margin call arrives at the worst moment; capping the loss costs some EV and is
  worth it.
- **Filtered historical simulation for the payoff distribution.** It keeps the fat left tail of real
  returns and today's vol level. A lognormal would make short puts look much better than they are.
- **Carry drift.** Simulated prices grow at r - q, so the equity risk premium isn't counted as option
  edge. `--drift historical` shows how much of a short put's EV is just being long the index.
- **Ranking by annualized EV per dollar of max loss.** It favors short-dated trades. Over many trades
  that is right; on one trade it understates how much a few bad days can hurt.

## 3. Untested

- **Real chains.** Every screener and backtest run so far is on synthetic chains. The first real test is
  recording SPX or XSP chains with `optarb record` and checking each expiry's `IV/forecast` against the
  1.00 hurdle.
- **Live Schwab access.** The `history` command and the chain reader are written against Schwab's
  documented responses and a model-built fixture, but haven't been run against your account.
- **Skew.** The real-data study uses ATM straddles because skew barely moves their price. Put spreads
  and condors depend on the skew, which nothing here has measured.
- **Exits and adjustments.** Every trade is held to expiry. Taking profit at 50%, rolling or stopping out
  are not modeled.
- **Fills.** Bid/ask fills are assumed. Wide or stale quotes, partial fills and slippage on four-leg
  orders are not.
- **Real spreads over years.** The free-data run covers 1991 to 2026, including 2020 and 2022, but with an
  assumed spread and an ATM straddle, not the screener's own structures. Nothing here buys data: the
  real-chain record is the recording, built forward.

## 4. Does the machinery work? Synthetic markets with a known answer

`optarb simulate-market` builds a GJR-GARCH price path with fat tails and prices every chain at a set
multiple of the true conditional vol. If the premium is real (1.25), the screener should make money;
if there is none (1.0 or 0.9), it should trade little and the trades should not be trusted.

These are synthetic. They check the code, not the strategy.

Three seeds per world, 750 trading days each after a 400-day warmup, an entry at most every 5 days,
2% of equity at max loss per trade, $100,000 start. Defaults otherwise, with 5,000 simulated paths.

| World (IV / true expected vol) | Forecaster | Trades | Total P&L by seed | Realized / predicted EV by seed |
|---|---|---|---|---|
| 1.25 (premium) | EWMA | 110, 95, 129 | +$63,033, +$13,409, +$43,188 | 1.01, 0.31, 0.66 |
| 1.0 (none) | EWMA | 46, 26, 56 | -$8,218, +$344, -$14,897 | -0.54, 0.06, -0.89 |
| 0.9 (negative) | EWMA | 26, 5, 26 | -$12,931, -$3,962, -$8,558 | -1.53, -2.49, -1.02 |
| 1.25 (premium) | HAR | 100, 75, 112 | +$18,913, -$6,105, +$36,718 | 0.44, -0.24, 0.69 |
| 1.0 (none) | HAR | 17, 18, 42 | -$1,074, -$9,343, +$14,842 | -0.11, -1.89, 1.16 |
| 0.9 (negative) | HAR | 11, 4, 14 | -$2,070, +$2,745, -$6,147 | -0.29, 3.93, -1.29 |

Rerun a world with (the runs above used 31 strikes per expiry, so numbers will differ a little) `optarb simulate-market --vrp 1.25 --days 750 --seed 1 --out data/sim` and then
`optarb backtest data/sim --history data/sim/history.csv`.

What this shows:

- **With EWMA the machinery tells the worlds apart.** The premium world made money on all three seeds;
  the no-premium and negative worlds lost on five of six. That is the minimum a backtest has to pass.
- **Predicted EV is an upper bound.** Even where a premium really existed, realized P&L ran 31% to 101%
  of what the screener predicted. Taking the best-looking trade each day selects the ones where the
  forecast happened to be low. Size trades as if the EV were half what's printed.
- **The screener still finds trades when there's no edge.** In the no-premium worlds it traded on 4% to
  40% of entry days, because forecast error makes IV look rich some of the time. The 1.10 gate doesn't
  prevent that. Only real chains, compared against the 1.00 hurdle over many months, can say whether
  the premium is there.
- **Three seeds are not enough to trust a t-stat.** The best premium run reached t = 3.0; the others
  were under 2. A real-data backtest needs a few years of chains before its P&L means anything.
- **HAR on close-only data is noisier.** The synthetic history has closes only; HAR does better with
  daily high and low (as on the real S&P data, where it matched EWMA's QLIKE).

Before these runs I found and fixed a flaw in the synthetic market: it priced every expiry at a multiple of
today's spot vol, ignoring that GARCH vol mean-reverts. It now prices each expiry at a multiple of the
expected average vol over its life, so a ratio of 1.0 is fair at every maturity.

### Early exits, on the same kind of synthetic market

A second set, 500 trading days per seed with marks every day, compares holding to expiry with taking
profit at 50% of max gain or closing one day before expiry (`--take-profit 0.5 --exit-dte 1`). Exits are
priced at the executable side, with commissions again. Synthetic, so it checks the exit code and gives a
feel for the effect, nothing more.

| World | Seed | Hold: P&L, realized / predicted | TP 50% + 1 day: P&L, realized / predicted | Median days held (hold, exits) |
|---|---|---|---|---|
| 1.25 | 1 | +$33,845, 1.13 | +$22,034, 0.68 | 18, 14 |
| 1.25 | 2 | +$4,327, 0.23 | +$10,241, 0.45 | 25, 17 |
| 1.25 | 3 | +$4,257, 0.10 | -$12,384, -0.30 | 11, 10 |
| 1.0 | 1, 2, 3 | -$6,272, -$11,805, -$14,492 | not finished | 39, 53, 32 |

- **Exits did not reliably help.** Better on one seed, worse on two. Closing early pays the spread a
  second time, and in a world where the premium is real that cost is about what the exit saves in tail
  losses. A stop at 2x the credit never fired before the take-profit or the 1-day rule on seed 3.
- **The spread of outcomes within one world is the real lesson.** With the same known 1.25 premium, two
  years of trading made anywhere from 0.1x to 1.1x the predicted EV. That is why months of recording can't
  settle the question, and why the 35-year free-data run carries most of the weight on the premium itself.
- **With no premium, holding lost on all three seeds**, as it should.
