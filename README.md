# optarb: a cost-aware options premium screener, with the research to check it

[![CI](https://github.com/vincentdamato/OptionArbitrage/actions/workflows/ci.yml/badge.svg)](https://github.com/vincentdamato/OptionArbitrage/actions/workflows/ci.yml)

`optarb` looks for index option trades with positive expected value **after** the bid/ask spread and
commissions, and then tests whether that expected value was real. It is a read-only research tool: it reads
market data and never connects to an account or places an order.

- **Screen** (`edge`): defined-risk SPX and XSP spreads, condors and butterflies, each leg priced at the bid
  or ask, scored by EV under a fat-tailed simulation of the index, kept only if the EV survives realized
  vol coming in 25% above forecast and implied vol is at least 1.10 times the forecast.
- **Test** (`backtest`, `iv-study`, `vrp-study`): walk forward over snapshots with entries, exits and
  assignment; sell straddles at real implied vol and see whether "rich" IV paid; and, on 20 years of price
  history, how rich IV has to be for short vol to break even.
- **Record and import** (`collect`, `check-data`, `import-vendor`): months of scheduled Schwab snapshots
  with a data checker, or purchased end-of-day history from ORATS or Cboe, through the same pipeline.
- **No-arbitrage checks** (`scan`, `study`): the model-free bounds the project started with, and a study of
  how often they really break. See [docs/ARBITRAGE.md](docs/ARBITRAGE.md).

**Where the evidence stands.** The case for the index volatility premium is strong in the literature and
in this repo's own S&P 500 test, but thin at the margin a retail account trades on: against an EWMA
forecast, a 30-day straddle broke even at implied vol of about 1.00x the forecast, 2001-2018. The screener
has not yet been run on real option prices over years. That is the next test, and it needs purchased
history ([docs/DATA.md](docs/DATA.md)). Details, sources and caveats: [docs/EVIDENCE.md](docs/EVIDENCE.md).

## Try it in five minutes (no account needed)

```bash
git clone https://github.com/vincentdamato/OptionArbitrage.git
cd OptionArbitrage
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

optarb demo          # about 3 minutes: synthetic market, screen, backtest with exits, IV study, data check
pytest               # the test suite
```

`optarb demo` builds a synthetic market where implied vol is set at 1.25 times the true vol, so there is a
known premium to find, and runs every stage on it. Everything it writes is labeled synthetic. Example
output, from that run: [screen](docs/examples/edge.txt), [backtest](docs/examples/backtest.md),
[IV study](docs/examples/iv-study.md), [data check](docs/examples/check-data.txt).

## The premium screener

For each expiry `optarb edge` builds put and call credit spreads, iron condors and iron butterflies,
prices every leg at the bid or ask, and then:

1. forecasts vol to expiry from the index's own daily history before the snapshot date (EWMA by default;
   HAR and trailing available);
2. simulates the index at expiry by filtered historical simulation: real standardized returns, rescaled
   to today's vol, with vol updating along the path, so fat tails and clustering come from the data;
3. scores each trade: EV and P(profit) after commissions and fees, expected shortfall in the worst 5%, EV
   again with realized vol 25% higher, and the share of the edge the spread and commissions eat;
4. passes a trade only if EV is positive, stays positive under the stress, costs take under half the
   edge, ATM IV is at least 1.10 times the forecast, and the loss is capped.

Each candidate also shows the IV at its short strikes against the forecast, and each expiry its 25-delta
skew, because a put spread sells skewed put vol, not ATM vol.

```bash
optarb edge data/live/\$XSP/<snapshot>.parquet --history data/history/SPX.csv
```

American (equity and ETF) chains get early-assignment flags, and naked structures can be added with
`--structures` but never pass.

## Testing it

| Command | Question | Data |
|---|---|---|
| `vrp-study` | How rich must IV be, against the forecast, for short vol to break even? | price history only (S&P 500 bundled with `arch`, or your CSV) |
| `iv-study` | When real IV was high against the forecast, did selling it pay? | option snapshots plus daily closes |
| `backtest` | Did the screener's picks make what it predicted, after costs? | option snapshots plus daily closes |

```bash
optarb vrp-study --out reports/vrp                                       # needs pip install -e ".[research]"
optarb iv-study data/vendor --symbol '$SPX' --history data/history/SPX.csv
optarb backtest data/vendor --symbol '$SPX' --history data/history/SPX.csv \
    --take-profit 0.5 --stop-loss 2 --exit-dte 1
```

The backtest takes the best passing trade on each entry day, sizes it to 2% of equity at max loss, and
compares realized P&L with the EV the screener predicted. With exit rules it marks open trades on each
later snapshot at the price they could be closed for (shorts bought back at the ask, longs sold at the
bid, commissions again). On American chains it also treats an in-the-money short leg with almost no time
value left as assigned. `iv-study` counts only non-overlapping trades in its t-stat, because daily
30-day trades share most of their path.

## Getting real data

**Record it.** `optarb collect` snapshots XSP and SPX at 10:00, 12:30 and 15:45 New York on every
trading day, from a cron job, a systemd timer, a launchd agent or a terminal. `optarb check-data` then
flags crossed, delayed, stale or narrow chains, broken parity, and missed slots. Full setup, including
the Schwab developer app and the weekly sign-in: [docs/RECORDING.md](docs/RECORDING.md).

```bash
pip install -e ".[schwab]"
optarb doctor
optarb collect --plan
optarb collect --due            # what cron runs every 5 minutes
optarb check-data data/live
```

**Buy it.** A few months of recording is a handful of independent trades; years of history is what tests
an edge. The comparison of nine sources and the pick (ORATS near-EOD, 2007 to now, $599 one-time) are in
[docs/DATA.md](docs/DATA.md). `optarb import-vendor` loads ORATS and Cboe DataShop files into the same
snapshots, with a `--dry-run` that checks the columns first.

Recorded and bought data stay on your machine: `data/` and `reports/` are in `.gitignore`, because
exchange data usually can't be redistributed. Share the reports, not the quotes.

## Commands

| Command | Does |
|---|---|
| `demo` | everything end to end on a synthetic market |
| `edge` | rank premium trades on one snapshot by EV after costs |
| `backtest` | walk-forward test of the screener, with optional exits and assignment |
| `iv-study` | ATM straddles at real IV, grouped by IV / forecast |
| `vrp-study` | break-even vol premium from price history |
| `collect` | scheduled recording (`--due`, `--forever`, `--plan`) |
| `check-data` | data-quality and schedule checks on a snapshot folder |
| `import-vendor` | ORATS or Cboe DataShop end-of-day files to snapshots |
| `history` | daily bars from Schwab to CSV |
| `doctor` | Schwab setup check, without printing any secret |
| `record`, `session` | ad hoc recording, and recording plus the arbitrage study |
| `scan`, `forwards`, `greeks`, `study` | no-arbitrage checks, implied forwards, IV and Greeks, the arbitrage study |
| `simulate-market`, `simulate`, `sample` | synthetic data for tests and demos |

`optarb <command> --help` lists every option.

## Layout

```
optarb/
  strategies.py    premium structures, skew, cost-aware EV scoring and the screen
  forecast.py      EWMA, HAR and trailing vol forecasts
  distribution.py  filtered historical simulation of the price at expiry
  backtest.py      walk-forward backtest with exits and early assignment
  iv_study.py      straddles at real IV, grouped by IV / forecast
  vrp_study.py     break-even vol premium on price history
  collect.py       scheduled recording: slots, retries, log, history pull
  datacheck.py     snapshot and schedule checks
  tradingcal.py    NYSE holidays and early closes, no data file needed
  vendors.py       ORATS and Cboe DataShop importers
  simmarket.py     synthetic GARCH market with a known vol premium
  arbitrage.py     the no-arbitrage checks, executable pricing, costs
  forwards.py      implied forward and discount factor per expiry
  pricing.py       BSM, Black-76, CRR American, Greeks, implied vol
  greeks.py        IV and Greeks per quote, surface summary, vendor comparison
  study.py         the arbitrage study and report
  models.py, snapshot.py, store.py, history.py, smile.py, volatility.py
  cli.py           the optarb command line
  providers/       Schwab (read-only), recorded-JSON replay, synthetic
deploy/            cron, systemd, launchd and env-file examples for the collector
docs/              EVIDENCE, DATA, RECORDING, ARBITRAGE, examples/, results/
tests/             pytest suite, run in CI on Python 3.11, 3.12 and 3.13
app.py             Streamlit dashboard for the arbitrage checks (pip install -e ".[app]")
```

## Not advice

This is research software. Nothing here is a recommendation to trade. Short-volatility trades make small
gains most months and can lose many months of gains in one; a defined-risk spread caps the loss per trade,
not the number of trades that can lose together.

## License

MIT. See [LICENSE](LICENSE).
