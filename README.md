# OptionArbitrage

[![CI](https://github.com/vincentdamato/OptionArbitrage/actions/workflows/ci.yml/badge.svg)](https://github.com/vincentdamato/OptionArbitrage/actions/workflows/ci.yml)

**It finds S&P 500 index option trades that still make money after you pay the bid/ask spread, and it
checks whether that edge was ever real.** It reads market data from your own Schwab login and never places
an order.

- **Screen:** ranks SPX and XSP credit spreads, iron condors and butterflies by expected value after costs.
- **Record:** saves real option chains three times a day, so you build your own history.
- **Check:** tests the idea on 35 years of free Cboe data, and on your recordings under rules locked in advance.

## Quick start

You need Python 3.11 or newer and a free Schwab developer app with Market Data access
([how to set one up](docs/RECORDING.md#1-check-the-schwab-developer-app), about 5 minutes).

**1. Install** (copy and paste the whole block):

```bash
git clone https://github.com/vincentdamato/OptionArbitrage.git
cd OptionArbitrage
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[schwab]"
```

**2. Sign in and record your first chain:**

```bash
optarb start
```

It asks for your App Key and Secret once (saved only on your computer), opens Schwab's sign-in page, and
records one XSP chain. After you approve, a certificate warning on `127.0.0.1` is normal.

**3. Leave it recording:**

```bash
optarb collect --forever
```

It saves SPX and XSP chains at 10:00, 12:30 and 15:45 New York on trading days. Keep the computer awake.
To run it in the background instead, use the scheduler line `optarb start` prints.

**4. See today's best trades:**

```bash
optarb edge
```

It uses your newest XSP chain and lists the trades that pass, with EV, chance of profit and worst case.

**Every week:** Schwab's sign-in lasts 7 days. Run `optarb start` again (it only opens the browser when it
needs to), then restart `optarb collect --forever`.

**Just want to look first?** `pip install -e ".[dev]"` and `optarb demo` runs everything on a made-up
market in about 3 minutes, with no account.

## What the research found

On Cboe's free data, 1991 to 2026, selling 30-day S&P 500 vol at VIX
earned about 0.24 of the premium per trade after an assumed spread (t 7.7 on 430 non-overlapping trades),
and still about 0.15 with vol marked down 10% for skew. The 1.10 gate added a little, and it does not
protect against a fast crash: entries it let into February 2020 lost several times their credit, which is
why the screener only trades defined risk. The free data can't price the screener's own spreads, so the
real-chain test runs forward on your recording. Details, sources and caveats:
[docs/EVIDENCE.md](docs/EVIDENCE.md) and [docs/DATA.md](docs/DATA.md).

![Results: mean P&L per credit for the short S&P 500 straddle, 1991-2026, and max drawdown of Cboe's strategy indexes](docs/img/results.svg)

| Result (Cboe free data, Jan 1991 to Oct 2026) | At VIX | At 0.9 x VIX |
|---|---|---|
| Short 30-day straddle, mean P&L per $1 of credit, all 430 trades (t) | 0.235 (7.7) | 0.151 (4.6) |
| Same, entries with IV at least 1.10 times forecast (t) | 0.245 (8.8) | 0.180 (4.0) |
| Same, weakest five years, 2020 to 2024 (t) | 0.133 (1.5) | 0.038 (0.1) |
| Worst single trade, in credits | -7.8 | -8.8 |
| Gated entries opened mid-February to April 2020, in credits | -2.7 | -4.8 |

| Cboe index | Annual return | Max drawdown |
|---|---|---|
| S&P 500 | 9.4% | -56.8% |
| PUT (short put) | 9.2% | -37.1% |
| CNDR (iron condor) | 5.3% | -19.8% |
| BFLY (iron butterfly) | 3.6% | -54.9% |

The pricing layer (`optarb surface`) on a synthetic chain with a known 18% vol: the fitted ATM IV came back
at 18.0 to 18.2% on all 9 expiries, raw SVI stayed inside the bid/ask on 95 to 100% of strikes, and both
fits passed the calendar check. That is a test of the code, not a market result; see
[docs/PRICING.md](docs/PRICING.md).

Past results, and results on synthetic data, do not predict future returns. Read [Disclaimer](#disclaimer)
before using any of this.

## How it works

Everything below is detail. The short version: [what each command does](#commands),
[how the screener scores a trade](#the-premium-screener), [how the tests work](#testing-it), and
[how your data stays private](#getting-real-data).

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
optarb edge                                           # newest XSP chain you recorded
optarb edge data/live/\$SPX --history my_closes.csv   # newest SPX chain, your own closes
```

American (equity and ETF) chains get early-assignment flags, and naked structures can be added with
`--structures` but never pass.

## Testing it

| Command | Question | Data |
|---|---|---|
| `public-study` | Did VIX above the forecast earn the premium since 1990, and what happened in each crash? | Cboe's free VIX and strategy-index files, S&P 500 closes |
| `vrp-study` | How rich must IV be, against the forecast, for short vol to break even? | price history only (S&P 500 bundled with `arch`, or your CSV) |
| `iv-study` | When real IV was high against the forecast, did selling it pay? | option snapshots plus daily closes |
| `backtest` | Did the screener's picks make what it predicted, after costs? | option snapshots plus daily closes |

```bash
optarb vrp-study --out reports/vrp                                       # needs pip install -e ".[research]"
optarb fetch-public && optarb public-study                               # free files, no account
optarb iv-study data/live --symbol '$SPX' --history data/history/SPX.csv
optarb backtest data/live --symbol '$SPX' --history data/history/SPX.csv \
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

Each user signs in with their own Schwab developer account and app. The repo ships no keys or tokens, the
Schwab commands refuse to run without the user's own `SCHWAB_API_KEY` and `SCHWAB_APP_SECRET`, and the token
stays in that user's home folder with 600 permissions. Anyone you share the code with signs up for their own
at [developer.schwab.com](https://developer.schwab.com).

```bash
pip install -e ".[schwab]"
optarb doctor
optarb collect --plan
optarb collect --due            # what cron runs every 5 minutes
optarb check-data data/live
```

**Download the free history.** `optarb fetch-public` saves Cboe's daily VIX, VIX9D, VIX3M, VVIX, SKEW,
SPX and strategy-index files (PUT, WPUT, BXM, BXMD, CNDR, BFLY, CLL, PPUT), with FRED as a fallback for
VIX and the S&P 500. `optarb public-study` runs the history test on them. The same test runs on GitHub's
runners from `.github/workflows/public-study.yml`. What the free files can and can't test, and what their
terms allow: [docs/DATA.md](docs/DATA.md).

**Keep the real data private, and still let people check the results.** Schwab's terms bar
redistributing its market data, so recordings stay on your machine (`data/` and `reports/` are in
`.gitignore`) and `optarb guard`, run in CI, fails if anything that looks like a recording is committed. What
gets published is aggregates and fingerprints:

- `optarb manifest` writes a SHA-256 and row count for every recorded file, with no prices, to
  `docs/results/real_chain/manifest.json`. `optarb manifest --verify` proves later runs used the same files.
- The real-chain test's settings were locked on 2026-11-30, before any recorded chain was tested, with a pass
  rule fixed in advance: [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md).
- `optarb realtest --history closes.csv` checks the rules hash and the manifest, tests only snapshots taken
  after the lock date with fills beyond the real bid and ask, splits out stress windows, and writes
  `docs/results/real_chain/summary.md` (aggregates only). The per-trade report, with strikes and prices,
  stays in `reports/realtest`.
- Default exits: take profit at 50% of max gain, stop at 2x the credit, close with 1 day left, slippage 0.5.
  To use your own, lock them first with `optarb lock-rules <name> --take-profit 0.6 --stop-loss 3`, which
  makes a new dated rule set with its own hash; it counts only recordings from that day on. Exit flags on
  `realtest` without a lock give a private, exploratory run and no public summary.

## Commands

| Command | Does |
|---|---|
| `demo` | everything end to end on a synthetic market |
| `edge` | rank premium trades on your newest chain (or one you name) by EV after costs |
| `backtest` | walk-forward test of the screener, with optional exits and assignment |
| `iv-study` | ATM straddles at real IV, grouped by IV / forecast |
| `vrp-study` | break-even vol premium from price history |
| `fetch-public` | download Cboe's free VIX, SPX and strategy-index files (FRED as fallback) |
| `public-study` | the history test on those files: premium, gate, five-year periods, crashes |
| `collect` | scheduled recording (`--due`, `--forever`, `--plan`) |
| `check-data` | data-quality and schedule checks on a snapshot folder |
| `manifest`, `realtest` | fingerprints of your recordings, and the locked real-chain test |
| `lock-rules` | lock your own exits as a new dated rule set with its own hash |
| `guard` | fail if raw market data or a file over 1 MB is tracked in git |
| `import-vendor` | load end-of-day option files you already have (ORATS or Cboe DataShop layout) |
| `history` | daily bars from Schwab to CSV |
| `start` | first Schwab run, and the weekly re-sign-in: your own key and secret, the sign-in, one snapshot, the scheduler line |
| `surface` | arbitrage-free vol surface (SVI per expiry, SSVI overall) on one snapshot: [docs/PRICING.md](docs/PRICING.md) |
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
  public.py        free Cboe and FRED files, and the history test on them
  collect.py       scheduled recording: slots, retries, log, history pull
  datacheck.py     snapshot and schedule checks
  tradingcal.py    NYSE holidays and early closes, no data file needed
  vendors.py       importer for end-of-day option files you already have
  simmarket.py     synthetic GARCH market with a known vol premium
  arbitrage.py     the no-arbitrage checks, executable pricing, costs
  forwards.py      implied forward and discount factor per expiry
  surface.py       SVI and SSVI vol surface with butterfly and calendar checks, ATM skew, 25d risk reversal
  credentials.py   each user's own Schwab key, secret and token, kept out of the repo
  integrity.py     raw-data guard, data manifest, locked rules and the real-chain test summary
  setup_run.py     `optarb start`, the one-command first run
  pricing.py       BSM, Black-76, CRR American, Greeks, implied vol
  greeks.py        IV and Greeks per quote, surface summary, vendor comparison
  study.py         the arbitrage study and report
  models.py, snapshot.py, store.py, history.py, smile.py, volatility.py
  cli.py           the optarb command line
  providers/       Schwab (read-only), recorded-JSON replay, synthetic
deploy/            cron, systemd, launchd and env-file examples for the collector
docs/              the project website (index.html), EVIDENCE, DATA, RECORDING, PRICING, PREREGISTRATION, ARBITRAGE, examples/, results/
research/          locked_rules.json (default rule set) and rules/ (exit sets you lock)
tests/             pytest suite, run in CI on Python 3.11, 3.12 and 3.13
app.py             Streamlit dashboard for the arbitrage checks (pip install -e ".[app]")
```

## Disclaimer

- **Not investment advice.** optarb is research and education software. Nothing in this repository is a
  recommendation to buy or sell any security or option, and the authors are not acting as your adviser.
- **Read-only.** It reads market data and never connects to a brokerage account, places an order or moves
  money. Any trade you make is your own decision, made elsewhere.
- **Results don't predict returns.** The studies use historical and synthetic data, assumed spreads and
  simplified fills. Real fills, skew, margin and taxes can make a trade that tested well lose money.
  Short-volatility trades make small gains most months and can lose many months of gains in one; a
  defined-risk spread caps the loss per trade, not the number of trades that can lose together.
- **Your data, your terms.** Each user brings their own Schwab developer account and is responsible for
  following Schwab's API terms and the terms of any data source they use. The repository ships no keys
  and no licensed data.
- **No warranty.** The software is provided as is, under the MIT license; see [LICENSE](LICENSE).

## License

MIT. See [LICENSE](LICENSE).

Built by Vincent Damato with help from Claude, an AI coding assistant, which wrote much of the code and
documentation under his direction.
