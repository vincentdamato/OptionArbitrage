# Historical data, free only

The project runs on data that costs nothing and needs no account beyond the Schwab login you already
have. There are three feeds:

| Feed | What | From | Needs |
|---|---|---|---|
| **Cboe's public index files** | VIX, VIX9D, VIX3M, VVIX, SKEW, and the strategy benchmark indexes PUT, WPUT, BXM, BXMD, CNDR, BFLY, CLL, PPUT | VIX 1990; strategy indexes 1986 to 2008 | nothing: `optarb fetch-public` |
| **S&P 500 closes** | daily index closes, for the vol forecast and to settle trades | 1999 (bundled with `arch`), then Cboe's or FRED's files | nothing; or `optarb history '$SPX'` with Schwab |
| **Your own recording** | full SPX and XSP chains with bid and ask, three times a day | the day you start | the Schwab sign-in, see [RECORDING.md](RECORDING.md) |

Checked on Cboe's VIX historical data page on 2026-11-28: the daily files are linked from
[cboe.com](https://www.cboe.com/tradable-products/vix/vix-historical-data/) and served from
`cdn-api.cboe.com/api/global/us_indices/daily_prices/<NAME>_History.csv`. The strategy index files use the
same address pattern. Every report ends with the list of files it loaded and their date ranges.

```bash
optarb fetch-public                              # writes data/public/<NAME>.csv and lists what loaded
optarb public-study                              # writes reports/public/report.md
optarb public-study --atm-ratio 0.9              # ATM vol at 90% of VIX, to allow for skew
optarb public-study --spx data/history/SPX.csv   # your own S&P 500 closes, e.g. from Schwab
```

The study also runs on GitHub's runners (`.github/workflows/public-study.yml`), which keep only the
reports. Results so far are in [EVIDENCE.md](EVIDENCE.md).

## What the free history can and can't test

Free data has no strike-by-strike bid and ask for past days. What it does have is the market's own
30-day implied vol (VIX, computed by Cboe from SPX quotes) and the returns of real rule-based SPX option
strategies (Cboe's indexes, priced by Cboe from SPX options).

| Question | Free history | Real chains (your recording) |
|---|---|---|
| Was 30-day implied vol above what followed, and by how much? | yes, since 1990 | yes |
| Did implied vol high against the forecast pay more (the 1.10 gate)? | yes, on VIX | yes, on ATM IV |
| How did short premium do in 2008, 2011, 2015, 2018, 2020, 2022? | yes: a straddle proxy and Cboe's PUT, CNDR, BFLY | only from the day you start |
| What did the spread cost? | no: an assumed share of premium | yes |
| Skew at the screener's short strike? | no: VIX includes the skew; SKEW is tail-only | yes |
| The screener's actual spreads, wings and exits? | no | yes |

So the free test can show whether the premium is there and how it behaves in a crash, and it can rule a
strategy out. It can't prove the screener's specific trades pay after real spreads. That part comes from
the recording, which builds a real-chain record forward from the day it starts.

## What the terms allow

Cboe's VIX page furnishes the files "for the convenience of site visitors" without warranty, and its
index fact sheets say the index content may not be redistributed or stored in a database without
Cboe's consent. FRED's S&P 500 series is S&P Dow Jones data. The safe reading is personal research: keep
the files on your machine (`data/` is ignored by git) and share reports, not the data (inferred from
their pages, not legal advice).

## If you already have vendor files

`optarb import-vendor` reads ORATS and Cboe DataShop end-of-day files into the same snapshots, so anyone
who already has such files can run `backtest` and `iv-study` on them. Nothing in this project needs them.
