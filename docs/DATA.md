# Historical SPX and XSP option data

To test the premium screener on more than a few months, it needs years of real option prices: bid and
ask on every strike, once a day, for SPX (and XSP where it exists). This page compares the sources,
names the pick, and shows how to load a purchase.

Checked from the vendors' public pages on 2026-11-28. Prices and terms change; confirm on the page before
buying. "Stated" figures are on the vendor's page; the others are marked.

## Pick: ORATS near-EOD history, $599 one-time

| | |
|---|---|
| What | Every US option, 2007 to now, snapped at 3:46 pm New York: NBBO bid and ask, bid/mid/ask IV, Greeks |
| Price | $599 one-time for the history (stated); $99 a month only if you want new days delivered |
| Format | CSV files from an S3 archive, which has to be downloaded within 14 days of purchase (stated) |
| Licence | internal business use, no redistribution; you may keep the files after you stop paying (stated) |
| Pages | [near-EOD data](https://orats.com/near-eod-data), [history](https://orats.com/university/historical-data), [terms](https://orats.com/terms-conditions) |

Why it wins: 2007 start covers 2008, 2011, 2015, 2018, 2020 and 2022, which is what a short-vol test has
to survive; it has real bid and ask, so the screener's executable pricing works unchanged; the 3:46 pm
snap matches the collector's 15:45 slot; and it is the cheapest of the sources with quotes back that far.

Before paying, download ORATS's free sample and check three things:

1. SPX weeklies (root SPXW) are there, not only the monthly SPX contracts. Their pages don't name SPXW.
2. XSP is there. If not, SPX divided by 10 is a fair stand-in for XSP research (inferred).
3. The columns load: `optarb import-vendor sample.csv --format orats --dry-run` lists what it found and
   what it's missing, and writes nothing.

The catch: for index options ORATS's "stock price" is a forward implied from put-call parity, not the SPX
print. The importer uses it as the underlying and labels the snapshots `orats-forward-underlying`. For the
realized-vol side, use real SPX closes, which are free (Schwab via `optarb history '$SPX'`, or your own).

## The others

| Source | Covers | From | Snapshot | Price for SPX 2010 to now | Licence, in short |
|---|---|---|---|---|---|
| **ORATS near-EOD** | all US options incl. indexes | 2007 | 3:46 pm NBBO, IV, Greeks | $599 one-time (stated) | internal use, keep after you stop |
| Cboe DataShop Option EOD Summary | all OPRA index options | 2012 | 15:45 and EOD NBBO; Calcs adds IV and Greeks | not public; third parties quote about $240 per symbol-year with Calcs | personal or internal use; no transfer |
| historicaloptiondata.com ALLSPX | SPX, SPXW | 1990 | closing bid/ask, IV, Greeks | $849 (stated) | personal, non-commercial |
| IVolatility | indexes | 2005 | EOD, or 1-60 min | $0.40 per ticker-day (stated); about $1,700 for SPX 2010+ (inferred) | personal single use |
| ThetaData | SPX | 2012 for options | EOD to tick | $40-160 a month (stated) | data deleted within 30 days of cancelling |
| Databento OPRA | SPX, SPXW | about 13 years | 1-minute consolidated quotes | usage-based; about $6,100 for 13 years of SPX 1-minute (third party) | historical data needs no licence (stated) |
| Massive (formerly Polygon) | index options | 5+ years on Advanced | quotes on Advanced | $199 a month (stated) | no redistribution |
| QuantConnect (Algoseek) | SPX, SPXW | 2012 | minute bars | free, but only inside their cloud | internal use |
| OptionMetrics IvyDB | all US index options | 1996 | EOD close | institutional; not public | not stated |

Sources: [Cboe EOD](https://datashop.cboe.com/option-quotes-end-of-day-with-calcs),
[Cboe agreement](https://datashopcert.livevol.com/Documents/Historical_Market_Data_Subscriber_Agreement.pdf),
[ORATS vs Cboe](https://orats.com/compare/orats-vs-cboe-datashop),
[ALLSPX](https://www.historicaloptiondata.com/product/allspx-sp-500),
[historicaloptiondata terms](https://historicaloptiondata.com/terms/),
[IVolatility](https://www.ivolatility.com/data-download-intro/),
[ThetaData pricing](https://thetadata.net/pricing), [ThetaData agreement](https://www.thetadata.net/subscriber-agreement),
[Databento OPRA](https://databento.com/catalog/opra/OPRA.PILLAR),
[Databento vs DataShop, third party](https://concretumgroup.substack.com/p/spx-options-database-databento-vs),
[Massive](https://massive.com/options), [Massive terms](https://massive.com/legal/market-data-terms-of-service),
[QuantConnect](https://www.quantconnect.com/data/algoseek-us-index-options),
[OptionMetrics](https://optionmetrics.com/united-states/).

If you'd rather have the exchange's own file, Cboe DataShop's EOD Summary with Calcs is the premium
choice: the official 15:45 NBBO, but only from 2012, with no public price (the cart has to quote it), and
the SPX index price itself needs a separate Cboe licence; without it the importer falls back to Cboe's
own active or implied underlying price. If you want to spend nothing, QuantConnect has SPX minute bars
from 2012 for free, but the data can't leave their cloud, so this code would have to run there.

## What none of the licences allow

None of them lets you share the raw quotes. Publishing your own code and aggregate results (tables,
charts, P&L) without the data is the safe reading for ORATS, Cboe and Massive (inferred from their terms,
not legal advice). That is how this repository is set up: `data/` is ignored by git.

## Loading a purchase

```bash
optarb import-vendor ORATS_*.csv --format orats --tickers SPX,SPXW,XSP --dry-run   # columns only
optarb import-vendor ORATS_*.csv --format orats --tickers SPX,SPXW,XSP --out data/vendor
optarb import-vendor Cboe_*.csv  --format cboe  --tickers SPX,SPXW     --out data/vendor   # DataShop

optarb check-data data/vendor --no-schedule
optarb iv-study data/vendor --symbol '$SPX' --history data/history/SPX.csv --out reports/iv-spx
optarb backtest data/vendor --symbol '$SPX' --history data/history/SPX.csv --take-profit 0.5 --exit-dte 1
```

The importer reads each file in chunks and keeps only the tickers you ask for, so a whole-market daily
file is fine. It writes one snapshot per underlying per day. Where a day lists the same expiry under both
SPX (AM-settled monthly) and SPXW (PM-settled), it keeps SPXW, because the backtest settles on the close.
The column names come from each vendor's documentation and have not been checked against a real file
yet; `--dry-run` on the sample is that check.

`iv-study` is the test the screener's gate rests on: for each day, it sells the 30-day at-the-money
straddle at the bid, settles it at expiry, and groups the results by IV over the vol forecast. If the
gate means anything, trades above 1.10 should earn more per dollar of premium than those below, with a
t-stat on non-overlapping trades. See [EVIDENCE.md](EVIDENCE.md) for what the price-history version of
that test found.
