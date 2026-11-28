# Recording SPX and XSP chains for months

`optarb collect` takes a snapshot of each symbol at fixed New York times on every trading day, once per
slot, and pulls the day's SPX bars after the close. It only reads market data. This page is the whole
setup, from the Schwab developer app to a check that the data is clean.

What a few months of recording is for, and what it isn't: three months is about 63 trading days, which
is two or three non-overlapping 30-day trades. That is far too few to tell whether the premium screener
makes money. Recording is for checking the live pipeline, seeing real spreads and fills at your times of
day, and building a forward record nobody can say was cherry-picked. The premium itself is tested on 35
years of Cboe's free VIX and strategy-index files (see [DATA.md](DATA.md)); only the recording can test the
screener's own spreads on real quotes, and that record grows from the day you start.

## 1. Check the Schwab developer app

You need a Schwab brokerage login and a developer app with market data access. If you're not sure the app
you made earlier still works:

1. Sign in at [developer.schwab.com](https://developer.schwab.com) and open **Dashboard**, then **Apps**.
2. Look at the app's status:
   - **Ready For Use**: good. Open the app and copy the **App Key** and **Secret**.
   - **Approved - Pending**: Schwab hasn't finished approving it. Wait; it usually takes a few business days.
   - Not listed, or anything else: create a new one (next step).
3. To create one: **Create App**, pick the **Market Data Production** API product, and set the callback
   URL to exactly `https://127.0.0.1:8182`. If the form also asks for Accounts and Trading Production,
   that's allowed, but optarb never calls those endpoints. Wait for **Ready For Use**.
4. Open the app and check its callback URL is exactly `https://127.0.0.1:8182` (no trailing slash). If
   it's something else, set `SCHWAB_CALLBACK_URL` to match it.

## 2. Install and sign in once

```bash
pip install -e ".[schwab]"
cp deploy/optarb.env.example ~/.optarb.env && chmod 600 ~/.optarb.env   # then put your key and secret in it
set -a && . ~/.optarb.env && set +a

optarb doctor                              # yes/no checks; never prints a secret
optarb record '$XSP' --login --count 1     # opens the browser: sign in to Schwab and approve
```

After you approve, the browser lands on `https://127.0.0.1:8182/...` with a certificate warning. That is
expected: schwab-py reads the code from that address and saves a token to `~/.schwab/token.json`. One
snapshot then lands in `data/recorded/$XSP/`.

## 3. Check the schedule, then run it

```bash
optarb collect --plan
# $XSP, $SPX at 10:00, 12:30, 15:45 New York on trading days, out to 70 days, 150 strikes a side, into data/live
# next slot: Mon 2026-11-30 10:00 New York
```

Then pick one way to run it. The collector itself skips weekends, exchange holidays and slots after an
early close, so the scheduler can simply call it every 5 minutes:

| Machine | File | Install |
|---|---|---|
| Linux, macOS (cron) | [`deploy/crontab.txt`](../deploy/crontab.txt) | `crontab -e`, paste the lines, fix the path |
| Linux (systemd) | [`deploy/optarb-collect.service`](../deploy/optarb-collect.service) and [`.timer`](../deploy/optarb-collect.timer) | see the comments at the top |
| macOS (launchd) | [`deploy/com.optarb.collect.plist`](../deploy/com.optarb.collect.plist) | see the comment at the top |
| Anything, left open | none | `optarb collect --forever` in a terminal or `tmux` |

The machine has to be awake at 10:00, 12:30 and 15:45 New York. A laptop that sleeps misses slots; an
always-on desktop, a home server or a small cloud VM is better.

Defaults and why:

- **Times** 10:00, 12:30 and 15:45. 15:45 is the snapshot time most end-of-day option data uses, so your
  recording follows the usual convention. Change with `--times 10:00,15:45`.
- **Strikes** 150 a side, **expiries** out to 70 days, fetched in **14-day windows**: wide enough to reach
  the 10% out-of-the-money wings on SPX's 5-point strikes, split up because a full SPX chain in one request
  can be bigger than Schwab returns.
- **Retries** 3, with 30 s and 60 s waits. A lapsed sign-in is not retried; the log says so.
- **History** after the close, SPX daily bars into `data/history/SPX.csv`, for the vol forecast.

Every attempt goes into `data/live/_log/collect.jsonl`, one JSON line each, so a failure is never silent.

## 4. Sign in again every week

Schwab's refresh token lasts 7 days, and only a browser sign-in renews it. So once a week:

```bash
optarb doctor                              # "signed in 6.2 days ago" means do it today
optarb record '$XSP' --login --count 1
```

If it lapses, the collector logs `"auth": true` errors and prints the sign-in hint, and the slots in
between are lost. A weekly calendar reminder is the simplest fix.

## 5. Check the data

```bash
optarb check-data data/live                       # everything so far
optarb check-data data/live --since 2026-12-01    # one stretch
```

It reads every snapshot and reports, with counts and the worst examples:

| Check | Level | Means |
|---|---|---|
| unreadable, empty, underlying, one-sided | error | the snapshot can't be used |
| crossed | error above 5%, warn above 0.5% | bids above asks: a bad feed or a fast market |
| negative | error | a broken price |
| delayed | warn | Schwab marked the quotes delayed (no real-time entitlement) |
| stale | warn | the median quote is more than 15 minutes older than the snapshot |
| outside-session | warn | taken outside the regular session |
| short-expiries, narrow-strikes | warn | the chain doesn't reach 30 days, or 90%-105% of spot |
| forward, parity | warn | calls and puts don't agree on a forward: stale or one-sided quotes |
| missing-slot, duplicate-slot | warn | a scheduled slot has no snapshot, or two |
| history missing / behind | warn | the daily SPX bars haven't kept up |

It exits 1 when there's an error (2 when there's nothing to check), so it can run from cron too; add
`--strict` to fail on warnings as well. The cron example runs it nightly into
`data/live/_log/check.txt`.

## 6. Use what you recorded

```bash
optarb edge data/live/\$XSP/<latest>.parquet --history data/history/SPX.csv     # today's screen
optarb backtest data/live --symbol '$XSP' --history data/history/SPX.csv --take-profit 0.5 --exit-dte 1
optarb iv-study data/live --symbol '$SPX' --history data/history/SPX.csv
```

`data/` stays out of git (`.gitignore`). Exchange data usually can't be redistributed, so share reports,
not snapshots.
