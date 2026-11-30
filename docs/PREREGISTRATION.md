# Locked rules for the real-chain test

The screener's settings for the test on recorded Schwab chains were fixed on **2026-11-30**, before any
recorded chain was tested. They live in [research/locked_rules.json](../research/locked_rules.json).

SHA-256 of research/locked_rules.json: `463d629de0d0d45f7778bd2f09af033d761248e57f059f51138d74a63f28191a`

`optarb realtest` refuses to run if the file and this hash disagree, and a test in CI checks the same thing,
so any change to the rules shows up as a dated commit to both files.

## What is fixed

- **Strategy:** the defined-risk structures, 5 to 60 days to expiry, short strikes at 0.08 to 0.35 delta,
  IV at least 1.10 times the EWMA forecast, EV that survives realized vol 25% above forecast.
- **Costs:** $0.65 a contract, and every leg filled half a half-spread beyond the bid or ask (`slippage`
  0.5), on entry and exit.
- **Sizing and exits:** 2% of equity at risk per trade, at most 4 open, entries at least 5 days apart, take
  profit at 50% of max gain, stop at 2 times the credit, close with 1 day left.
- **Sample:** only snapshots taken on or after the lock date count. Nothing earlier is used to tune anything.
- **Stress windows:** a trade is counted as a stress trade if the index fell 5% or more over the 5 trading
  days before it closed, and those trades are reported on their own.
- **Pass rule:** out-of-sample mean P&L per settled trade above zero with a t-stat of at least 2, on at
  least 30 settled trades, after commissions and slippage. The result is published whether it passes or not.

## What is published, and what isn't

- Published: [docs/results/real_chain/summary.md](results/real_chain/summary.md) (aggregates only) and
  [docs/results/real_chain/manifest.json](results/real_chain/manifest.json) (a SHA-256 and row count for every
  recorded file, with no prices).
- Kept private, on the recorder's own machine: the recorded chains, the raw Schwab responses and the
  per-trade report, which shows strikes and prices. Schwab's terms bar redistributing its market data, and
  `optarb guard` (run in CI) fails if anything that looks like a recording is committed.
- To check a result: the owner runs `optarb manifest --verify` against the published manifest, then
  `optarb realtest --history <closes.csv>`, which re-checks every file hash and the rules hash before it runs.

## Changing the rules

Edit research/locked_rules.json, set a new `locked_on` date, put the new hash above, and commit both together.
Only snapshots from the new date on count for the new rules.
