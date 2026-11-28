# Demo backtest

**Synthetic data.** This run tests the machinery against a known answer. It is not evidence that the strategy makes money.

| | |
|---|---|
| source | synthetic |
| entry days seen | 98 |
| entry days with a passing trade | 37 |
| trades settled | 34 |
| trades open at end | 3 |
| win rate | 0.7647 |
| total P&L $ | 6,717 |
| mean P&L per trade $ | 198 |
| worst trade $ | -1,884 |
| best trade $ | 2,802 |
| predicted EV, sum $ | 9,669 |
| realized / predicted | 0.6947 |
| ending equity $ | 106,717 |
| max drawdown (settled) | -0.0453 |
| median days held | 16 |
| exits: days left | 13 |
| exits: take profit | 21 |
| mean P&L t-stat | 1.1252 |

Equity is marked only when trades settle, so the drawdown above understates the drawdown inside trades.
Realized / predicted near 1 over many trades means the screener's EV is calibrated; well below 1 means the model is too generous.

Trades: `trades.csv` (37 rows). Settled equity: `equity.csv`.
