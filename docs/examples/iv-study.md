# Real-IV study: ATM straddles sold at the bid, held to expiry

**Synthetic data.** This checks the machinery against a known answer; it is not evidence.

Source: synthetic. 116 trades from 2021-07-15 to 2022-06-02, expiries near 30 days, forecast ewma, commissions $0.65 per contract per leg.

## By IV / forecast

| IV / forecast | trades | mean IV/forecast | realized/IV | win rate | P&L / credit | worst P&L / credit |
|---|---|---|---|---|---|---|
| 0-0.9 | 0 |  |  |  |  |  |
| 0.9-1 | 5 | 0.984 | 0.683 | 1.000 | 0.637 | 0.493 |
| 1-1.1 | 19 | 1.054 | 0.793 | 0.632 | 0.180 | -1.246 |
| 1.1-1.25 | 47 | 1.175 | 0.722 | 0.915 | 0.510 | -0.662 |
| >1.25 | 45 | 1.373 | 0.827 | 0.844 | 0.499 | -0.156 |

## Does the 1.1 gate separate winners?

| set | trades | non-overlapping | mean P&L / credit | t-stat (non-overlapping) | mean IV - realized |
|---|---|---|---|---|---|
| all | 116 | 12 | 0.457 | 3.964 | 0.045 |
| IV/forecast >= 1.1 | 92 | 11 | 0.505 | 4.677 | 0.044 |
| IV/forecast < 1.1 | 24 | 4 | 0.275 | 1.557 | 0.052 |

P&L / credit is per dollar of premium taken in; a straddle's worst case is several times the credit. Realized/IV below 1 means the market's implied vol was above what followed. The t-stat counts only non-overlapping trades.

Median 25-delta skew: 0.022 (put IV minus call IV).
