# Short-vol break-even study: S&P 500 index, arch package data (Yahoo Finance)

Period 1999-01-04 to 2018-12-31. Horizon 21 trading days. Every forecast uses only
prices up to its own date.

Cost assumptions (inputs, not measurements): half-spread 1.00% of each leg's price,
$0.65 per contract per leg in commissions and fees, no closing cost (held to expiry,
cash settled), zero rate and dividend in the option price.

## 1. How good are the vol forecasts?

| forecast | bias (vol pts) | RMSE (vol pts) | QLIKE | corr | realized / forecast, median | share realized > 1.25x forecast |
|---|---|---|---|---|---|---|
| trailing | -0.002 | 7.546 | 0.458 | 0.743 | 0.981 | 0.262 |
| ewma | 0.197 | 7.032 | 0.352 | 0.765 | 0.950 | 0.207 |
| har | -1.617 | 7.417 | 0.351 | 0.766 | 0.979 | 0.243 |

Bias is forecast minus realized, in vol points. QLIKE is the standard loss for variance forecasts (lower is
better). The last column is how often realized vol beat the screener's default stress.

## 2. How rich does implied vol need to be?

Short ATM straddle, IV set to a multiple of each forecast. Break-even multiple per start offset and forecaster:

| offset (days) | entries | vs ewma | vs har |
|---|---|---|---|
| 0 | 215 | 1.012 | 1.054 |
| 5 | 215 | 0.997 | 1.017 |
| 10 | 215 | 1.015 | 1.048 |
| 15 | 214 | 0.967 | 0.998 |
| all | 859 | 0.997 | 1.029 |

P&L per unit of premium received, all entries, IV as a multiple of the EWMA forecast:

| multiple | mean | median | min | share losing |
|---|---|---|---|---|
| 0.800 | -0.244 | -0.072 | -6.382 | 0.529 |
| 0.850 | -0.172 | -0.009 | -5.948 | 0.505 |
| 0.900 | -0.107 | 0.046 | -5.563 | 0.476 |
| 0.950 | -0.049 | 0.096 | -5.218 | 0.456 |
| 1.000 | 0.003 | 0.141 | -4.908 | 0.424 |
| 1.050 | 0.050 | 0.181 | -4.627 | 0.395 |
| 1.100 | 0.092 | 0.218 | -4.372 | 0.375 |
| 1.150 | 0.131 | 0.251 | -4.138 | 0.355 |
| 1.200 | 0.167 | 0.282 | -3.925 | 0.332 |
| 1.250 | 0.200 | 0.311 | -3.728 | 0.303 |
| 1.300 | 0.230 | 0.337 | -3.547 | 0.284 |
| 1.350 | 0.259 | 0.361 | -3.379 | 0.260 |
| 1.400 | 0.285 | 0.383 | -3.223 | 0.244 |
| 1.450 | 0.309 | 0.404 | -3.077 | 0.226 |
| 1.500 | 0.332 | 0.424 | -2.942 | 0.207 |
| 1.550 | 0.353 | 0.442 | -2.815 | 0.194 |
| 1.600 | 0.373 | 0.459 | -2.696 | 0.185 |
| 1.650 | 0.391 | 0.475 | -2.584 | 0.162 |
| 1.700 | 0.409 | 0.490 | -2.479 | 0.153 |
| 1.750 | 0.426 | 0.505 | -2.380 | 0.140 |
| 1.800 | 0.441 | 0.518 | -2.287 | 0.132 |

## 3. The bad years, at 1.20x the EWMA forecast

| year | entries | mean P&L / premium | worst P&L / premium | share losing |
|---|---|---|---|---|
| 2001 | 48 | 0.074 | -3.631 | 0.375 |
| 2002 | 48 | 0.173 | -1.628 | 0.312 |
| 2003 | 48 | 0.224 | -0.944 | 0.396 |
| 2004 | 48 | 0.153 | -1.545 | 0.396 |
| 2005 | 48 | 0.278 | -0.916 | 0.208 |
| 2006 | 48 | 0.282 | -1.420 | 0.208 |
| 2007 | 47 | 0.093 | -1.276 | 0.489 |
| 2008 | 49 | 0.189 | -2.829 | 0.286 |
| 2009 | 48 | 0.348 | -0.768 | 0.208 |
| 2010 | 48 | 0.082 | -1.593 | 0.375 |
| 2011 | 48 | 0.113 | -2.506 | 0.333 |
| 2012 | 47 | 0.129 | -1.622 | 0.404 |
| 2013 | 48 | 0.149 | -0.891 | 0.354 |
| 2014 | 48 | 0.222 | -1.697 | 0.292 |
| 2015 | 48 | 0.342 | -1.466 | 0.208 |
| 2016 | 48 | 0.281 | -0.909 | 0.271 |
| 2017 | 48 | -0.162 | -2.915 | 0.521 |
| 2018 | 44 | 0.024 | -3.925 | 0.341 |

Worst five entries at 1.20x (forecast is annualized vol; move is |log(S_T / S_0)| over the
21 days):

| date | forecast | move | pnl / premium |
|---|---|---|---|
| 2018-09-27 | 0.065 | 0.092 | -3.925 |
| 2001-08-16 | 0.143 | 0.202 | -3.631 |
| 2017-12-27 | 0.059 | 0.062 | -2.915 |
| 2008-09-10 | 0.248 | 0.303 | -2.829 |
| 2011-07-12 | 0.152 | 0.159 | -2.506 |

## Reading this

The break-even multiple is the ATM IV, divided by the forecast, that a short straddle needed just to pay
the realized path and the assumed costs over this sample. It says nothing about whether implied vol was
actually that high. That needs option data: record chains with `optarb record` and compare each expiry's
`IV/forecast` from `optarb edge` against this hurdle.

The ATM straddle is the cleanest case because skew barely moves its price. Out-of-the-money structures
(put spreads, condors) depend on the skew, which this study can't see.
