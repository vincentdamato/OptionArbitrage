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

Short ATM straddle, IV set to a multiple of the HAR forecast. Break-even multiple per start offset:

| offset (days) | entries | break-even multiple |
|---|---|---|
| 0 | 215 | 1.054 |
| 5 | 215 | 1.017 |
| 10 | 215 | 1.048 |
| 15 | 214 | 0.998 |
| all | 859 | 1.029 |

P&L per unit of premium received, all entries:

| multiple | mean | median | min | share losing |
|---|---|---|---|---|
| 0.800 | -0.283 | -0.088 | -7.217 | 0.545 |
| 0.850 | -0.208 | -0.025 | -6.735 | 0.513 |
| 0.900 | -0.142 | 0.031 | -6.306 | 0.487 |
| 0.950 | -0.082 | 0.082 | -5.922 | 0.462 |
| 1.000 | -0.029 | 0.127 | -5.576 | 0.442 |
| 1.050 | 0.020 | 0.168 | -5.264 | 0.418 |
| 1.100 | 0.064 | 0.206 | -4.979 | 0.395 |
| 1.150 | 0.104 | 0.240 | -4.720 | 0.374 |
| 1.200 | 0.141 | 0.271 | -4.482 | 0.348 |
| 1.250 | 0.175 | 0.300 | -4.263 | 0.332 |
| 1.300 | 0.206 | 0.326 | -4.061 | 0.307 |
| 1.350 | 0.235 | 0.351 | -3.874 | 0.289 |
| 1.400 | 0.262 | 0.374 | -3.701 | 0.269 |
| 1.450 | 0.287 | 0.395 | -3.539 | 0.240 |
| 1.500 | 0.311 | 0.415 | -3.388 | 0.225 |
| 1.550 | 0.333 | 0.433 | -3.247 | 0.210 |
| 1.600 | 0.353 | 0.451 | -3.115 | 0.196 |
| 1.650 | 0.373 | 0.467 | -2.990 | 0.178 |
| 1.700 | 0.391 | 0.482 | -2.873 | 0.165 |
| 1.750 | 0.408 | 0.497 | -2.763 | 0.147 |
| 1.800 | 0.424 | 0.511 | -2.659 | 0.140 |

## 3. The bad years, at 1.20x

| year | entries | mean P&L / premium | worst P&L / premium | share losing |
|---|---|---|---|---|
| 2001 | 48 | -0.085 | -3.207 | 0.458 |
| 2002 | 48 | -0.023 | -2.009 | 0.438 |
| 2003 | 48 | 0.186 | -1.027 | 0.396 |
| 2004 | 48 | 0.277 | -1.136 | 0.354 |
| 2005 | 48 | 0.366 | -0.770 | 0.125 |
| 2006 | 48 | 0.385 | -0.841 | 0.146 |
| 2007 | 47 | 0.010 | -1.930 | 0.489 |
| 2008 | 49 | -0.127 | -4.482 | 0.429 |
| 2009 | 48 | 0.117 | -1.558 | 0.375 |
| 2010 | 48 | 0.001 | -1.512 | 0.500 |
| 2011 | 48 | -0.014 | -2.975 | 0.438 |
| 2012 | 47 | 0.109 | -1.571 | 0.383 |
| 2013 | 48 | 0.162 | -0.941 | 0.375 |
| 2014 | 48 | 0.277 | -1.312 | 0.271 |
| 2015 | 48 | 0.238 | -1.430 | 0.271 |
| 2016 | 48 | 0.274 | -0.831 | 0.292 |
| 2017 | 48 | 0.222 | -1.421 | 0.250 |
| 2018 | 44 | 0.171 | -2.185 | 0.273 |

Worst five entries at 1.20x (forecast is annualized vol; move is |log(S_T / S_0)| over the
21 days):

| date | forecast | move | pnl / premium |
|---|---|---|---|
| 2008-09-10 | 0.173 | 0.303 | -4.482 |
| 2001-08-16 | 0.158 | 0.202 | -3.207 |
| 2011-07-12 | 0.134 | 0.159 | -2.975 |
| 2011-07-26 | 0.122 | 0.123 | -2.442 |
| 2008-09-24 | 0.253 | 0.267 | -2.362 |

## Reading this

The break-even multiple is the ATM IV, divided by the HAR forecast, that a short straddle needed just to pay
the realized path and the assumed costs over this sample. It says nothing about whether implied vol was
actually that high. That needs option data: record chains with `optarb record` and compare each expiry's
`IV/forecast` from `optarb edge` against this hurdle.

The ATM straddle is the cleanest case because skew barely moves its price. Out-of-the-money structures
(put spreads, condors) depend on the skew, which this study can't see.
