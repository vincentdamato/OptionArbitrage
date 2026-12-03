# The pricing layer: our own, from public methods

Everything here is computed from the bid and ask on your own Schwab chains with methods published in the
open literature. No vendor's data, smoothed surfaces or model outputs are used or needed.

| Step | What it does | Code | Source |
|---|---|---|---|
| Forward and discount factor | weighted fit of call minus put on strike per expiry: C − P = DF·(F − K) | `forwards.py` | put-call parity, Stoll (1969); Cboe uses the same parity forward for VIX |
| Implied vol | Black-76 on the forward, at the bid, mid and ask of each out-of-the-money quote | `pricing.py`, `surface.slice_data` | Black (1976) |
| Per-expiry smile | raw SVI on total variance w(k) = iv²T, k = ln(K/F), weighted by 1/spread², kept to a + bσ√(1−ρ²) ≥ 0 | `surface.fit_svi` | Gatheral (2004) |
| Butterfly check | density g(k) = (1 − k w′/2w)² − (w′²/4)(1/w + 1/4) + w″/2 ≥ 0, on quoted strikes and on k from −1 to 1 | `surface.density_g` | Gatheral & Jacquier (2014), section 2 |
| Calendar check | w(k, T₂) ≥ w(k, T₁) for every k when T₂ > T₁ | `Surface.calendar_min_gap` | Gatheral & Jacquier (2014), section 2 |
| Whole surface | SSVI, w = θ/2 (1 + ρφk + √((φk + ρ)² + 1 − ρ²)), power-law φ = η / (θ^γ (1+θ)^(1−γ)), θ from each expiry's ATM point and made non-decreasing | `surface.fit_ssvi` | Gatheral & Jacquier (2014), section 4 |
| No-arbitrage guarantee | γ ≤ 1/2, η(1+\|ρ\|) ≤ 2 and θ non-decreasing give a surface free of static arbitrage; the fit is parametrized so these hold by construction | `surface.fit_ssvi` | Gatheral & Jacquier (2014), Theorems 4.1 and 4.2 and the power-law case in section 4 |
| Smoothed IV and skew | ATM vol, dIV/dk at the money, and the 25-delta risk reversal (put vol minus call vol, forward delta) read off the surface | `surface.atm_skew`, `surface.risk_reversal_25d` | standard definitions |
| Fills | buy at ask + s·half-spread, sell at bid − s·half-spread; s = 0 fills at the quote, s < 0 inside it | `strategies.fill_price`, `--slippage` | Muravyev & Pearson (2020) on fills inside the quoted spread |

SSVI is the surface the rest of the package reads, because it is arbitrage-free by construction. SVI is
reported alongside as the closer fit for each expiry; it usually sits inside the bid and ask but can break
the butterfly condition far from the quoted strikes, which is why the report shows both checks.

```bash
optarb surface data/recorded/'$XSP'/<snapshot>.json     # writes reports/surface/report.md
optarb backtest ... --slippage 0.25                     # pay a quarter of the half-spread beyond each quote
```

The report lists, per expiry: forward, quote count, ATM vol, skew, 25-delta risk reversal, each fit's error
in vol points and share of strikes inside the bid and ask, and whether each fit passes the butterfly and
calendar checks.

## What it can't do

- American-style single-stock options: the surface uses European index options (SPX, XSP) only, where
  Black-76 on the parity forward is exact. American quotes are skipped.
- Dividends and rates come out of the parity fit per expiry; a chain with too few two-sided pairs near the
  money gets no forward and is skipped (the report lists what was skipped and why).
- A single SSVI shape for all expiries is coarse at short dates: expect it to miss the bid and ask by a
  vol point or so where SVI doesn't. That is the price of the guarantee.

## References

- Black, F. (1976). The pricing of commodity contracts. *Journal of Financial Economics* 3(1–2), 167–179.
- Stoll, H. R. (1969). The relationship between put and call option prices. *Journal of Finance* 24(5),
  801–824.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to
  the valuation of volatility derivatives. Global Derivatives & Risk Management, Madrid.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14(1),
  59–71. [arXiv:1204.0646](https://arxiv.org/abs/1204.0646).
- Muravyev, D. and Pearson, N. D. (2020). Options trading costs are lower than you think. *Review of
  Financial Studies* 33(11), 4973–5014.
- Cboe. VIX Index methodology (white paper), for the parity forward per expiry.
