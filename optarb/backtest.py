"""Walk-forward backtest of the premium screener over a series of recorded snapshots.

On each entry day the screener sees only that day's chain and the price history *before* that day, takes
the best passing candidate, sizes it so its max loss is ``risk_per_trade`` of current equity, and holds it
to expiry. Each position settles on the underlying's closing price on the expiry date, from the history,
at intrinsic value (cash settlement, as for SPX and XSP PM-settled options). Commissions and fees come
off at entry, and every leg was filled at the bid or the ask, never at mid.

Two numbers matter more than the P&L itself:

* **Predicted vs realized.** Every trade carries the EV the screener predicted when it took it. If the sum
  of realized P&L runs well below the sum of predicted EV over many trades, the model behind the score is
  too generous, whatever the P&L says.
* **Number of trades.** A short-premium book makes small gains most months and gives a lot back in a few.
  Fewer than a few dozen independent trades can't tell skill from not having met the bad month yet.

What it does not model: exits before expiry, rolling, early assignment (so American chains are skipped
unless you allow them), margin calls between entry and expiry, and mark-to-market drawdowns inside a trade.
The equity curve is marked only when trades settle, so its drawdown understates the drawdown you'd feel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from optarb.history import before
from optarb.models import CONTRACT_MULTIPLIER, ExerciseStyle, OptionsChain
from optarb.strategies import Candidate, EdgeConfig, expiry_pnl, screen


@dataclass(frozen=True)
class BacktestConfig:
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    start_equity: float = 100_000.0
    risk_per_trade: float = 0.02  # max loss of each new trade as a fraction of equity
    max_open: int = 4
    min_days_between_entries: int = 5  # calendar days
    min_history_days: int = 300
    allow_american: bool = False


@dataclass
class Trade:
    entered: date
    expiration: date
    structure: str
    legs: str
    contracts: int
    entry: float  # dollars per package
    max_loss: float
    predicted_ev: float  # dollars per package at entry
    predicted_pop: float
    iv_over_forecast: float | None
    settle_price: float | None = None
    pnl: float | None = None  # dollars, all contracts
    candidate: Candidate | None = None

    def row(self) -> dict:
        return {
            "entered": self.entered,
            "expiry": self.expiration,
            "structure": self.structure,
            "legs": self.legs,
            "contracts": self.contracts,
            "entry $/pkg": round(self.entry, 2),
            "max loss $/pkg": round(self.max_loss, 2),
            "predicted EV $": round(self.predicted_ev * self.contracts, 2),
            "predicted P(profit)": round(self.predicted_pop, 3),
            "IV/forecast": None if self.iv_over_forecast is None else round(self.iv_over_forecast, 3),
            "settle": None if self.settle_price is None else round(self.settle_price, 2),
            "P&L $": None if self.pnl is None else round(self.pnl, 2),
        }


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series  # settled equity, indexed by settlement date
    config: BacktestConfig
    source: str
    entry_days_seen: int
    entry_days_with_pass: int

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.row() for t in self.trades])

    def summary(self) -> dict:
        done = [t for t in self.trades if t.pnl is not None]
        pnl = np.array([t.pnl for t in done]) if done else np.array([])
        pred = np.array([t.predicted_ev * t.contracts for t in done]) if done else np.array([])
        eq = self.equity
        dd = float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0
        out = {
            "source": self.source,
            "entry days seen": self.entry_days_seen,
            "entry days with a passing trade": self.entry_days_with_pass,
            "trades settled": len(done),
            "trades open at end": len(self.trades) - len(done),
            "win rate": float((pnl > 0).mean()) if len(pnl) else None,
            "total P&L $": float(pnl.sum()) if len(pnl) else 0.0,
            "mean P&L per trade $": float(pnl.mean()) if len(pnl) else None,
            "worst trade $": float(pnl.min()) if len(pnl) else None,
            "best trade $": float(pnl.max()) if len(pnl) else None,
            "predicted EV, sum $": float(pred.sum()) if len(pred) else 0.0,
            "realized / predicted": float(pnl.sum() / pred.sum()) if len(pred) and pred.sum() > 0 else None,
            "ending equity $": float(eq.iloc[-1]) if len(eq) else self.config.start_equity,
            "max drawdown (settled)": dd,
        }
        if len(pnl) > 1:
            se = pnl.std(ddof=1) / math.sqrt(len(pnl))
            out["mean P&L t-stat"] = float(pnl.mean() / se) if se > 0 else None
        return out


def run(chains: list[OptionsChain], history: pd.DataFrame, cfg: BacktestConfig | None = None) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    chains = sorted(chains, key=lambda c: c.asof)
    equity = cfg.start_equity
    curve: dict[pd.Timestamp, float] = {}
    open_trades: list[Trade] = []
    trades: list[Trade] = []
    last_entry: date | None = None
    seen = with_pass = 0
    closes = history["close"]

    def settle_through(day: date) -> None:
        nonlocal equity
        for t in sorted([t for t in open_trades if t.expiration < day], key=lambda t: t.expiration):
            ts = pd.Timestamp(t.expiration)
            if ts not in closes.index:
                prior = closes.loc[:ts]
                if prior.empty:
                    continue
                ts = prior.index[-1]  # expiry on a holiday: last close on or before it
            S = float(closes.loc[ts])
            c = t.candidate
            per_pkg = float(expiry_pnl(c.legs, c.entry / CONTRACT_MULTIPLIER, np.array([S]), c.costs)[0])
            t.settle_price, t.pnl = S, per_pkg * t.contracts
            equity += t.pnl
            curve[pd.Timestamp(t.expiration)] = equity
            open_trades.remove(t)

    for chain in chains:
        day = chain.asof.date()
        settle_through(day)
        if chain.exercise_style is ExerciseStyle.AMERICAN and not cfg.allow_american:
            continue
        if len(open_trades) >= cfg.max_open:
            continue
        if last_entry is not None and (day - last_entry).days < cfg.min_days_between_entries:
            continue
        hist = before(history, chain.asof)
        if len(hist) < cfg.min_history_days:
            continue
        seen += 1
        ranked = screen(chain, hist, cfg.edge)
        best = next((c for c in ranked if c.passes), None)
        if best is None:
            continue
        with_pass += 1
        n = int(equity * cfg.risk_per_trade // best.max_loss) if best.max_loss > 0 else 0
        if n < 1:
            continue
        t = Trade(
            day,
            best.expiration,
            best.structure,
            best.describe_legs(),
            n,
            best.entry,
            best.max_loss,
            best.ev,
            best.pop,
            best.vol_ratio,
            candidate=best,
        )
        trades.append(t)
        open_trades.append(t)
        last_entry = day
    last_day = pd.Timestamp(history.index[-1]).date()
    settle_through(last_day + timedelta(days=1))
    source = ",".join(sorted({c.source for c in chains})) or "none"
    series = pd.Series(curve, dtype=float).sort_index()
    return BacktestResult(trades, series, cfg, source, seen, with_pass)


def write_report(result: BacktestResult, out_dir: str | Path, title: str = "Premium screener backtest") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trades = result.trades_frame()
    trades.to_csv(out / "trades.csv", index=False)
    result.equity.rename("equity").to_csv(out / "equity.csv")
    s = result.summary()
    lines = [f"# {title}", ""]
    if "synthetic" in result.source:
        lines += [
            "**Synthetic data.** This run tests the machinery against a known answer. It is not evidence "
            "that the strategy makes money.",
            "",
        ]
    lines += ["| | |", "|---|---|"]
    for k, v in s.items():
        if isinstance(v, float):
            v = f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "Equity is marked only when trades settle, so the drawdown above understates the drawdown inside trades.",
        "Realized / predicted near 1 over many trades means the screener's EV is calibrated; well below 1 "
        "means the model is too generous.",
        "",
        f"Trades: `trades.csv` ({len(trades)} rows). Settled equity: `equity.csv`.",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
