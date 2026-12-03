"""Checks that a folder of recorded snapshots is fit to study.

Run it after a day, a week or a month of collecting. Each snapshot gets the checks that catch the usual
ways a recording goes bad without anyone noticing: delayed quotes, a stale or missing underlying, crossed
or negative markets, a strike window too narrow to price the wings, too few expiries, and chains whose
calls and puts no longer agree on a forward (put-call parity). Across the folder it counts the scheduled
slots that have no snapshot, slots recorded twice, and whether the daily price history has kept up.

Findings are ``error`` (the snapshot should not be used) or ``warn`` (usable, but look). Nothing is
deleted or changed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from optarb.collect import CollectPlan, recorded_times, slots
from optarb.forwards import fit_forward
from optarb.history import load_csv
from optarb.models import OptionsChain
from optarb.snapshot import load
from optarb.tradingcal import NEW_YORK, session, trading_days


@dataclass(frozen=True)
class Finding:
    level: str  # "error" or "warn"
    where: str  # a file name, a symbol, or "history"
    check: str
    detail: str


@dataclass
class Thresholds:
    crossed_warn: float = 0.005
    crossed_error: float = 0.05
    stale_minutes: float = 15.0
    min_put_wing: float = 0.90  # lowest strike should reach this fraction of spot
    min_call_wing: float = 1.05
    min_max_dte: int = 30
    forward_band: float = 0.03  # implied forward within 3% of spot for expiries under 3 months
    parity_fail_share: float = 0.5


@dataclass
class Report:
    files: int = 0
    by_symbol: dict[str, int] = field(default_factory=dict)
    first: datetime | None = None
    last: datetime | None = None
    expected_slots: int = 0
    missing_slots: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "warn"]

    def to_text(self, limit: int = 40) -> str:
        lines = [
            f"Snapshots: {self.files}"
            + (f" ({', '.join(f'{k} {v}' for k, v in self.by_symbol.items())})" if self.by_symbol else "")
        ]
        if self.first:
            lines.append(f"Span: {self.first:%Y-%m-%d %H:%M} to {self.last:%Y-%m-%d %H:%M} UTC")
        if self.expected_slots:
            have = self.expected_slots - self.missing_slots
            lines.append(f"Scheduled slots filled: {have} of {self.expected_slots}")
        lines.append(f"Errors: {len(self.errors)}   Warnings: {len(self.warnings)}")
        counts = Counter((f.level, f.check) for f in self.findings)
        if counts:
            lines.append("")
            lines.append("By check:")
            for (level, check), n in sorted(counts.items()):
                lines.append(f"  {level:5}  {check:<22} {n}")
            lines.append("")
            lines.append("Details:")
            for f in (self.errors + self.warnings)[:limit]:
                lines.append(f"  {f.level:5}  {f.where}  {f.check}: {f.detail}")
            extra = len(self.findings) - limit
            if extra > 0:
                lines.append(f"  ... and {extra} more")
        else:
            lines.append("Clean.")
        return "\n".join(lines)


def check_chain(chain: OptionsChain, where: str, th: Thresholds | None = None) -> list[Finding]:
    th = th or Thresholds()
    out: list[Finding] = []

    def add(level: str, check: str, detail: str) -> None:
        out.append(Finding(level, where, check, detail))

    if not chain.quotes:
        add("error", "empty", "no option quotes")
        return out
    spot = chain.underlying.mid
    if not spot or spot <= 0 or not np.isfinite(spot):
        add("error", "underlying", "no usable underlying price")
        return out
    if chain.delayed:
        add("warn", "delayed", "the source marked these quotes as delayed")

    bids = np.array([q.bid for q in chain.quotes], dtype=float)
    asks = np.array([q.ask for q in chain.quotes], dtype=float)
    if (bids < 0).any() or (asks < 0).any():
        add("error", "negative", f"{int((bids < 0).sum() + (asks < 0).sum())} negative prices")
    two_sided = (bids > 0) & (asks > 0)
    crossed = float(((bids > asks) & two_sided).sum()) / max(int(two_sided.sum()), 1)
    if crossed > th.crossed_error:
        add("error", "crossed", f"{crossed:.1%} of two-sided quotes have bid above ask")
    elif crossed > th.crossed_warn:
        add("warn", "crossed", f"{crossed:.1%} of two-sided quotes have bid above ask")
    if not two_sided.any():
        add("error", "one-sided", "no quote has both a bid and an ask")
        return out

    lags = [(chain.asof - q.quote_time).total_seconds() / 60 for q in chain.quotes if q.quote_time is not None]
    if lags:
        lag = float(np.median(lags))
        if lag > th.stale_minutes:
            add("warn", "stale", f"median quote is {lag:.0f} minutes older than the snapshot")

    local = chain.asof.astimezone(NEW_YORK)
    open_, close = session(local.date())
    if not open_ <= local <= close + timedelta(minutes=15):
        add("warn", "outside-session", f"taken at {local:%Y-%m-%d %H:%M} New York, outside the regular session")

    dtes = {exp: (exp - local.date()).days for exp in chain.expirations}
    if max(dtes.values()) < th.min_max_dte:
        add("warn", "short-expiries", f"longest expiry is {max(dtes.values())} days out")
    target = [e for e, d in dtes.items() if 14 <= d <= 60] or [max(dtes, key=dtes.get)]
    exp = min(target, key=lambda e: abs(dtes[e] - 30))
    strikes = [q.strike for q in chain.quotes if q.expiration == exp and q.bid > 0]
    if strikes:
        lo, hi = min(strikes) / spot, max(strikes) / spot
        if lo > th.min_put_wing or hi < th.min_call_wing:
            add("warn", "narrow-strikes", f"{exp} quotes span {lo:.0%} to {hi:.0%} of spot; widen --strikes")

    tested = failed = 0
    for e, d in dtes.items():
        if d < 7:
            continue
        tested += 1
        fit = fit_forward(chain, e)
        if fit is None:
            failed += 1
        elif d < 92 and abs(fit.forward / spot - 1.0) > th.forward_band:
            add("warn", "forward", f"{e} implied forward {fit.forward:.2f} vs spot {spot:.2f}")
    if tested and failed / tested > th.parity_fail_share:
        add("warn", "parity", f"no consistent forward on {failed} of {tested} expiries a week or more out")
    return out


def _coverage(root: Path, plan: CollectPlan, symbols: list[str], start: date, end: date) -> tuple[int, int, list]:
    tol = timedelta(minutes=plan.tolerance_minutes)
    expected = missing = 0
    findings = []
    for sym in symbols:
        have = recorded_times(root, sym)
        for day in trading_days(start, end, plan.extra_closed):
            for slot in slots(day, plan):
                expected += 1
                hits = [t for t in have if slot <= t < slot + tol]
                if not hits:
                    missing += 1
                    findings.append(Finding("warn", sym, "missing-slot", f"{slot:%Y-%m-%d %H:%M} New York"))
                elif len(hits) > 1:
                    findings.append(
                        Finding(
                            "warn", sym, "duplicate-slot", f"{len(hits)} snapshots for {slot:%Y-%m-%d %H:%M} New York"
                        )
                    )
    return expected, missing, findings


def check_store(
    root: str | Path,
    plan: CollectPlan | None = None,
    since: date | None = None,
    thresholds: Thresholds | None = None,
) -> Report:
    """Check every snapshot under ``root`` (or those on or after ``since``). With a plan, also count the
    scheduled slots that were missed and check the plan's daily history file."""
    root = Path(root)
    rep = Report()
    files = sorted(p for p in root.rglob("*.parquet") if "raw" not in p.parts)
    stamps: list[datetime] = []
    symbols: Counter[str] = Counter()
    for path in files:
        try:
            chain = load(path)
        except Exception as exc:
            rep.findings.append(Finding("error", path.name, "unreadable", f"{type(exc).__name__}: {exc}"[:200]))
            continue
        if since and chain.asof.astimezone(NEW_YORK).date() < since:
            continue
        rep.files += 1
        symbols[chain.symbol] += 1
        stamps.append(chain.asof)
        rep.findings.extend(check_chain(chain, path.name, thresholds))
    rep.by_symbol = dict(sorted(symbols.items()))
    if stamps:
        rep.first, rep.last = min(stamps), max(stamps)
    if plan is not None and stamps:
        start = since or rep.first.astimezone(NEW_YORK).date()
        end = rep.last.astimezone(NEW_YORK).date()
        rep.expected_slots, rep.missing_slots, cov = _coverage(root, plan, list(plan.symbols), start, end)
        rep.findings.extend(cov)
        if plan.history_dir:
            hp = Path(plan.history_dir) / f"{plan.history_symbol.lstrip('$')}.csv"
            if not hp.exists():
                rep.findings.append(Finding("warn", "history", "missing", f"no daily history at {hp}"))
            else:
                last = load_csv(hp).index[-1].date()
                lag = len(trading_days(last, end)) - 1
                if lag > 1:
                    rep.findings.append(
                        Finding(
                            "warn",
                            "history",
                            "behind",
                            f"{hp.name} ends {last}, {lag} trading days before the last snapshot",
                        )
                    )
    return rep
