"""Scheduled, months-long recording of option chains, built to be left running.

A *plan* names the symbols and the times of day (New York) to snapshot them. The collector takes a
snapshot for each slot once, retries a failed fetch with backoff, writes a line per attempt to a JSONL
log, skips weekends, exchange holidays and slots after an early close, and pulls the day's price bars for
the underlying after the close. It can run two ways:

* ``run_due`` does whatever is due right now and returns, for a scheduler such as cron or a systemd
  timer that calls it every few minutes. Running it twice in a slot does nothing the second time.
* ``run_forever`` sleeps until the next slot and calls ``run_due``, for a process you leave running.

Both only read market data. The defaults (10:00, 12:30 and 15:45 New York) give a morning, a midday and a
late snapshot; 15:45 matches the time Cboe's own end-of-day option files use, so recorded and purchased
data can be compared like for like.
"""

from __future__ import annotations

import json
import re
import sys
import time as _time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from optarb.models import utc_now
from optarb.snapshot import save
from optarb.tradingcal import NEW_YORK, is_trading_day, next_trading_day, session

_STAMP = re.compile(r"_(\d{8}T\d{6}Z)\.parquet$")
AUTH_HINT = (
    "Schwab sign-in has lapsed (refresh tokens last 7 days). Run `optarb doctor`, then `optarb record SPY --login`."
)


@dataclass(frozen=True)
class CollectPlan:
    symbols: tuple[str, ...] = ("$XSP", "$SPX")
    times: tuple[time, ...] = (time(10, 0), time(12, 30), time(15, 45))  # New York
    out: str = "data/live"
    history_dir: str | None = "data/history"
    history_symbol: str = "$SPX"
    history_years: int = 20
    max_dte: int = 70
    strikes: int = 150  # strikes each side of the money; SPX at 5-point spacing needs ~120 to reach 10% OTM
    window_days: int | None = 14  # fetch the expiry range in windows this long (SPX responses get large)
    dividend_yield: float = 0.0
    tolerance_minutes: int = 20  # a slot counts as done if a snapshot exists up to this long after it
    retries: int = 3
    backoff_seconds: float = 30.0
    save_raw: bool = False
    extra_closed: tuple[date, ...] = field(default=())

    @property
    def log_path(self) -> Path:
        return Path(self.out) / "_log" / "collect.jsonl"

    def describe(self) -> str:
        t = ", ".join(f"{x:%H:%M}" for x in self.times)
        return (
            f"{', '.join(self.symbols)} at {t} New York on trading days, out to {self.max_dte} days, "
            f"{self.strikes} strikes a side, into {self.out}"
        )


def parse_times(text: str) -> tuple[time, ...]:
    out = []
    for part in text.split(","):
        hh, mm = part.strip().split(":")
        out.append(time(int(hh), int(mm)))
    return tuple(sorted(out))


def slots(day: date, plan: CollectPlan) -> list[datetime]:
    """Slot times on ``day`` (New York aware) that fall inside the session; none on a closed day."""
    if not is_trading_day(day, plan.extra_closed):
        return []
    open_, close = session(day)
    out = []
    for t in plan.times:
        slot = datetime.combine(day, t, NEW_YORK)
        if open_ <= slot < close:
            out.append(slot)
    return out


def recorded_times(out: str | Path, symbol: str) -> list[datetime]:
    """Snapshot times already on disk for ``symbol``, read from the file names (no Parquet reads)."""
    stamps = []
    folders = {Path(out) / symbol, Path(out) / symbol.lstrip("$")}
    for p in (f for folder in folders if folder.exists() for f in folder.glob("*.parquet")):
        m = _STAMP.search(p.name)
        if m:
            stamps.append(datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC))
    return sorted(stamps)


def _covered(slot: datetime, have: Iterable[datetime], tolerance: timedelta) -> bool:
    return any(slot <= t < slot + tolerance for t in have)


def due(now: datetime, plan: CollectPlan, have: dict[str, list[datetime]] | None = None) -> list[tuple[str, datetime]]:
    """(symbol, slot) pairs whose window is open now and that have no snapshot yet."""
    tol = timedelta(minutes=plan.tolerance_minutes)
    local = now.astimezone(NEW_YORK)
    out = []
    for slot in slots(local.date(), plan):
        if not slot <= local < slot + tol:
            continue
        for sym in plan.symbols:
            times = have.get(sym, []) if have is not None else recorded_times(plan.out, sym)
            if not _covered(slot, times, tol):
                out.append((sym, slot))
    return out


def next_wake(now: datetime, plan: CollectPlan) -> datetime:
    """The next slot start after ``now``, or the next post-close history pull if that comes first."""
    local = now.astimezone(NEW_YORK)
    day = local.date()
    for _ in range(15):
        candidates = [s for s in slots(day, plan) if s > local]
        if plan.history_dir and is_trading_day(day, plan.extra_closed):
            pull = session(day)[1] + timedelta(minutes=20)
            if pull > local:
                candidates.append(pull)
        if candidates:
            return min(candidates).astimezone(UTC)
        day = next_trading_day(day, plan.extra_closed)
        local = datetime.combine(day, time(0, 0), NEW_YORK)
    raise RuntimeError("no trading day in the next two weeks; check extra_closed")


def _log(plan: CollectPlan, **entry) -> None:
    plan.log_path.parent.mkdir(parents=True, exist_ok=True)
    with plan.log_path.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _is_auth_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("401", "unauthorized", "invalid_grant", "refresh token", "token_invalid", "oauth"))


def record_slot(
    provider,
    symbol: str,
    slot: datetime,
    plan: CollectPlan,
    now: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = _time.sleep,
    log: Callable[[str], None] = print,
) -> Path | None:
    """Fetch one snapshot, retrying with backoff. Returns the file written, or None after the last try."""
    if hasattr(provider, "window_days"):
        provider.window_days = plan.window_days
    for attempt in range(1, plan.retries + 1):
        asof = now()
        try:
            payload, chain = provider.fetch(
                symbol, max_dte=plan.max_dte, strike_count=plan.strikes, dividend_yield=plan.dividend_yield, asof=asof
            )
            if not chain.quotes:
                raise ValueError("empty chain")
        except Exception as exc:
            auth = _is_auth_error(exc)
            _log(
                plan,
                at=asof,
                symbol=symbol,
                slot=slot,
                attempt=attempt,
                status="error",
                auth=auth,
                error=f"{type(exc).__name__}: {exc}"[:300],
            )
            print(f"{symbol} {slot:%Y-%m-%d %H:%M}: {type(exc).__name__}: {exc}", file=sys.stderr)
            if auth:
                print(AUTH_HINT, file=sys.stderr)
                return None  # retrying won't help until someone signs in again
            if attempt < plan.retries:
                sleep(plan.backoff_seconds * 2 ** (attempt - 1))
            continue
        if plan.save_raw:
            raw = Path(plan.out) / "raw" / symbol.replace("$", "") / f"{chain.asof:%Y%m%dT%H%M%SZ}.json"
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_text(json.dumps(payload))
        path = save(chain, plan.out)
        _log(
            plan,
            at=asof,
            symbol=symbol,
            slot=slot,
            attempt=attempt,
            status="ok",
            quotes=len(chain.quotes),
            delayed=chain.delayed,
            file=str(path),
        )
        log(f"{path}  quotes={len(chain.quotes)}" + ("  (delayed quotes)" if chain.delayed else ""))
        return path
    return None


def history_path(plan: CollectPlan) -> Path | None:
    if not plan.history_dir:
        return None
    return Path(plan.history_dir) / f"{plan.history_symbol.lstrip('$')}.csv"


def refresh_history(provider, plan: CollectPlan, now: datetime, log: Callable[[str], None] = print) -> Path | None:
    """After the close on a trading day, rewrite the underlying's daily bars if they don't reach today yet."""
    from optarb.history import load_csv, parse_schwab_candles

    path = history_path(plan)
    local = now.astimezone(NEW_YORK)
    day = local.date()
    if path is None or not is_trading_day(day, plan.extra_closed) or local < session(day)[1] + timedelta(minutes=15):
        return None
    if path.exists():
        try:
            if load_csv(path).index[-1].date() >= day:
                return None
        except Exception:
            pass
    marker = plan.log_path.parent / "history_last_try"
    if marker.exists() and now.timestamp() - marker.stat().st_mtime < 3600:
        return None  # tried within the hour; Schwab's daily bar can lag the close
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    try:
        df = parse_schwab_candles(provider.raw_price_history(plan.history_symbol, years=plan.history_years))
    except Exception as exc:
        _log(
            plan,
            at=now,
            symbol=plan.history_symbol,
            status="error",
            kind="history",
            auth=_is_auth_error(exc),
            error=f"{type(exc).__name__}: {exc}"[:300],
        )
        print(f"history {plan.history_symbol}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    _log(plan, at=now, symbol=plan.history_symbol, status="ok", kind="history", rows=len(df), last=df.index[-1])
    log(f"{path}  {len(df)} daily bars to {df.index[-1]:%Y-%m-%d}")
    return path


def run_due(
    provider,
    plan: CollectPlan,
    now: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = _time.sleep,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Record every slot that is due now and not yet on disk, then pull history if the day has closed."""
    written = []
    for symbol, slot in due(now(), plan):
        path = record_slot(provider, symbol, slot, plan, now=now, sleep=sleep, log=log)
        if path is not None:
            written.append(path)
    hp = refresh_history(provider, plan, now(), log=log)
    if hp is not None:
        written.append(hp)
    return written


def run_forever(
    provider,
    plan: CollectPlan,
    now: Callable[[], datetime] = utc_now,
    sleep: Callable[[float], None] = _time.sleep,
    log: Callable[[str], None] = print,
    max_cycles: int | None = None,
) -> None:
    """Sleep until the next slot, record, repeat. Sleeps at most 15 minutes at a time so a laptop that was
    asleep, or a clock change, can't make it miss a day."""
    log(f"Collecting {plan.describe()}. Log: {plan.log_path}")
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
        run_due(provider, plan, now=now, sleep=sleep, log=log)
        wake = next_wake(now(), plan)
        wait = max((wake - now()).total_seconds(), 1.0)
        sleep(min(wait, 15 * 60))
        cycles += 1


def plan_dict(plan: CollectPlan) -> dict:
    d = asdict(plan)
    d["times"] = [f"{t:%H:%M}" for t in plan.times]
    return d
