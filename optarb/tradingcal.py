"""US equity and index option trading days, from the exchange holiday rules.

Rule-based, so it needs no data file and no extra dependency. It covers the NYSE full-day holidays
(Cboe follows them for SPX and XSP) and the three regular 1:00 pm early closes. It does not know about
one-off closures, such as a national day of mourning; pass those in ``extra_closed``.

Index options trade until 4:15 pm New York on a full day, but snapshots here are taken while the stock
market is open too, so the session used is the stock session: 9:30 am to 4:00 pm, or 1:00 pm on an early
close.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
OPEN = time(9, 30)
CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date | None:
    """Saturday holidays move to Friday, Sunday ones to Monday. NYSE skips the Friday move for New Year's."""
    if d.weekday() == 5:
        return None if (d.month, d.day) == (1, 1) else d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def holidays(year: int) -> frozenset[date]:
    days = [
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial Day
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    ]
    if year >= 2022:
        days.append(_observed(date(year, 6, 19)))  # Juneteenth
    # New Year's Day falling on a Saturday is not observed on the Friday before (NYSE rule 7.2).
    return frozenset(d for d in days if d is not None)


@lru_cache(maxsize=64)
def early_closes(year: int) -> frozenset[date]:
    days = {_nth_weekday(year, 11, 3, 4) + timedelta(days=1)}  # day after Thanksgiving
    jul3 = date(year, 7, 3)
    if jul3.weekday() < 5 and jul3 not in holidays(year):
        days.add(jul3)
    dec24 = date(year, 12, 24)
    if dec24.weekday() < 5 and dec24 not in holidays(year):
        days.add(dec24)
    return frozenset(days)


def is_trading_day(d: date, extra_closed: Iterable[date] = ()) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year) and d not in set(extra_closed)


def session(d: date) -> tuple[datetime, datetime]:
    """Open and close of the stock session on ``d``, as New York aware datetimes."""
    close = EARLY_CLOSE if d in early_closes(d.year) else CLOSE
    return datetime.combine(d, OPEN, NEW_YORK), datetime.combine(d, close, NEW_YORK)


def trading_days(start: date, end: date, extra_closed: Iterable[date] = ()) -> list[date]:
    closed = set(extra_closed)
    out, d = [], start
    while d <= end:
        if is_trading_day(d, closed):
            out.append(d)
        d += timedelta(days=1)
    return out


def next_trading_day(d: date, extra_closed: Iterable[date] = ()) -> date:
    d += timedelta(days=1)
    while not is_trading_day(d, extra_closed):
        d += timedelta(days=1)
    return d
