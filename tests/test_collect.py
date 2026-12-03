"""Trading calendar, the scheduled collector and the data checker."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd

from optarb.cli import main, market_close
from optarb.collect import CollectPlan, due, next_wake, recorded_times, run_due, run_forever, slots
from optarb.datacheck import check_chain, check_store
from optarb.models import OptionQuote
from optarb.providers.schwab import token_age_days
from optarb.simmarket import chain_for_day
from optarb.tradingcal import NEW_YORK, early_closes, holidays, is_trading_day, next_trading_day, session


def ny(y, m, d, hh, mm) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=NEW_YORK).astimezone(UTC)


# --- calendar ---------------------------------------------------------------------------------------


def test_nyse_holidays_2026():
    assert holidays(2026) == {
        date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
        date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    }  # fmt: skip
    assert early_closes(2026) == {date(2026, 11, 27), date(2026, 12, 24)}  # Jul 3 is the observed holiday


def test_saturday_new_year_is_not_observed_and_weekends_are_closed():
    assert date(2021, 12, 31) not in holidays(2021) and date(2022, 1, 1).weekday() == 5
    assert is_trading_day(date(2021, 12, 31))
    assert not is_trading_day(date(2026, 11, 28))  # Saturday
    assert next_trading_day(date(2026, 11, 25)) == date(2026, 11, 27)  # skips Thanksgiving


def test_session_and_market_close_respect_early_closes():
    assert session(date(2026, 11, 27))[1].hour == 13
    assert market_close(ny(2026, 11, 27, 10, 0)) == ny(2026, 11, 27, 13, 0)
    assert market_close(ny(2026, 11, 26, 10, 0)) <= ny(2026, 11, 26, 10, 0)  # holiday: already closed


# --- collector --------------------------------------------------------------------------------------


class FakeProvider:
    def __init__(self, fail_times: int = 0, error: Exception | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.fail_times, self.error = fail_times, error
        self.history_calls = 0

    def fetch(self, symbol, max_dte=60, strike_count=40, dividend_yield=0.0, asof=None):
        self.calls.append((symbol, {"max_dte": max_dte, "strike_count": strike_count}))
        if self.fail_times:
            self.fail_times -= 1
            raise self.error or ConnectionError("timeout")
        chain = chain_for_day(asof.astimezone(NEW_YORK).date(), 600.0, 0.15, 1.1, symbol=symbol)
        return {}, dataclasses.replace(chain, asof=asof)

    def raw_price_history(self, symbol, years=20):
        self.history_calls += 1
        days = pd.bdate_range(end="2026-11-27", periods=30)
        ms = [int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) + 5 * 3600 * 1000 for d in days]
        return {"candles": [{"open": 1, "high": 1, "low": 1, "close": 6000 + i, "volume": 1, "datetime": t}
                            for i, t in enumerate(ms)]}  # fmt: skip


class Clock:
    def __init__(self, t: datetime):
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += timedelta(seconds=s)


def _plan(tmp_path, **kw) -> CollectPlan:
    base = dict(symbols=("$XSP",), out=str(tmp_path / "live"), history_dir=str(tmp_path / "hist"), backoff_seconds=1)
    return CollectPlan(**{**base, **kw})


def test_slots_skip_holidays_and_times_after_an_early_close(tmp_path):
    plan = _plan(tmp_path)
    assert slots(date(2026, 11, 26), plan) == []
    assert [s.time() for s in slots(date(2026, 11, 27), plan)] == [time(10, 0), time(12, 30)]  # 15:45 is shut
    assert len(slots(date(2026, 11, 30), plan)) == 3


def test_run_due_records_once_per_slot_with_wide_strikes(tmp_path):
    plan, prov = _plan(tmp_path, history_dir=None), FakeProvider()
    clock = Clock(ny(2026, 11, 30, 10, 2))
    assert len(run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None)) == 1
    assert prov.calls[0][1] == {"max_dte": 70, "strike_count": 150}
    clock.t += timedelta(minutes=5)
    assert run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None) == []  # already have it
    clock.t = ny(2026, 11, 30, 11, 0)
    assert due(clock(), plan) == []  # between slots
    assert len(recorded_times(plan.out, "$XSP")) == 1
    log = [json.loads(x) for x in plan.log_path.read_text().splitlines()]
    assert log[0]["status"] == "ok" and log[0]["quotes"] > 0


def test_retries_with_backoff_then_gives_up(tmp_path):
    plan = _plan(tmp_path, history_dir=None, retries=3)
    clock = Clock(ny(2026, 11, 30, 12, 31))
    prov = FakeProvider(fail_times=2)
    assert len(run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None)) == 1
    assert len(prov.calls) == 3 and clock() == ny(2026, 11, 30, 12, 31) + timedelta(seconds=3)  # 1 s, then 2 s
    clock2 = Clock(ny(2026, 12, 1, 12, 31))
    prov2 = FakeProvider(fail_times=9)
    assert run_due(prov2, plan, now=clock2, sleep=clock2.sleep, log=lambda *_: None) == []
    statuses = [json.loads(x)["status"] for x in plan.log_path.read_text().splitlines()]
    assert statuses.count("error") == 5 and statuses.count("ok") == 1


def test_lapsed_sign_in_stops_retrying(tmp_path, capsys):
    plan = _plan(tmp_path, history_dir=None, retries=5)
    clock = Clock(ny(2026, 11, 30, 10, 1))
    prov = FakeProvider(fail_times=9, error=RuntimeError("401 Unauthorized: invalid_grant"))
    assert run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None) == []
    assert len(prov.calls) == 1
    assert "sign-in has lapsed" in capsys.readouterr().err


def test_history_pulled_once_after_the_close(tmp_path):
    plan = _plan(tmp_path)
    prov, clock = FakeProvider(), Clock(ny(2026, 11, 27, 13, 20))  # early close day
    out = run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None)
    assert [p.name for p in out] == ["SPX.csv"] and prov.history_calls == 1
    clock.t += timedelta(minutes=5)
    run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None)
    assert prov.history_calls == 1  # bars reach today


def test_next_wake_and_forever_cover_a_holiday_weekend(tmp_path):
    plan = _plan(tmp_path, history_dir=None)
    assert next_wake(ny(2026, 11, 25, 16, 30), plan) == ny(2026, 11, 27, 10, 0)
    prov, clock = FakeProvider(), Clock(ny(2026, 11, 25, 15, 50))
    run_forever(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None, max_cycles=700)  # about a week of naps
    got = [t.astimezone(NEW_YORK) for t in recorded_times(plan.out, "$XSP")]
    assert [t.date() for t in got].count(date(2026, 11, 26)) == 0
    assert [(t.date(), t.hour) for t in got[:4]] == [
        (date(2026, 11, 25), 15),  # started inside the 15:45 window, so that slot counts
        (date(2026, 11, 27), 10),
        (date(2026, 11, 27), 12),
        (date(2026, 11, 30), 10),
    ]
    assert all(s.minute < 20 or s.minute >= 30 for s in got)  # every snapshot sits inside its slot window


def test_collect_plan_command(capsys):
    assert main(["collect", "--plan"]) == 0
    assert "$XSP, $SPX at 10:00, 12:30, 15:45 New York" in capsys.readouterr().out


def test_token_age_uses_creation_timestamp_not_mtime(tmp_path):
    token = tmp_path / "token.json"
    created = datetime(2026, 11, 20, tzinfo=UTC).timestamp()
    token.write_text(json.dumps({"creation_timestamp": created, "token": {}}))
    assert abs(token_age_days(token, now=created + 3 * 86400) - 3.0) < 1e-9


# --- data checks ------------------------------------------------------------------------------------


def _chain(asof: datetime, **kw):
    c = chain_for_day(asof.astimezone(NEW_YORK).date(), 600.0, 0.15, 1.1, symbol="$XSP", **kw)
    return dataclasses.replace(c, asof=asof)


def test_clean_chain_has_no_findings():
    assert check_chain(_chain(ny(2026, 11, 30, 10, 0)), "x") == []


def test_checker_flags_crossed_narrow_and_delayed():
    c = _chain(ny(2026, 11, 30, 10, 0), n_strikes=9)
    bad = [OptionQuote(q.strike, q.expiration, q.right, q.ask + 0.5, q.ask, last=q.last) if i % 10 == 0 else q
           for i, q in enumerate(c.quotes)]  # fmt: skip
    c = dataclasses.replace(c.replace_quotes(bad), delayed=True)
    checks = {f.check: f.level for f in check_chain(c, "x")}
    assert checks["crossed"] == "error" and checks["narrow-strikes"] == "warn" and checks["delayed"] == "warn"


def test_store_check_counts_missed_slots_and_exit_code(tmp_path):
    plan, prov = _plan(tmp_path, history_dir=None), FakeProvider()
    for when in (ny(2026, 11, 30, 10, 1), ny(2026, 11, 30, 12, 31), ny(2026, 12, 1, 10, 1)):
        clock = Clock(when)
        run_due(prov, plan, now=clock, sleep=clock.sleep, log=lambda *_: None)
    rep = check_store(plan.out, plan=plan)
    assert rep.files == 3 and rep.expected_slots == 6 and rep.missing_slots == 3 and not rep.errors
    assert main(["check-data", plan.out, "--symbols", "$XSP", "--no-history"]) == 0
    assert main(["check-data", plan.out, "--symbols", "$XSP", "--no-history", "--strict"]) == 1


def test_schwab_windows_split_and_merge():
    from optarb.providers.schwab import SchwabProvider

    class Resp:
        def __init__(self, p):
            self.p = p

        def raise_for_status(self):
            return None

        def json(self):
            return self.p

    class Client:
        def __init__(self):
            self.ranges = []

        def get_option_chain(self, symbol, **kw):
            self.ranges.append((kw["from_date"], kw["to_date"]))
            tag = kw["from_date"].isoformat()
            return Resp({"symbol": symbol, "callExpDateMap": {tag: {}}, "putExpDateMap": {tag: {}}})

    client = Client()
    prov = SchwabProvider(client)
    prov.window_days = 14
    payload = prov.raw_chain("$SPX", max_dte=70, strike_count=150)
    assert len(client.ranges) == 6 and len(payload["callExpDateMap"]) == 6
    assert all((b - a).days == 13 for a, b in client.ranges[:5]) and client.ranges[-1][1] == client.ranges[0][
        0
    ] + timedelta(days=70)
