"""Command line for the screener.

``doctor`` checks the Schwab setup; ``record`` and ``session`` read Schwab option chains and ``history``
reads daily price bars; ``import-schwab`` turns a saved Schwab JSON payload into a snapshot; ``scan``,
``forwards``, ``greeks`` and ``edge`` look at one snapshot; ``study`` and ``backtest`` run over a folder of
them; ``vrp-study`` runs on price history alone. Only ``record``, ``session`` and ``history`` touch the
network, and only to read market data. Nothing here can place an order.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from optarb.arbitrage import ScanConfig, best_per_group, scan
from optarb.forwards import fit_all_forwards
from optarb.models import ExerciseStyle, utc_now
from optarb.providers.base import Exhausted
from optarb.snapshot import load, save

NEW_YORK = ZoneInfo("America/New_York")


def _config(args: argparse.Namespace) -> ScanConfig:
    return ScanConfig(
        commission_per_contract=args.commission,
        borrow_rate=args.borrow,
        min_net_edge=args.min_edge,
        reference_rate=args.rate,
        max_spread_pct=args.max_spread_pct,
        min_size=args.min_size,
        max_quote_age_seconds=args.max_quote_age,
    )


def _add_cost_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--commission", type=float, default=0.65, help="dollars per contract (default 0.65)")
    p.add_argument("--borrow", type=float, default=0.0, help="annual stock borrow fee for short stock legs")
    p.add_argument("--min-edge", type=float, default=0.01, help="minimum net edge in dollars per package")
    p.add_argument("--rate", type=float, default=None, help="reference funding rate, e.g. 0.045; enables rate checks")
    p.add_argument("--max-spread-pct", type=float, default=100.0, help="skip quotes wider than this percent of mid")
    p.add_argument("--min-size", type=int, default=0, help="contracts needed on the side traded (when sizes are known)")
    p.add_argument(
        "--max-quote-age", type=float, default=None, help="drop quotes older than this many seconds at the snapshot"
    )


def cmd_scan(args: argparse.Namespace) -> int:
    chain = load(args.snapshot)
    found = scan(chain, _config(args))
    if not args.all:
        found = best_per_group(found)
    print(
        f"{chain.symbol} {chain.asof:%Y-%m-%d %H:%M} UTC  source={chain.source}  "
        f"style={chain.exercise_style.value}  quotes={len(chain.quotes)}"
    )
    if chain.source == "synthetic":
        print("Synthetic snapshot: violations were planted to demonstrate the checks.")
    if not found:
        print("No violations after costs.")
        return 0
    rows = [
        {
            "check": o.check,
            "expiry": o.expiration,
            "net $": round(o.net_edge, 2),
            "gross $": round(o.gross_edge, 2),
            "legs": "  ".join(
                f"{leg.action} {leg.quantity} {leg.instrument} {leg.strike:g}@{leg.price:.2f}"
                if leg.instrument != "STOCK"
                else f"{leg.action} {leg.quantity} STOCK@{leg.price:.2f}"
                for leg in o.legs
            ),
        }
        for o in found[: args.limit]
    ]
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_forwards(args: argparse.Namespace) -> int:
    chain = load(args.snapshot)
    fits = fit_all_forwards(chain)
    rows = [
        {
            "expiry": e,
            "T": round(f.T, 4),
            "DF": round(f.discount_factor, 6),
            "forward": round(f.forward, 4),
            "implied r": f"{f.implied_rate:.2%}",
            "implied r-q": f"{f.implied_carry(chain.underlying.mid):.2%}",
            "strikes": f.n_strikes,
            "approx": f.approximate,
        }
        for e, f in fits.items()
    ]
    print(pd.DataFrame(rows).to_string(index=False) if rows else "Not enough two-sided pairs to fit.")
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    from optarb.providers.synthetic import make_chain, sample_chain

    chain = make_chain(exercise_style=ExerciseStyle.AMERICAN, symbol="SYN") if args.american else sample_chain()
    print(save(chain, args.out))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    from optarb.study import simulate_session

    for chain in simulate_session(n_snapshots=args.n, seed=args.seed):
        save(chain, args.out)
    print(f"wrote {args.n} synthetic snapshots under {args.out}")
    return 0


def market_close(now: datetime) -> datetime:
    """The regular close on the New York day of ``now``, in UTC: 4:00 pm, or 1:00 pm on an early close.
    On a weekend or holiday it is midnight that morning, so ``--until-close`` records nothing."""
    from optarb.tradingcal import is_trading_day, session

    day = now.astimezone(NEW_YORK).date()
    if not is_trading_day(day):
        return datetime.combine(day, datetime.min.time(), NEW_YORK).astimezone(UTC)
    return session(day)[1].astimezone(UTC)


def _save_raw(payload: dict, root: str | Path, symbol: str, asof: datetime) -> Path:
    safe = symbol.replace("$", "").replace("/", "_")
    path = Path(root) / "raw" / safe / f"{safe}_{asof:%Y%m%dT%H%M%SZ}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def record_loop(
    provider,
    symbols: list[str],
    out: str | Path,
    every_minutes: float = 5.0,
    count: int | None = 1,
    until: datetime | None = None,
    max_dte: int = 60,
    strike_count: int | None = 40,
    dividend_yield: float = 0.0,
    save_raw: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = utc_now,
    log=print,
) -> list[Path]:
    """Record every symbol, then wait, until ``count`` rounds are done or ``until`` has passed."""
    written: list[Path] = []
    exhausted: set[str] = set()
    rounds = 0
    while True:
        if until is not None and now() >= until:
            break
        for symbol in symbols:
            asof = now()
            try:
                payload, chain = provider.fetch(
                    symbol, max_dte=max_dte, strike_count=strike_count, dividend_yield=dividend_yield, asof=asof
                )
            except Exhausted:
                exhausted.add(symbol)
                continue
            except Exception as exc:  # keep recording the other symbols
                print(f"{symbol}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if save_raw:
                _save_raw(payload, out, symbol, chain.asof)
            path = save(chain, out)
            written.append(path)
            note = "  (delayed quotes)" if chain.delayed else ""
            log(f"{path}  quotes={len(chain.quotes)}{note}")
        rounds += 1
        if exhausted >= set(symbols):  # a replayed source has nothing left
            break
        if count is not None and rounds >= count:
            break
        if until is not None and now() + timedelta(minutes=every_minutes) > until:
            break
        sleep(every_minutes * 60)
    return written


def _provider(args: argparse.Namespace):
    if args.source == "recorded":
        from optarb.providers.recorded import RecordedSource

        if not args.replay:
            raise SystemExit("--source recorded needs --replay PATH (a .json payload or a folder of them)")
        return RecordedSource(args.replay)
    from optarb.providers.schwab import SchwabProvider

    return SchwabProvider.from_env(token_path=args.token_path, interactive=args.login)


def _record(args: argparse.Namespace) -> list[Path]:
    if args.source == "recorded":  # replay every saved payload back to back, keeping their own timestamps
        return record_loop(
            _provider(args),
            args.symbols,
            args.out,
            count=None,
            dividend_yield=args.dividend_yield,
            save_raw=False,
            sleep=lambda _s: None,
        )
    until = market_close(utc_now()) if args.until_close else None
    if until is not None and utc_now() >= until:
        print("The regular session has closed for today; nothing recorded.")
        return []
    return record_loop(
        _provider(args),
        args.symbols,
        args.out,
        every_minutes=args.every,
        count=None if until is not None else args.count,
        until=until,
        max_dte=args.max_dte,
        strike_count=args.strikes,
        dividend_yield=args.dividend_yield,
        save_raw=args.save_raw,
    )


def cmd_record(args: argparse.Namespace) -> int:
    _record(args)
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    """Record, then run the study (violations, IV surface, vendor Greeks) over what was just recorded."""
    from optarb.study import run, write_report

    written = _record(args)
    if not written:
        return 1
    chains = [load(p) for p in written]
    print(write_report(run(chains, _config(args), rate=args.rate), args.report))
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    from optarb.setup_run import run_start

    return run_start(token_path=args.token_path, symbol=args.symbol, out=args.out)


def cmd_surface(args: argparse.Namespace) -> int:
    from optarb.surface import build_surface, write_report

    print(write_report(build_surface(load(args.snapshot)), args.out))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report what the Schwab setup is missing. Prints only yes/no facts, never a key, secret or token."""
    from optarb.providers.schwab import check_setup

    c = check_setup(args.token_path)
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    print(
        f"schwab-py installed      {yn(c.schwab_py_installed)}"
        + (f" ({c.schwab_py_version})" if c.schwab_py_version else "")
    )
    print(f"your SCHWAB_API_KEY      {yn(c.api_key_set)}")
    print(f"your SCHWAB_APP_SECRET   {yn(c.app_secret_set)}")
    age = f", signed in {c.token_age_days:.1f} days ago" if c.token_age_days is not None else ""
    print(f"token file present       {yn(c.token_file_exists)}{age}  ({c.token_file})")
    print(f"callback URL sent        {c.callback_url}  (must match the app's Callback URL exactly)")
    problems = c.problems()
    if problems:
        print("\nTo fix:")
        for line in problems:
            print(f"  - {line}")
    else:
        print("\nReady to record.")
    return 0 if c.ready else 1


def cmd_import_schwab(args: argparse.Namespace) -> int:
    from optarb.providers.recorded import stamp_of
    from optarb.providers.schwab import parse_chain

    path = Path(args.payload)
    payload = json.loads(path.read_text())
    if args.asof:
        asof = datetime.fromisoformat(args.asof)
        asof = asof.replace(tzinfo=UTC) if asof.tzinfo is None else asof.astimezone(UTC)
    elif stamped := stamp_of(path):
        asof = stamped
    else:
        asof = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    symbol = args.symbol or payload.get("symbol")
    if not symbol:
        print("No symbol in the payload; pass --symbol.", file=sys.stderr)
        return 2
    chain = parse_chain(payload, symbol=symbol, asof=asof, dividend_yield=args.dividend_yield)
    print(save(chain, args.out))
    return 0


def cmd_greeks(args: argparse.Namespace) -> int:
    from optarb.greeks import analyze, surface_summary, vendor_comparison

    chain = load(args.snapshot)
    df = analyze(chain, rate=args.rate, otm_only=args.otm)
    print(
        f"{chain.symbol} {chain.asof:%Y-%m-%d %H:%M} UTC  source={chain.source}  style={chain.exercise_style.value}"
        f"  quotes priced={len(df)}" + ("  (delayed quotes)" if chain.delayed else "")
    )
    if df.empty:
        print("No two-sided quotes to price.")
        return 0
    src = ", ".join(sorted(df["rate_source"].unique()))
    print(f"rate: {df['rate'].median():.4%} from {src}; model: {', '.join(sorted(df['model'].unique()))}")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
        print("\nSurface (vol points)")
        print(surface_summary(df if args.otm else analyze(chain, rate=args.rate, otm_only=True)).to_string(index=False))
    vc = vendor_comparison(df)
    if not vc.empty:
        with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
            print("\nAgainst the source's own IV and Greeks")
            print(vc.to_string(index=False))
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
        print(f"\n{args.csv}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    from optarb.store import SnapshotStore
    from optarb.study import run, write_report

    store = SnapshotStore(args.store)
    result = run(store.chains(args.symbol), _config(args), greeks=not args.no_greeks, rate=args.rate)
    print(write_report(result, args.out))
    return 0


def _edge_config(args: argparse.Namespace):
    from optarb.strategies import DEFINED_RISK, EdgeConfig

    structures = tuple(args.structures.split(",")) if args.structures else DEFINED_RISK
    return EdgeConfig(
        structures=structures,
        min_dte=args.min_dte,
        max_dte=args.max_dte,
        commission_per_contract=args.commission,
        fee_per_contract=args.fees,
        vol_method=args.vol_method,
        vol_stress=args.stress,
        min_iv_ratio=args.min_iv_ratio,
        max_spread_pct=args.max_spread_pct,
        min_size=args.min_size,
        max_quote_age_seconds=args.max_quote_age,
        n_paths=args.paths,
        drift=args.drift,
        slippage=args.slippage,
    )


def _add_edge_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--history", default=None,
                   help="CSV of daily bars: date, close[, open, high, low] (default data/history/SPX.csv, "
                   "which `optarb collect` keeps up to date)")  # fmt: skip
    p.add_argument("--structures", default=None, help="comma list; default the defined-risk ones")
    p.add_argument("--min-dte", type=int, default=5)
    p.add_argument("--max-dte", type=int, default=60)
    p.add_argument("--commission", type=float, default=0.65, help="dollars per contract (default 0.65)")
    p.add_argument("--fees", type=float, default=0.0, help="exchange and regulatory fees per contract")
    p.add_argument("--vol-method", choices=["ewma", "har", "trailing"], default="ewma")
    p.add_argument("--stress", type=float, default=0.25, help="realized vol this much above forecast must still pay")
    p.add_argument("--min-iv-ratio", type=float, default=1.10, help="ATM IV / forecast needed to sell vol (0 = off)")
    p.add_argument("--slippage", type=float, default=0.0,
                   help="per leg, share of the half-spread paid beyond the bid/ask (0.25 = a quarter more; "
                   "negative = fills inside the spread)")  # fmt: skip
    p.add_argument("--max-spread-pct", type=float, default=25.0, help="skip legs wider than this percent of mid")
    p.add_argument("--min-size", type=int, default=0)
    p.add_argument("--max-quote-age", type=float, default=None)
    p.add_argument("--paths", type=int, default=20_000, help="simulated paths per expiry")
    p.add_argument("--drift", choices=["carry", "historical", "zero"], default="carry")


DEFAULT_HISTORY = Path("data/history/SPX.csv")


DEFAULT_SNAPSHOT_DIRS = (Path("data/live/$XSP"), Path("data/recorded/$XSP"))


def _latest_snapshot(path: str | Path | None) -> Path:
    """A snapshot file as given, or the newest one under a folder (file names end in a UTC timestamp). With
    nothing given, the newest XSP snapshot that `optarb collect` or `optarb start` recorded."""
    if path is not None and Path(path).is_file():
        return Path(path)
    if path is not None and not Path(path).exists():
        raise SystemExit(f"optarb: {path} not found. Run `optarb start` first, or pass a snapshot file.")
    folders = [Path(path)] if path is not None else [d for d in DEFAULT_SNAPSHOT_DIRS if d.is_dir()]
    files = sorted((f for d in folders for f in d.rglob("*.parquet")), key=lambda f: f.name.rsplit("_", 1)[-1])
    if not files:
        where = path or " or ".join(str(d) for d in DEFAULT_SNAPSHOT_DIRS)
        raise SystemExit(f"optarb: no snapshots in {where}. Run `optarb start` first, then leave `optarb collect` on.")
    return files[-1]


def _history_file(path: str | None) -> Path:
    p = Path(path) if path else DEFAULT_HISTORY
    if not p.exists():
        raise SystemExit(
            f"optarb: no daily closes at {p}. `optarb collect` writes it after the close; "
            "or pass --history with any CSV of date, close."
        )
    return p


def cmd_edge(args: argparse.Namespace) -> int:
    from optarb.history import before, load_csv
    from optarb.strategies import expiry_summary, screen, to_frame

    snapshot = _latest_snapshot(args.snapshot)
    chain = load(snapshot)
    hist = before(load_csv(_history_file(args.history)), chain.asof)
    ranked = screen(chain, hist, _edge_config(args))
    print(
        f"{chain.symbol} {chain.asof:%Y-%m-%d %H:%M} UTC  source={chain.source}  history to {hist.index[-1]:%Y-%m-%d}"
    )
    if chain.source == "synthetic":
        print("Synthetic snapshot: results only show the screener working.")
    if not ranked:
        print("No candidates inside the expiry, delta, width and liquidity limits.")
        return 0
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:,.3f}".format):
        print("\nBy expiry")
        print(expiry_summary(ranked).to_string(index=False))
        df = to_frame(ranked)
        passing = df[df["passes"]]
        print(f"\n{len(passing)} of {len(df)} candidates pass.")
        cols = [
            "structure",
            "expiry",
            "legs",
            "entry $",
            "EV $",
            "EV stressed $",
            "P(profit)",
            "ES 5% $",
            "max loss $",
            "EV/capital ann.",
            "cost share",
            "IV/forecast",
            "flags",
            "why not",
        ]
        print((passing if len(passing) else df).head(args.top)[cols].to_string(index=False))
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        to_frame(ranked).to_csv(args.csv, index=False)
        print(f"\n{args.csv}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from optarb.backtest import BacktestConfig, run, write_report
    from optarb.history import load_csv
    from optarb.store import SnapshotStore

    chains = SnapshotStore(args.store).chains(args.symbol)
    cfg = BacktestConfig(
        edge=_edge_config(args),
        start_equity=args.equity,
        risk_per_trade=args.risk,
        max_open=args.max_open,
        min_days_between_entries=args.every,
        allow_american=args.allow_american,
        take_profit=args.take_profit,
        stop_loss=args.stop_loss,
        exit_dte=args.exit_dte,
    )
    print(write_report(run(chains, load_csv(_history_file(args.history)), cfg), args.out))
    return 0


def cmd_guard(args: argparse.Namespace) -> int:
    from optarb.integrity import raw_data_problems, tracked_files

    found = raw_data_problems(tracked_files())
    for line in found:
        print(f"raw data or oversized file tracked: {line}")
    print("no raw market data tracked" if not found else f"{len(found)} file(s) must come out of git")
    return 1 if found else 0


def cmd_manifest(args: argparse.Namespace) -> int:
    import json

    from optarb.integrity import build_manifest, verify_manifest

    if args.verify:
        problems = verify_manifest(json.loads(Path(args.out).read_text()), args.store)
        for line in problems:
            print(line)
        print("every listed file matches" if not problems else f"{len(problems)} file(s) differ from the manifest")
        return 1 if problems else 0
    body = build_manifest(args.store)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(body, indent=1) + "\n")
    t = body["totals"]
    print(f"{args.out}: {t['days']} days, {t['snapshots']} snapshots, {t['rows']:,} rows, no prices")
    return 0


def _repo_path(path: str) -> Path:
    """A path as given, or the same path inside the repo when run from another directory."""
    from optarb.integrity import ROOT

    return Path(path) if Path(path).exists() or Path(path).is_absolute() else ROOT / path


def _exit_overrides(args: argparse.Namespace) -> dict:
    return {k: getattr(args, k) for k in ("take_profit", "stop_loss", "exit_dte", "slippage")
            if getattr(args, k, None) is not None}  # fmt: skip


def cmd_lock_rules(args: argparse.Namespace) -> int:
    from optarb.integrity import lock_rules

    exits = _exit_overrides(args)
    args.base = _repo_path(args.base)
    if not exits:
        print("give at least one of --take-profit, --stop-loss, --exit-dte, --slippage")
        return 2
    try:
        rules = lock_rules(args.name, exits, base=args.base)
    except (ValueError, FileExistsError) as e:
        print(e)
        return 2
    print(f"locked {rules.path} on {rules.locked_on}: {rules.describe()}")
    print(f"SHA-256 {rules.sha256}, registered in docs/PREREGISTRATION.md")
    print("commit both files now; the git commit date is the public proof of when it was fixed")
    print(f"it counts only recordings from {rules.locked_on} on: `optarb realtest --rules {rules.path} ...`")
    return 0


def cmd_realtest(args: argparse.Namespace) -> int:
    import json

    from optarb.backtest import run, write_report
    from optarb.history import load_csv
    from optarb.integrity import load_rules, public_summary, registered_hash, verify_manifest
    from optarb.store import SnapshotStore

    rules = load_rules(_repo_path(args.rules))
    if registered_hash(rules_path=rules.path) != rules.sha256:
        print(f"{rules.path} does not match the hash in docs/PREREGISTRATION.md: re-lock it there first")
        return 2
    exits = _exit_overrides(args)
    if exits:
        try:
            rules = rules.with_exits(**exits)
        except ValueError as e:
            print(e)
            return 2
    print(f"rule set: {rules.path}, locked {rules.locked_on}; {rules.describe()}")
    manifest_sha = None
    if Path(args.manifest).is_file():
        manifest = json.loads(Path(args.manifest).read_text())
        problems = verify_manifest(manifest, args.store)
        if problems:
            print(f"{len(problems)} recorded file(s) differ from {args.manifest}, e.g. {problems[0]}")
            return 2
        manifest_sha = manifest["sha256"]
    try:
        recorded = SnapshotStore(args.store).chains(args.symbol)
    except FileNotFoundError:
        recorded = []
    chains = [c for c in recorded if c.asof.date() >= rules.locked_on]
    if not chains:
        print(
            f"no recorded chains on or after {rules.locked_on}: run `optarb start`, then leave `optarb collect` running"
        )
        return 1
    history = load_csv(args.history)
    result = run(chains, history, rules.backtest_config())
    private = write_report(result, args.out, title="Real-chain test (private: holds per-trade prices)")
    if not rules.locked:
        print(f"private report: {private}")
        print("exploratory run with changed exits: no public summary. To publish these exits, lock them first "
              "with `optarb lock-rules`; they then count only recordings made from that day on.")  # fmt: skip
        return 0
    public = Path(args.public)
    public.parent.mkdir(parents=True, exist_ok=True)
    public.write_text(public_summary(result, rules, history, manifest_sha))
    print(f"private report: {private}\npublic summary (aggregates only): {public}")
    return 0


def cmd_simulate_market(args: argparse.Namespace) -> int:
    from optarb.simmarket import simulate_market

    chains, path = simulate_market(args.days, vrp_ratio=args.vrp, seed=args.seed, every=args.every)
    for chain in chains:
        save(chain, args.out)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    hist = path[["close"]].copy()
    hist.index.name = "date"
    hist.to_csv(Path(args.out) / "history.csv")
    print(f"{len(chains)} synthetic daily chains (IV = {args.vrp:g} x true vol) and history.csv in {args.out}")
    return 0


def cmd_vrp_study(args: argparse.Namespace) -> int:
    from optarb.history import load_csv, sp500_from_arch
    from optarb.vrp_study import StudyConfig, run, write_report

    if args.history:
        hist, source = load_csv(args.history), args.label or Path(args.history).stem
    else:
        hist, source = sp500_from_arch(), "S&P 500 index, arch package data (Yahoo Finance)"
    cfg = StudyConfig(
        half_spread_pct=args.half_spread,
        fees_per_contract=args.fees,
        source=source,
        spot_scale=args.spot_scale,
    )
    print(write_report(run(hist, cfg), args.out))
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    from optarb.history import parse_schwab_candles
    from optarb.providers.schwab import SchwabProvider

    provider = SchwabProvider.from_env(token_path=args.token_path, interactive=args.login)
    df = parse_schwab_candles(provider.raw_price_history(args.symbol, years=args.years))
    out = Path(args.out) / f"{args.symbol.lstrip('$')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    print(f"{len(df)} daily bars, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}: {out}")
    return 0


def _plan(args: argparse.Namespace):
    from optarb.collect import CollectPlan, parse_times

    return CollectPlan(
        symbols=tuple(args.symbols),
        times=parse_times(args.times),
        out=getattr(args, "out", None) or getattr(args, "store", "data/live"),
        history_dir=None if args.no_history else args.history_dir,
        history_symbol=args.history_symbol,
        max_dte=args.max_dte,
        strikes=args.strikes,
        window_days=args.window_days or None,
        dividend_yield=args.dividend_yield,
        tolerance_minutes=args.tolerance,
        retries=args.retries,
        save_raw=args.save_raw,
    )


def cmd_collect(args: argparse.Namespace) -> int:
    """Scheduled recording. ``--due`` records whatever slot is open now and exits (for cron or a timer);
    ``--forever`` stays running and sleeps between slots. ``--plan`` prints the schedule and exits."""
    from optarb.collect import next_wake, run_due, run_forever

    plan = _plan(args)
    if args.plan:
        print(plan.describe())
        print(f"next slot: {next_wake(utc_now(), plan).astimezone(NEW_YORK):%a %Y-%m-%d %H:%M} New York")
        print(f"log: {plan.log_path}")
        return 0
    provider = _provider(args)
    if args.forever:
        run_forever(provider, plan)
        return 0
    run_due(provider, plan)
    return 0


def cmd_check_data(args: argparse.Namespace) -> int:
    from datetime import date as _date

    from optarb.datacheck import check_store

    plan = None if args.no_schedule else _plan(args)
    since = _date.fromisoformat(args.since) if args.since else None
    rep = check_store(args.store, plan=plan, since=since)
    text = rep.to_text(limit=args.limit)
    print(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n")
    if rep.errors or (args.strict and rep.warnings):
        return 1
    return 0 if rep.files else 2


def cmd_import_vendor(args: argparse.Namespace) -> int:
    """Purchased end-of-day option files to snapshots. ``--dry-run`` only reports which columns it found."""
    from optarb import vendors

    tickers = {t.strip() for t in args.tickers.split(",")} if args.tickers else None
    total = 0
    for f in args.files:
        head = pd.read_csv(f, nrows=5)
        check = vendors.check_columns(list(head.columns), args.format)
        print(f"{f}\n{check.describe()}")
        if not check.ok:
            print("Not importing this file: required columns are missing.", file=sys.stderr)
            return 2
        if args.dry_run:
            continue
        written = [save(c, args.out) for c in vendors.chains(vendors.read(f, args.format, tickers), args.format)]
        total += len(written)
        print(f"{len(written)} snapshots into {args.out}")
    if not args.dry_run and args.history and total:
        from optarb.store import SnapshotStore

        hist = vendors.daily_history(list(SnapshotStore(args.out).chains(args.symbol)))
        Path(args.history).parent.mkdir(parents=True, exist_ok=True)
        hist.to_csv(args.history)
        print(f"{args.history}: {len(hist)} daily closes from the snapshots' own underlying (15:45, not the close)")
    return 0


def cmd_iv_study(args: argparse.Namespace) -> int:
    from optarb.history import load_csv
    from optarb.iv_study import IVStudyConfig, trades, write_report
    from optarb.store import SnapshotStore

    chains = list(SnapshotStore(args.store).chains(args.symbol))
    cfg = IVStudyConfig(target_dte=args.dte, vol_method=args.vol_method, commission=args.commission, gate=args.gate)
    source = ",".join(sorted({c.source for c in chains}))
    print(write_report(trades(chains, load_csv(args.history), cfg), args.out, cfg, source))
    return 0


def cmd_fetch_public(args: argparse.Namespace) -> int:
    from optarb.public import SOURCES, fetch

    names = [n.strip().upper() for n in args.names.split(",")] if args.names else list(SOURCES)
    res = fetch(args.out, names)
    print(res.to_text())
    return 0 if "VIX" in res.saved or "VIX" not in names else 1


def cmd_public_study(args: argparse.Namespace) -> int:
    from optarb.history import load_csv
    from optarb.public import PublicStudyConfig, daily_trades, load_dir, spx_closes, write_report

    public = load_dir(args.data)
    if "VIX" not in public:
        print(f"no VIX.csv in {args.data}: run optarb fetch-public first")
        return 2
    extra = load_csv(args.spx)["close"] if args.spx else None
    spx, spx_source = spx_closes(public, extra)
    cfg = PublicStudyConfig(atm_ratio=args.atm_ratio, half_spread_pct=args.half_spread, gate=args.gate)
    loaded = "\n".join(f"{k}: {len(v):,} days, {v.index[0]:%Y-%m-%d} to {v.index[-1]:%Y-%m-%d}"
                        for k, v in public.items())  # fmt: skip
    df = daily_trades(spx, public["VIX"], cfg)
    print(write_report(df, public, spx, args.out, cfg, spx_source, loaded))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """End to end on a synthetic market, no account needed: chains, screen, backtest with exits, IV study,
    data check. Everything written is labeled synthetic. A few minutes on a laptop."""
    from optarb.backtest import BacktestConfig
    from optarb.backtest import run as backtest
    from optarb.backtest import write_report as backtest_report
    from optarb.datacheck import check_store
    from optarb.history import before
    from optarb.iv_study import IVStudyConfig, trades
    from optarb.iv_study import write_report as iv_report
    from optarb.simmarket import simulate_market
    from optarb.strategies import EdgeConfig, expiry_summary, screen

    out = Path(args.out)
    print(f"1/5  synthetic market: {args.days} trading days, IV = {args.vrp:g} x true vol (seed {args.seed})")
    chains, path = simulate_market(args.days, vrp_ratio=args.vrp, seed=args.seed, every=1)
    for chain in chains:
        save(chain, out / "chains")
    hist = path[["close"]].copy()
    hist.index.name = "date"
    hist.to_csv(out / "history.csv")
    edge = EdgeConfig(n_paths=args.paths)

    print("2/5  screen the last chain")
    last = chains[-1]
    ranked = screen(last, before(hist, last.asof), edge)
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(expiry_summary(ranked).to_string(index=False))
    print(f"     {sum(c.passes for c in ranked)} of {len(ranked)} candidates pass")

    print("3/5  backtest: entries every 5 days, take profit at 50%, close with 1 day left")
    cfg = BacktestConfig(edge=edge, take_profit=0.5, exit_dte=1)
    print("     " + str(backtest_report(backtest(chains, hist, cfg), out / "backtest", "Demo backtest")))

    print("4/5  real-IV study on the same chains (ATM straddles)")
    ivc = IVStudyConfig()
    print("     " + str(iv_report(trades(chains[:: args.iv_every], hist, ivc), out / "iv-study", ivc, "synthetic")))

    print("5/5  data check")
    rep = check_store(out / "chains")
    print("     " + rep.to_text(limit=5).replace("\n", "\n     "))
    print(f"\nDone. Reports under {out}. Synthetic data: this shows the tools working, not that anything pays.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="optarb", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="run every check on one snapshot")
    p.add_argument("snapshot")
    p.add_argument("--all", action="store_true", help="list every package, not just the best per check and expiry")
    p.add_argument("--limit", type=int, default=25)
    _add_cost_args(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("forwards", help="implied forward and discount factor per expiry")
    p.add_argument("snapshot")
    p.set_defaults(func=cmd_forwards)

    p = sub.add_parser("sample", help="write the synthetic demo snapshot")
    p.add_argument("--out", default="data/sample")
    p.add_argument("--american", action="store_true", help="a clean American chain instead")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("simulate", help="write a synthetic intraday series for the study")
    p.add_argument("--out", default="data/simulated")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(func=cmd_simulate)

    def recording_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("symbols", nargs="+", help="e.g. SPY QQQ $XSP")
        p.add_argument(
            "--source",
            choices=["schwab", "recorded"],
            default="schwab",
            help="schwab: live market data; recorded: replay saved Schwab JSON from --replay",
        )
        p.add_argument("--replay", default=None, help="with --source recorded: a .json payload or a folder of them")
        p.add_argument("--out", default="data/recorded")
        p.add_argument("--every", type=float, default=5.0, help="minutes between snapshots")
        p.add_argument("--count", type=int, default=1, help="rounds to record (ignored with --until-close)")
        p.add_argument("--until-close", action="store_true", help="keep recording until 4:00 pm New York time")
        p.add_argument("--max-dte", type=int, default=60)
        p.add_argument("--strikes", type=int, default=40, help="strikes around the money per expiry")
        p.add_argument("--dividend-yield", type=float, default=0.0)
        p.add_argument("--save-raw", action="store_true", help="also keep the raw Schwab JSON under OUT/raw")
        p.add_argument("--token-path", default=None, help="where schwab-py keeps its token (default ~/.optarb)")
        p.add_argument("--login", action="store_true", help="allow the interactive Schwab OAuth login")

    p = sub.add_parser("record", help="record Schwab option chains to Parquet (market data only)")
    recording_args(p)
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("session", help="record Schwab chains, then write the study report for what was recorded")
    recording_args(p)
    p.add_argument("--report", default="reports/session")
    _add_cost_args(p)
    p.set_defaults(func=cmd_session)

    p = sub.add_parser("start", help="first Schwab run in one go: keys, sign-in, one snapshot, schedule line")
    p.add_argument("--token-path", default=None)
    p.add_argument("--symbol", default="$XSP")
    p.add_argument("--out", default="data/recorded")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("surface", help="arbitrage-free vol surface (SVI per expiry, SSVI across) for a snapshot")
    p.add_argument("snapshot", help="a .parquet snapshot")
    p.add_argument("--out", default="reports/surface/report.md")
    p.set_defaults(func=cmd_surface)

    p = sub.add_parser("doctor", help="check the Schwab setup without printing any secret")
    p.add_argument("--token-path", default=None)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("import-schwab", help="turn a saved Schwab option-chain JSON into a snapshot")
    p.add_argument("payload")
    p.add_argument("--out", default="data/recorded")
    p.add_argument("--symbol", default=None)
    p.add_argument("--asof", default=None, help="ISO time of the quotes; default from the file name or its mtime")
    p.add_argument("--dividend-yield", type=float, default=0.0)
    p.set_defaults(func=cmd_import_schwab)

    p = sub.add_parser("greeks", help="implied vol and Greeks for one snapshot, against the source's own")
    p.add_argument("snapshot")
    p.add_argument("--rate", type=float, default=None, help="rate for American chains (default: the source's)")
    p.add_argument("--otm", action="store_true", help="out-of-the-money quotes only")
    p.add_argument("--csv", default=None, help="write the per-contract table here")
    p.set_defaults(func=cmd_greeks)

    p = sub.add_parser("study", help="run the study over a folder of snapshots and write a report")
    p.add_argument("store")
    p.add_argument("--out", default="reports/study")
    p.add_argument("--symbol", default=None)
    p.add_argument("--no-greeks", action="store_true", help="skip the IV surface and vendor Greek sections")
    _add_cost_args(p)
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("edge", help="rank premium trades on one snapshot by expected value after costs")
    p.add_argument("snapshot", nargs="?", default=None,
                   help="a snapshot file, or a folder to use its newest one (default: the newest XSP snapshot "
                   "you recorded)")  # fmt: skip
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--csv", default=None, help="write every candidate here")
    _add_edge_args(p)
    p.set_defaults(func=cmd_edge)

    p = sub.add_parser("backtest", help="walk-forward backtest of the edge screener over a folder of snapshots")
    p.add_argument("store")
    p.add_argument("--out", default="reports/backtest")
    p.add_argument("--symbol", default=None)
    p.add_argument("--equity", type=float, default=100_000.0)
    p.add_argument("--risk", type=float, default=0.02, help="max loss per new trade, fraction of equity")
    p.add_argument("--max-open", type=int, default=4)
    p.add_argument("--every", type=int, default=5, help="calendar days between entries")
    p.add_argument("--take-profit", type=float, default=None, help="close at this fraction of max gain, e.g. 0.5")
    p.add_argument("--stop-loss", type=float, default=None, help="close at a loss of this multiple of the credit")
    p.add_argument("--exit-dte", type=int, default=None, help="close with this many calendar days left")
    p.add_argument("--allow-american", action="store_true", help="trade American chains, with early assignment")
    _add_edge_args(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("guard", help="fail if raw market data or an oversized file is tracked in git")
    p.set_defaults(func=cmd_guard)

    p = sub.add_parser("manifest", help="hashes and row counts of your recordings, with no prices, to publish")
    p.add_argument("store", nargs="?", default="data/live")
    p.add_argument("--out", default="docs/results/real_chain/manifest.json")
    p.add_argument("--verify", action="store_true", help="check the recordings still match the manifest")
    p.set_defaults(func=cmd_manifest)

    exit_help = {
        "take_profit": "close at this fraction of max gain (default set: 0.5)",
        "stop_loss": "close at a loss of this multiple of the credit (default set: 2.0)",
        "exit_dte": "close with this many calendar days left (default set: 1)",
        "slippage": "fill this share of the half-spread beyond bid/ask (default set: 0.5)",
    }

    def exit_flags(parser):
        for key, text in exit_help.items():
            kind = int if key == "exit_dte" else float
            parser.add_argument("--" + key.replace("_", "-"), type=kind, default=None, help=text)

    p = sub.add_parser("lock-rules", help="lock your own exits as a new dated rule set with its own hash")
    p.add_argument("name", help="lower-case name for the set, e.g. tp60-stop3")
    p.add_argument("--base", default="research/locked_rules.json", help="rule set to copy everything else from")
    exit_flags(p)
    p.set_defaults(func=cmd_lock_rules)

    p = sub.add_parser("realtest", help="the locked real-chain test on your recordings; writes a public summary")
    p.add_argument("store", nargs="?", default="data/live")
    p.add_argument("--rules", default="research/locked_rules.json", help="a registered rule set")
    exit_flags(p)
    p.add_argument("--history", required=True, help="CSV of daily index closes, e.g. from `optarb history`")
    p.add_argument("--symbol", default=None)
    p.add_argument("--manifest", default="docs/results/real_chain/manifest.json")
    p.add_argument("--public", default="docs/results/real_chain/summary.md", help="aggregates only, safe to commit")
    p.add_argument("--out", default="reports/realtest")
    p.set_defaults(func=cmd_realtest)

    p = sub.add_parser("simulate-market", help="synthetic daily chains with a known vol premium, for the backtest")
    p.add_argument("--out", default="data/simmarket")
    p.add_argument("--days", type=int, default=500)
    p.add_argument("--vrp", type=float, default=1.2, help="implied vol as a multiple of the true vol")
    p.add_argument("--every", type=int, default=5, help="write a chain every N trading days")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_simulate_market)

    p = sub.add_parser("vrp-study", help="break-even vol premium for index short vol, from price history alone")
    p.add_argument("--history", default=None, help="CSV of daily bars; default the S&P 500 data bundled with arch")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default="reports/vrp")
    p.add_argument("--half-spread", type=float, default=0.01, help="per leg, fraction of the leg's price")
    p.add_argument("--fees", type=float, default=0.65, help="dollars per contract per leg")
    p.add_argument("--spot-scale", type=float, default=0.1, help="0.1 sizes SPX levels like XSP")
    p.set_defaults(func=cmd_vrp_study)

    def plan_args(p: argparse.ArgumentParser, symbols_positional: bool = True) -> None:
        if symbols_positional:
            p.add_argument("symbols", nargs="*", default=["$XSP", "$SPX"], help="default $XSP $SPX")
        else:
            p.add_argument("--symbols", nargs="+", default=["$XSP", "$SPX"])
        p.add_argument("--times", default="10:00,12:30,15:45", help="New York times, comma separated")
        p.add_argument("--max-dte", type=int, default=70)
        p.add_argument("--strikes", type=int, default=150, help="strikes each side of the money per expiry")
        p.add_argument(
            "--window-days", type=int, default=14, help="fetch expiries in windows this long (0 = one request)"
        )
        p.add_argument("--dividend-yield", type=float, default=0.0)
        p.add_argument("--tolerance", type=int, default=20, help="minutes after a slot that still count for it")
        p.add_argument("--retries", type=int, default=3)
        p.add_argument("--history-dir", default="data/history")
        p.add_argument("--history-symbol", default="$SPX")
        p.add_argument("--no-history", action="store_true", help="don't pull daily bars after the close")
        p.add_argument("--save-raw", action="store_true", help="also keep the raw Schwab JSON under OUT/raw")

    p = sub.add_parser("collect", help="scheduled recording for months: run from cron/systemd or leave running")
    plan_args(p)
    p.add_argument("--out", default="data/live")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--due", action="store_true", help="record any slot open now, then exit (cron every 5 min)")
    mode.add_argument("--forever", action="store_true", help="stay running and sleep between slots")
    mode.add_argument("--plan", action="store_true", help="print the schedule and the next slot, then exit")
    p.add_argument("--source", choices=["schwab", "recorded"], default="schwab")
    p.add_argument("--replay", default=None)
    p.add_argument("--token-path", default=None)
    p.add_argument("--login", action="store_true", help="allow the interactive Schwab OAuth login")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("check-data", help="check recorded snapshots are clean and the schedule was kept")
    p.add_argument("store", nargs="?", default="data/live")
    plan_args(p, symbols_positional=False)
    p.add_argument("--since", default=None, help="only snapshots on or after this New York date (YYYY-MM-DD)")
    p.add_argument("--no-schedule", action="store_true", help="skip the missed-slot and history checks")
    p.add_argument("--strict", action="store_true", help="exit 1 on warnings too")
    p.add_argument("--limit", type=int, default=40, help="detail lines to print")
    p.add_argument("--report", default=None, help="also write the report to this file")
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("import-vendor", help="turn purchased EOD option files (Cboe DataShop, ORATS) into snapshots")
    p.add_argument("files", nargs="+", help="CSV files (or .zip/.gz holding one CSV each)")
    p.add_argument("--format", choices=["cboe", "orats"], required=True)
    p.add_argument("--tickers", default="SPX,SPXW,XSP", help="underlyings to keep, comma separated")
    p.add_argument("--out", default="data/vendor")
    p.add_argument("--history", default=None, help="also write a close-only history CSV from the snapshots")
    p.add_argument("--symbol", default=None, help="with --history: which underlying, e.g. $SPX")
    p.add_argument("--dry-run", action="store_true", help="check the columns and stop")
    p.set_defaults(func=cmd_import_vendor)

    p = sub.add_parser("iv-study", help="sell ATM straddles at real IV and group the results by IV / forecast")
    p.add_argument("store")
    p.add_argument("--history", required=True, help="CSV of daily closes covering every expiry")
    p.add_argument("--symbol", default=None)
    p.add_argument("--dte", type=int, default=30)
    p.add_argument("--vol-method", choices=["ewma", "har", "trailing"], default="ewma")
    p.add_argument("--commission", type=float, default=0.65)
    p.add_argument("--gate", type=float, default=1.10)
    p.add_argument("--out", default="reports/iv-study")
    p.set_defaults(func=cmd_iv_study)

    p = sub.add_parser("fetch-public", help="download free Cboe VIX and strategy-index history and FRED S&P 500")
    p.add_argument("--out", default="data/public")
    p.add_argument("--names", default=None, help="comma separated, e.g. VIX,VIX3M,PUT; default all")
    p.set_defaults(func=cmd_fetch_public)

    p = sub.add_parser("public-study", help="the history test on free data: VIX vs forecast, crashes, Cboe indexes")
    p.add_argument("--data", default="data/public")
    p.add_argument("--spx", default=None, help="CSV of S&P 500 closes; default arch's 1999-2018 file plus FRED")
    p.add_argument("--atm-ratio", type=float, default=1.0, help="ATM vol as a fraction of VIX (0.9 allows for skew)")
    p.add_argument("--half-spread", type=float, default=0.01, help="fraction of premium paid on the sale")
    p.add_argument("--gate", type=float, default=1.10)
    p.add_argument("--out", default="reports/public")
    p.set_defaults(func=cmd_public_study)

    p = sub.add_parser("demo", help="run everything end to end on a synthetic market (no account needed)")
    p.add_argument("--out", default="reports/demo")
    p.add_argument("--days", type=int, default=250)
    p.add_argument("--vrp", type=float, default=1.25, help="implied vol as a multiple of the true vol")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--paths", type=int, default=5_000)
    p.add_argument("--iv-every", type=int, default=2, help="use every Nth day in the IV study")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("history", help="save daily price bars from Schwab to CSV (market data only)")
    p.add_argument("symbol", help="e.g. SPY or $SPX")
    p.add_argument("--years", type=int, default=20)
    p.add_argument("--out", default="data/history")
    p.add_argument("--token-path", default=None)
    p.add_argument("--login", action="store_true")
    p.set_defaults(func=cmd_history)
    return parser


def main(argv: list[str] | None = None) -> int:
    from optarb.credentials import CredentialsError
    from optarb.setup_run import load_env_file

    load_env_file()  # ~/.optarb.env (or $OPTARB_ENV), never overriding what is already set
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except CredentialsError as exc:  # no credentials of the user's own: say how to fix it, no traceback
        print(f"optarb: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
