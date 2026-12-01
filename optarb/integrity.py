"""Keep recorded market data private while letting anyone check the published results.

Three pieces, all standard library apart from pyarrow for row counts:

- ``guard``: flags tracked files that look like raw quotes (Parquet, Schwab chain JSON, CSVs with bid and ask
  columns, anything under ``data/``) or that are too big. CI runs it, so a recording can't be pushed by
  mistake. Schwab's terms bar redistributing its market data; this is how the repo keeps to that.
- ``manifest``: one line per recorded symbol and day, with a SHA-256 of every file and its row count. It holds
  no prices. Published, it shows the data exists and lets the owner prove later runs used the same files.
- ``locked rules``: the real-chain test's settings, fixed in ``research/locked_rules.json`` before the test
  runs. Its SHA-256 is printed in ``docs/PREREGISTRATION.md`` and checked by a test, so any change to the
  rules shows up as a dated commit. Users can lock their own exits with ``lock_rules``: each set gets its
  own file under ``research/rules/``, its own lock date and its own registered hash.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

MAX_BYTES = 1_000_000  # a tracked file over 1 MB needs a reason
RAW_SUFFIXES = {".parquet", ".feather", ".arrow", ".h5", ".hdf5", ".pkl", ".pickle", ".zst"}
ALLOWED = {
    "tests/fixtures/schwab_spy_chain.json",  # synthetic, written by tests/fixtures/make_schwab_fixture.py
}
_QUOTE_HEADER = re.compile(r"\bbid\b.*\bask\b|\bask\b.*\bbid\b", re.IGNORECASE)
_STAMP = re.compile(r"(\d{8})T\d{6}Z")
ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "research" / "locked_rules.json"
PREREG = ROOT / "docs" / "PREREGISTRATION.md"
RULES_DIR = ROOT / "research" / "rules"
EXITS = ("take_profit", "stop_loss", "exit_dte", "slippage")  # slippage sits under "edge", the rest under "backtest"
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- guard -----------------------------------------------------------------------------------------------


def tracked_files(root: str | Path = ROOT) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    return [p for p in out.stdout.decode().split("\0") if p]


def raw_data_problems(paths: list[str], root: str | Path = ROOT) -> list[str]:
    """Why each of ``paths`` (relative to ``root``) looks like raw market data or is too big; empty if none."""
    problems = []
    for rel in paths:
        if rel in ALLOWED:
            continue
        p = Path(root) / rel
        if not p.is_file():
            continue
        parts = Path(rel).parts
        if parts and parts[0] == "data":
            problems.append(f"{rel}: under data/, where recordings live")
        elif p.suffix.lower() in RAW_SUFFIXES:
            problems.append(f"{rel}: {p.suffix} files hold recorded chains")
        elif p.stat().st_size > MAX_BYTES:
            problems.append(f"{rel}: {p.stat().st_size:,} bytes, over the {MAX_BYTES:,} limit")
        elif p.suffix.lower() == ".json" and b'"callExpDateMap"' in p.read_bytes():
            problems.append(f"{rel}: a Schwab option chain")
        elif p.suffix.lower() == ".csv":
            with open(p, errors="replace") as f:
                if _QUOTE_HEADER.search(f.readline()):
                    problems.append(f"{rel}: a CSV with bid and ask columns")
    return problems


# --- manifest --------------------------------------------------------------------------------------------


def build_manifest(store: str | Path) -> dict:
    """Hashes and row counts of every recorded snapshot (Parquet) and raw Schwab response (JSON) under ``store``."""
    import pyarrow.parquet as pq

    store = Path(store)
    days: dict[tuple[str, str], dict] = {}
    for p in sorted(store.rglob("*")):
        rel = p.relative_to(store)
        if not p.is_file() or "_log" in rel.parts or p.suffix not in (".parquet", ".json"):
            continue
        m = _STAMP.search(p.name)
        if not m:
            continue
        raw = rel.parts[0] == "raw"
        symbol = (rel.parts[1] if raw else rel.parts[0]) if len(rel.parts) > 1 else ""
        day = datetime.strptime(m.group(1), "%Y%m%d").date().isoformat()
        entry = days.setdefault((symbol, day), {"symbol": symbol, "date": day, "snapshots": 0, "rows": 0, "files": []})
        f = {"file": rel.as_posix(), "sha256": sha256(p)}
        if p.suffix == ".parquet":
            f["rows"] = pq.read_metadata(p).num_rows
            entry["snapshots"] += 1
            entry["rows"] += f["rows"]
        entry["files"].append(f)
    out = []
    for entry in days.values():
        entry["sha256"] = hashlib.sha256("\n".join(sorted(f["sha256"] for f in entry["files"])).encode()).hexdigest()
        out.append(entry)
    out.sort(key=lambda e: (e["date"], e["symbol"]))
    body = {
        "about": "Fingerprints of the recorded option chains behind the real-chain results. No prices are included.",
        "days": out,
        "totals": {"days": len({e["date"] for e in out}), "snapshots": sum(e["snapshots"] for e in out),
                   "rows": sum(e["rows"] for e in out)},
    }  # fmt: skip
    body["sha256"] = hashlib.sha256("\n".join(e["sha256"] for e in out).encode()).hexdigest()
    body["generated"] = datetime.now(UTC).isoformat(timespec="seconds")
    return body


def verify_manifest(manifest: dict, store: str | Path) -> list[str]:
    """Every file the manifest lists must exist under ``store`` with the same hash; empty list if so."""
    problems = []
    for entry in manifest.get("days", []):
        for f in entry["files"]:
            p = Path(store) / f["file"]
            if not p.is_file():
                problems.append(f"missing: {f['file']}")
            elif sha256(p) != f["sha256"]:
                problems.append(f"changed: {f['file']}")
    return problems


# --- locked rules ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LockedRules:
    locked_on: date
    backtest: dict
    edge: dict
    stress_drop: float
    stress_days: int
    sha256: str | None  # None for an exploratory set that was never locked
    path: str = "research/locked_rules.json"
    pass_if: str = ""

    @property
    def exits(self) -> dict:
        return {**{k: self.backtest.get(k) for k in EXITS[:3]}, "slippage": self.edge.get("slippage")}

    @property
    def locked(self) -> bool:
        return self.sha256 is not None

    def describe(self) -> str:
        e = self.exits
        tp = "none" if e["take_profit"] is None else f"{e['take_profit']:.0%} of max gain"
        sl = "none" if e["stop_loss"] is None else f"{e['stop_loss']:g}x the credit"
        dte = "hold to expiry" if e["exit_dte"] is None else f"{e['exit_dte']} day(s) left"
        return f"take profit {tp}, stop {sl}, close with {dte}, slippage {e['slippage']:g}"

    def with_exits(self, **exits) -> LockedRules:
        """An unlocked copy with some exits changed: fine to explore with, never published."""
        check_exits(exits)
        bt = {**self.backtest, **{k: v for k, v in exits.items() if k in EXITS[:3]}}
        edge = {**self.edge, **({"slippage": exits["slippage"]} if "slippage" in exits else {})}
        return LockedRules(self.locked_on, bt, edge, self.stress_drop, self.stress_days, None,
                           f"{self.path} with changed exits (not locked)", self.pass_if)  # fmt: skip

    def backtest_config(self):
        from optarb.backtest import BacktestConfig
        from optarb.strategies import EdgeConfig

        edge = dict(self.edge)
        edge["structures"] = tuple(edge["structures"])
        edge["short_delta"] = tuple(edge["short_delta"])
        return BacktestConfig(edge=EdgeConfig(**edge), **self.backtest)


def check_exits(exits: dict) -> None:
    bad = set(exits) - set(EXITS)
    if bad:
        raise ValueError(f"unknown exit setting(s): {sorted(bad)}")
    tp, sl, dte, slip = (exits.get(k) for k in EXITS)
    if tp is not None and not 0 < tp <= 1:
        raise ValueError("take_profit is a fraction of max gain, above 0 and at most 1")
    if sl is not None and sl <= 0:
        raise ValueError("stop_loss is a multiple of the credit and must be above 0")
    if dte is not None and (int(dte) != dte or dte < 0):
        raise ValueError("exit_dte is a whole number of days, 0 or more")
    if "slippage" in exits and (slip is None or slip < 0):
        raise ValueError("slippage is a share of the half-spread, 0 or more")


def _rel(path: Path, root: Path = ROOT) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_rules(path: str | Path = RULES, root: str | Path = ROOT) -> LockedRules:
    raw = json.loads(Path(path).read_text())
    return LockedRules(
        locked_on=date.fromisoformat(raw["locked_on"]),
        backtest=raw["backtest"],
        edge=raw["edge"],
        stress_drop=raw["stress"]["drop"],
        stress_days=raw["stress"]["days"],
        sha256=sha256(path),
        path=_rel(Path(path), Path(root)),
        pass_if=raw.get("pass_if", ""),
    )


def registered_hash(prereg: str | Path = PREREG, rules_path: str = "research/locked_rules.json") -> str | None:
    pattern = rf"SHA-256 of {re.escape(rules_path)}:\s*`([0-9a-f]{{64}})`"
    m = re.search(pattern, Path(prereg).read_text())
    return m.group(1) if m else None


def lock_rules(name: str, exits: dict, base: str | Path = RULES, root: str | Path = ROOT,
               prereg: str | Path = PREREG, today: date | None = None) -> LockedRules:  # fmt: skip
    """Write research/rules/<name>.json from ``base`` with new exits, dated today, and register its hash.

    The lock date is always today: a rule set only counts recordings made on or after the day it was fixed,
    so it can never be fitted to data it is then tested on. An existing set is never overwritten.
    """
    if not _NAME.match(name):
        raise ValueError("name: lower-case letters, digits and hyphens, e.g. tp60-stop3")
    check_exits(exits)
    root = Path(root)
    out = root / "research" / "rules" / f"{name}.json"
    if out.exists():
        raise FileExistsError(f"{_rel(out, root)} is already locked; pick a new name")
    raw = json.loads(Path(base).read_text())
    for k, v in exits.items():
        (raw["edge"] if k == "slippage" else raw["backtest"])[k] = v
    raw["locked_on"] = (today or datetime.now(UTC).date()).isoformat()
    raw["purpose"] = (f"Exit set '{name}', based on {_rel(Path(base), root)}. Only snapshots taken on or after "
                      "locked_on count for it. It is never edited: lock a new name to change anything.")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(raw, indent=2) + "\n")
    rules = load_rules(out, root)
    with Path(prereg).open("a") as f:
        f.write(f"- `{name}`, locked {rules.locked_on}: {rules.describe()}. "
                f"SHA-256 of {rules.path}: `{rules.sha256}`\n")  # fmt: skip
    return rules


def registered_rule_files(root: str | Path = ROOT) -> list[Path]:
    return [Path(root) / "research" / "locked_rules.json", *sorted((Path(root) / "research" / "rules").glob("*.json"))]


# --- real-chain test -------------------------------------------------------------------------------------


def stress_flags(trades, history, drop: float, days: int) -> list[bool]:
    """True for a trade whose close came after the index fell ``drop`` or more over ``days`` trading days."""
    close = history["close"]
    fall = close / close.shift(days) - 1
    out = []
    for t in trades:
        when = t.closed or t.expiration
        f = fall[fall.index <= str(when)]
        out.append(bool(len(f) and f.iloc[-days:].min() <= -drop))
    return out


def _stats(pnls: list[float]) -> dict:
    import math

    n = len(pnls)
    mean = sum(pnls) / n if n else None
    t = None
    if n > 1:
        sd = math.sqrt(sum((x - mean) ** 2 for x in pnls) / (n - 1))
        t = mean / (sd / math.sqrt(n)) if sd > 0 else None
    win = sum(x > 0 for x in pnls) / n if n else None
    return {"settled trades": n, "mean P&L $": mean, "t-stat": t, "win rate": win, "worst $": min(pnls) if n else None}


def public_summary(result, rules: LockedRules, history, manifest_sha: str | None) -> str:
    """Aggregates only: no strikes, no prices, no per-trade rows, so it can be published."""
    if not rules.locked:
        raise ValueError("only a locked, registered rule set can be published; lock it with `optarb lock-rules`")
    done = [t for t in result.trades if t.pnl is not None]
    flags = stress_flags(done, history, rules.stress_drop, rules.stress_days)
    groups = {
        "All out-of-sample trades": [t.pnl for t in done],
        f"Stress windows (index down {rules.stress_drop:.0%}+ over {rules.stress_days} days)": [
            t.pnl for t, s in zip(done, flags, strict=True) if s
        ],
        "Outside stress windows": [t.pnl for t, s in zip(done, flags, strict=True) if not s],
    }

    def fmt(v, kind):
        if v is None:
            return "n/a"
        return {"pct": f"{v:.0%}", "t": f"{v:.2f}", "usd": f"{v:,.0f}"}.get(kind, str(v))

    lines = [
        "# Real-chain test: public summary",
        "",
        f"Rule set: `{rules.path}`, locked on {rules.locked_on}, SHA-256 `{rules.sha256}` (see "
        "docs/PREREGISTRATION.md).",
        f"Exits: {rules.describe()}.",
        f"Out of sample: only snapshots taken on or after {rules.locked_on}.",
        f"Data: manifest SHA-256 `{manifest_sha}`." if manifest_sha else "Data: no manifest given.",
        f"Snapshots seen: {result.entry_days_seen} entry days, {result.entry_days_with_pass} with a passing trade.",
        "",
        "| Group | Settled trades | Mean P&L $ | t-stat | Win rate | Worst $ |",
        "|---|---|---|---|---|---|",
    ]
    for name, pnls in groups.items():
        s = _stats(pnls)
        lines.append(f"| {name} | {s['settled trades']} | {fmt(s['mean P&L $'], 'usd')} | {fmt(s['t-stat'], 't')} | "
                     f"{fmt(s['win rate'], 'pct')} | {fmt(s['worst $'], 'usd')} |")  # fmt: skip
    s = _stats(groups["All out-of-sample trades"])
    passed = s["settled trades"] >= 30 and (s["mean P&L $"] or 0) > 0 and (s["t-stat"] or 0) >= 2
    lines += ["", f"Pass rule, fixed in advance: {rules.pass_if}.",
              f"Result: **{'pass' if passed else 'not passed yet'}**.", ""]  # fmt: skip
    return "\n".join(lines)


if __name__ == "__main__":  # CI: python optarb/integrity.py
    import sys

    found = raw_data_problems(tracked_files())
    for line in found:
        print(f"raw data or oversized file tracked: {line}")
    sys.exit(1 if found else 0)
