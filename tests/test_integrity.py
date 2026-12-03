"""Raw-data guard, data manifest, locked rules and the public summary of the real-chain test."""

from __future__ import annotations

import json

import pytest

from optarb import integrity
from optarb.backtest import BacktestConfig, run
from optarb.cli import main
from optarb.simmarket import simulate_market
from optarb.snapshot import save
from optarb.strategies import EdgeConfig


def test_guard_flags_recordings_and_big_files(tmp_path):
    files = {
        "data/recorded/SPX/x.txt": "x",
        "notes/chain.parquet": "x",
        "notes/raw.json": '{"symbol": "SPX", "callExpDateMap": {}}',
        "notes/quotes.csv": "strike,bid,ask\n5000,1,2\n",
        "notes/big.txt": "x" * (integrity.MAX_BYTES + 1),
        "notes/fine.csv": "date,close\n2024-01-02,4700\n",
        "notes/fine.json": '{"a": 1}',
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    flagged = {line.split(":")[0] for line in integrity.raw_data_problems(list(files), tmp_path)}
    assert flagged == {"data/recorded/SPX/x.txt", "notes/chain.parquet", "notes/raw.json", "notes/quotes.csv",
                       "notes/big.txt"}  # fmt: skip


def test_repo_tracks_no_raw_data():
    assert integrity.raw_data_problems(integrity.tracked_files()) == []


def test_rules_are_locked_and_load():
    rules = integrity.load_rules()
    assert integrity.registered_hash() == rules.sha256, "re-lock: put the new hash in docs/PREREGISTRATION.md"
    cfg = rules.backtest_config()
    assert cfg.edge.min_iv_ratio == pytest.approx(1.10) and cfg.edge.slippage == pytest.approx(0.5)


def test_manifest_holds_hashes_not_prices_and_catches_changes(tmp_path):
    chains, _ = simulate_market(n_days=3, warmup_days=10, seed=3, every=1, n_strikes=11)
    for chain in chains:
        save(chain, tmp_path)
    m = integrity.build_manifest(tmp_path)
    assert m["totals"]["snapshots"] == len(chains) and m["totals"]["rows"] > 0
    text = json.dumps(m).lower()
    assert "bid" not in text and "ask" not in text
    assert integrity.verify_manifest(m, tmp_path) == []
    target = tmp_path / m["days"][0]["files"][0]["file"]
    target.write_bytes(target.read_bytes() + b"\0")
    assert integrity.verify_manifest(m, tmp_path) == [f"changed: {m['days'][0]['files'][0]['file']}"]


def test_public_summary_is_aggregates_only():
    chains, path = simulate_market(n_days=60, warmup_days=320, vrp_ratio=1.4, seed=2, every=10, n_strikes=21)
    res = run(chains, path[["close"]], BacktestConfig(edge=EdgeConfig(n_paths=2000), min_history_days=250))
    assert any(t.pnl is not None for t in res.trades)
    text = integrity.public_summary(res, integrity.load_rules(), path[["close"]], "abc")
    assert "All out-of-sample trades" in text and "Stress windows" in text and "Pass rule" in text
    legs = [t.legs for t in res.trades]
    assert not any(leg in text for leg in legs), "no strikes or legs in the public summary"


def test_realtest_refuses_unlocked_rules(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(integrity, "registered_hash", lambda *a, **k: "0" * 64)
    assert main(["realtest", str(tmp_path), "--history", "x.csv"]) == 2
    assert "does not match" in capsys.readouterr().out


def test_every_rule_set_is_registered():
    for path in integrity.registered_rule_files():
        rules = integrity.load_rules(path)
        assert integrity.registered_hash(rules_path=rules.path) == rules.sha256, f"{rules.path} is not registered"


def test_default_exits_are_the_ones_he_kept():
    e = integrity.load_rules().exits
    assert e == {"take_profit": 0.5, "stop_loss": 2.0, "exit_dte": 1, "slippage": 0.5}


def test_lock_rules_makes_a_new_dated_set_with_its_own_hash(tmp_path):
    from datetime import date

    prereg = tmp_path / "PREREG.md"
    prereg.write_text("# rules\n")
    rules = integrity.lock_rules("tp60-stop3", {"take_profit": 0.6, "stop_loss": 3.0}, root=tmp_path,
                                 prereg=prereg, today=date(2027, 1, 4))  # fmt: skip
    assert rules.path == "research/rules/tp60-stop3.json" and rules.locked_on == date(2027, 1, 4)
    assert rules.exits == {"take_profit": 0.6, "stop_loss": 3.0, "exit_dte": 1, "slippage": 0.5}
    assert rules.sha256 != integrity.load_rules().sha256
    assert integrity.registered_hash(prereg, rules.path) == rules.sha256
    assert rules.backtest_config().take_profit == pytest.approx(0.6)
    with pytest.raises(FileExistsError):
        integrity.lock_rules("tp60-stop3", {"take_profit": 0.7}, root=tmp_path, prereg=prereg)
    with pytest.raises(ValueError):
        integrity.lock_rules("bad", {"take_profit": 1.5}, root=tmp_path, prereg=prereg)


def test_changed_exits_without_a_lock_are_never_published():
    rules = integrity.load_rules().with_exits(take_profit=0.7)
    assert not rules.locked and rules.exits["take_profit"] == 0.7 and rules.exits["stop_loss"] == 2.0
    with pytest.raises(ValueError):
        integrity.public_summary(None, rules, None, None)


def test_public_summary_names_its_rule_set():
    chains, path = simulate_market(n_days=40, warmup_days=320, vrp_ratio=1.4, seed=2, every=10, n_strikes=21)
    res = run(chains, path[["close"]], BacktestConfig(edge=EdgeConfig(n_paths=1000), min_history_days=250))
    rules = integrity.load_rules()
    text = integrity.public_summary(res, rules, path[["close"]], None)
    assert "research/locked_rules.json" in text and rules.sha256 in text and "take profit 50%" in text
