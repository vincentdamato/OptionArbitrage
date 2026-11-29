"""The vol surface, the slippage fill model and the one-command Schwab first run."""

from __future__ import annotations

import math
import os
import stat
from datetime import date

import numpy as np
import pytest

from optarb import surface
from optarb.arbitrage import BUY, SELL
from optarb.models import OptionQuote, Right
from optarb.setup_run import load_env_file, read_env_file, run_start, schedule_line, write_env_file
from optarb.simmarket import chain_for_day
from optarb.strategies import fill_price


@pytest.fixture(scope="module")
def chain():
    return chain_for_day(date(2024, 3, 4), 5000, 0.15, 1.2, n_strikes=61, rate=0.04)


def test_surface_recovers_forward_and_atm_vol_and_is_arbitrage_free(chain):
    s = surface.build_surface(chain)
    assert len(s.slices) >= 5 and s.ssvi is not None
    p = s.ssvi
    assert p.eta * (1 + abs(p.rho)) <= 2 + 1e-9 and 0 < p.gamma <= 0.5
    tab = s.table()
    assert np.allclose(tab["atm iv"], 0.18, atol=0.01)  # simmarket prices at 1.2 x 15% ATM
    assert (tab["skew (dIV/dk at the money)"] < 0).all()  # equity-style skew: puts richer
    assert (tab["25d risk reversal"] > 0).all()
    assert tab["ssvi butterfly ok, k -1 to 1"].all() and tab["ssvi calendar ok"].all()
    assert tab["svi rmse (vol pts)"].max() < 0.5 and tab["svi inside bid/ask"].min() > 0.8
    for sl in s.slices:  # forward from parity: carry at the 4% rate the chain was priced with
        assert sl.forward == pytest.approx(5000 * math.exp(0.04 * sl.T), rel=2e-4)


def test_density_check_catches_butterfly_arbitrage():
    k = np.linspace(-1, 1, 201)
    bad = surface.SVI(a=-0.05, b=0.8, rho=-0.95, m=0.0, sigma=0.05)  # far too steep a left wing
    assert surface.density_g(bad.w(k), bad.dw(k), bad.d2w(k), k).min() < 0
    good = surface.SVI(a=0.01, b=0.05, rho=-0.5, m=0.0, sigma=0.2)
    assert surface.density_g(good.w(k), good.dw(k), good.d2w(k), k).min() >= 0


def test_report_writes(chain, tmp_path):
    text = surface.write_report(surface.build_surface(chain), tmp_path / "r.md")
    assert "SSVI: rho" in text and "25d risk reversal" in text


def test_fill_price_slippage():
    q = OptionQuote(100.0, date(2024, 4, 19), Right.PUT, bid=1.00, ask=1.20)
    assert fill_price(q, SELL) == 1.00 and fill_price(q, BUY) == 1.20
    assert fill_price(q, SELL, 0.5) == pytest.approx(0.95) and fill_price(q, BUY, 0.5) == pytest.approx(1.25)
    assert fill_price(q, SELL, -1.0) == pytest.approx(1.10)  # all the way to the mid
    assert fill_price(OptionQuote(100.0, date(2024, 4, 19), Right.PUT, 0.0, 0.05), SELL, 1.0) == 0.0


# --- optarb start ---------------------------------------------------------------------------------------------


def test_env_file_round_trip_keeps_values_private_and_does_not_override(tmp_path, monkeypatch):
    path = tmp_path / ".optarb.env"
    write_env_file(path, {"SCHWAB_API_KEY": "k1", "SCHWAB_CALLBACK_URL": "https://127.0.0.1:8182/"})
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert read_env_file(path)["SCHWAB_CALLBACK_URL"] == "https://127.0.0.1:8182/"
    monkeypatch.setenv("SCHWAB_API_KEY", "already")
    monkeypatch.delenv("SCHWAB_CALLBACK_URL", raising=False)
    assert load_env_file(path) == ["SCHWAB_CALLBACK_URL"]
    assert os.environ["SCHWAB_API_KEY"] == "already"


def test_placeholders_in_the_example_are_not_loaded(tmp_path, monkeypatch):
    path = tmp_path / "e"
    path.write_text("SCHWAB_API_KEY=your-app-key\nexport SCHWAB_APP_SECRET='your-app-secret'  # x\n")
    monkeypatch.delenv("SCHWAB_API_KEY", raising=False)
    monkeypatch.delenv("SCHWAB_APP_SECRET", raising=False)
    assert load_env_file(path) == []


def test_schedule_lines():
    from pathlib import Path

    cron = schedule_line(Path("/home/v/OptionArbitrage"), Path("/home/v/OptionArbitrage/.venv/bin/optarb"), False)
    assert cron.startswith("*/5 * * * * cd /home/v/OptionArbitrage") and "collect --due" in cron
    win = schedule_line(Path(r"C:\\v\\OA"), Path(r"C:\\v\\OA\\.venv\\Scripts\\optarb.exe"), True)
    assert win.startswith("schtasks /Create /SC MINUTE /MO 5") and "collect --due" in win


def test_start_saves_callback_as_typed_and_records(tmp_path, monkeypatch, chain):
    import dataclasses

    from optarb.providers import schwab as schwab_mod

    real = schwab_mod.check_setup
    monkeypatch.setattr(
        schwab_mod, "check_setup", lambda tp=None: dataclasses.replace(real(tp), schwab_py_installed=True)
    )
    env = tmp_path / ".optarb.env"
    monkeypatch.setenv("OPTARB_ENV", str(env))
    monkeypatch.chdir(tmp_path)
    for k in ("SCHWAB_API_KEY", "SCHWAB_APP_SECRET", "SCHWAB_CALLBACK_URL"):
        monkeypatch.delenv(k, raising=False)
    answers = iter(["KEY123", "https://127.0.0.1:9000/"])
    seen = {}

    class Fake:
        def fetch(self, symbol, **kw):
            return {}, chain

    def factory(token_path=None, interactive=False):
        seen["interactive"] = interactive
        seen["callback"] = os.environ["SCHWAB_CALLBACK_URL"]
        return Fake()

    out: list[str] = []
    rc = run_start(token_path=str(tmp_path / "token.json"), out=str(tmp_path / "rec"), ask=lambda _p: next(answers),
                   ask_secret=lambda _p: "SECRET", provider_factory=factory, log=out.append)  # fmt: skip
    text = "\n".join(out)
    assert seen == {"interactive": True, "callback": "https://127.0.0.1:9000/"}
    assert read_env_file(env)["SCHWAB_CALLBACK_URL"] == "https://127.0.0.1:9000/"
    assert "KEY123" not in text and "SECRET" not in text  # never echoed
    assert rc == 0 and "ATM vol" in text and "collect --due" in text


# --- each user's own credentials --------------------------------------------------------------------------


def _fake_checkout(tmp_path):
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "optarb"\n')
    return root


def test_refuses_without_own_credentials(monkeypatch):
    from optarb.credentials import CredentialsError, require_own_credentials

    monkeypatch.delenv("SCHWAB_API_KEY", raising=False)
    monkeypatch.setenv("SCHWAB_APP_SECRET", "your-app-secret")  # the example file's placeholder
    with pytest.raises(CredentialsError) as err:
        require_own_credentials()
    msg = str(err.value)
    assert "SCHWAB_API_KEY and SCHWAB_APP_SECRET" in msg and "own Schwab developer account" in msg
    assert "docs/RECORDING.md" in msg and "optarb start" in msg
    monkeypatch.setenv("SCHWAB_API_KEY", "mine")
    monkeypatch.setenv("SCHWAB_APP_SECRET", "also-mine")
    assert require_own_credentials() == ("mine", "also-mine")


def test_cli_exits_cleanly_without_credentials(monkeypatch, tmp_path, capsys):
    from optarb.cli import main

    monkeypatch.setenv("OPTARB_ENV", str(tmp_path / "none.env"))
    for k in ("SCHWAB_API_KEY", "SCHWAB_APP_SECRET"):
        monkeypatch.delenv(k, raising=False)
    assert main(["history", "$SPX", "--out", str(tmp_path / "h.csv")]) == 2
    assert "own Schwab developer account" in capsys.readouterr().err


def test_token_and_settings_inside_a_checkout_are_refused(tmp_path, monkeypatch):
    from optarb.credentials import CredentialsError, inside_repo, refuse_inside_repo
    from optarb.providers.schwab import check_setup

    root = _fake_checkout(tmp_path)
    monkeypatch.chdir(root)
    assert inside_repo(root / "tok" / "token.json") == root.resolve()
    assert inside_repo(tmp_path / "home" / ".schwab" / "token.json") is None
    with pytest.raises(CredentialsError, match="inside the repo"):
        refuse_inside_repo(root / "token.json", "The token file")
    with pytest.raises(CredentialsError):
        write_env_file(root / ".optarb.env", {"SCHWAB_API_KEY": "k"})
    (root / "x.env").write_text("SCHWAB_API_KEY=leaked\n")
    monkeypatch.delenv("SCHWAB_API_KEY", raising=False)
    assert load_env_file(root / "x.env") == [] and "SCHWAB_API_KEY" not in os.environ
    c = check_setup(str(root / "token.json"))
    assert c.token_in_repo and not c.ready and any("inside the repo" in p for p in c.problems())


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_token_file_is_locked_to_the_user(tmp_path):
    from optarb.credentials import readable_by_others, secure_token_file
    from optarb.providers.schwab import check_setup

    token = tmp_path / ".schwab" / "token.json"
    token.parent.mkdir()
    token.write_text("{}")
    token.chmod(0o644)
    assert readable_by_others(token) and check_setup(str(token)).token_open_to_others
    secure_token_file(token)
    assert stat.S_IMODE(token.stat().st_mode) == 0o600 and stat.S_IMODE(token.parent.stat().st_mode) == 0o700
    assert not readable_by_others(token)


def test_repo_ships_no_credentials():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    example = read_env_file(root / "deploy" / "optarb.env.example")
    assert example["SCHWAB_API_KEY"] == "your-app-key" and example["SCHWAB_APP_SECRET"] == "your-app-secret"
    ignore = (root / ".gitignore").read_text()
    for pattern in (".schwab/", "*token*.json", "*.env", ".optarb.env", "!deploy/optarb.env.example"):
        assert pattern in ignore
