"""``optarb start``: the whole first Schwab run in one command.

It reads or asks for the app key and secret (the secret is typed without echo and saved to a file only you
can read), checks the callback URL against the one your Schwab app lists, signs in through the browser if
there is no fresh token, records one XSP snapshot, fits the vol surface on it, and prints the one scheduler
line to add. It never prints a key, secret or token, and it never connects to anything but Schwab's market
data endpoints.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import stat
import sys
from collections.abc import Callable
from pathlib import Path

ENV_FILE = "~/.optarb.env"


def env_path() -> Path:
    return Path(os.environ.get("OPTARB_ENV", ENV_FILE)).expanduser()


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; blank lines, comments and an optional ``export`` are ignored; quotes are stripped."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.split(" #", 1)[0].strip().strip("'\"")
        if key.strip():
            out[key.strip()] = value
    return out


def load_env_file(path: Path | None = None) -> list[str]:
    """Put the file's settings into the environment without overriding anything already set. Returns the
    names it set, never the values. A file inside the repo checkout is not read, so nobody runs on keys
    that could end up committed."""
    from optarb.credentials import PLACEHOLDERS, inside_repo

    path = path or env_path()
    if path.exists() and inside_repo(path) is not None:
        print(f"optarb: not reading {path}: it is inside the repo. Move it to ~/.optarb.env.", file=sys.stderr)
        return []
    values = read_env_file(path)
    set_now = [k for k, v in values.items() if k not in os.environ and v and v not in PLACEHOLDERS]
    for k in set_now:
        os.environ[k] = values[k]
    return set_now


def write_env_file(path: Path, values: dict[str, str]) -> None:
    """Merge ``values`` into the file and leave it readable by you alone (chmod 600 where the OS has it)."""
    from optarb.credentials import refuse_inside_repo

    refuse_inside_repo(path, "The settings file")
    merged = read_env_file(path) | values
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "# optarb settings: keep outside the repo, never commit.\n" + "".join(
        f"{k}={v}\n" for k, v in merged.items()
    )
    path.write_text(text)
    with contextlib.suppress(OSError):  # Windows keeps its own permissions
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


def schedule_line(repo: Path, optarb_bin: Path, windows: bool) -> str:
    """The one line that runs the collector every 5 minutes. The collector decides what is due."""
    if windows:
        cmd = f'cmd /c cd /d "{repo}" && "{optarb_bin}" collect --due >> data\\live\\_log\\collect.log 2>&1'
        return f'schtasks /Create /SC MINUTE /MO 5 /TN optarb-collect /TR "{cmd.replace(chr(34), chr(92) + chr(34))}"'
    q = shlex.quote
    return (
        f"*/5 * * * * cd {q(str(repo))} && mkdir -p data/live/_log && {q(str(optarb_bin))} collect --due "
        ">> data/live/_log/cron.log 2>&1"
    )


def run_start(
    token_path: str | None = None,
    symbol: str = "$XSP",
    out: str = "data/recorded",
    ask: Callable[[str], str] = input,
    ask_secret: Callable[[str], str] | None = None,
    provider_factory: Callable[..., object] | None = None,
    log: Callable[[str], None] = print,
) -> int:
    from getpass import getpass

    from optarb.credentials import PLACEHOLDERS, CredentialsError, inside_repo
    from optarb.providers.schwab import DEFAULT_CALLBACK, check_setup

    ask_secret = ask_secret or getpass
    path = env_path()
    if inside_repo(path) is not None:
        log(f"OPTARB_ENV points inside the repo ({path}). Use a file in your home folder, e.g. ~/.optarb.env.")
        return 1
    load_env_file(path)
    c = check_setup(token_path)
    if not c.schwab_py_installed:
        log("Step 1 of 4: install the Schwab client first, then run `optarb start` again:")
        log("    pip install -e '.[schwab]'")
        return 1

    log("Step 1 of 4: your own app key and secret")
    log("  Each user needs their own Schwab developer account and app; nobody's keys are shared or bundled.")
    for name in ("SCHWAB_API_KEY", "SCHWAB_APP_SECRET"):
        if os.environ.get(name, "").strip() in PLACEHOLDERS:
            os.environ.pop(name, None)
    new: dict[str, str] = {}
    if not os.environ.get("SCHWAB_API_KEY"):
        new["SCHWAB_API_KEY"] = ask("  App Key (from your app's details on developer.schwab.com): ").strip()
    if not os.environ.get("SCHWAB_APP_SECRET"):
        new["SCHWAB_APP_SECRET"] = ask_secret("  Secret (not shown as you type): ").strip()
    callback = os.environ.get("SCHWAB_CALLBACK_URL", DEFAULT_CALLBACK)
    typed = ask(f"  Callback URL exactly as your app lists it (Enter if it is {callback}): ").strip()
    if typed and typed != callback:
        new["SCHWAB_CALLBACK_URL"] = typed  # kept as typed: Schwab compares it character for character
    if any(not v or v in PLACEHOLDERS for v in new.values()):
        log("  A key or secret was left empty; nothing was saved.")
        return 1
    if new:
        write_env_file(path, new)
        os.environ.update(new)
        log(f"  Saved to {path} (only you can read it).")
    else:
        log(f"  Using the key and secret already in {path} or your environment.")

    log("Step 2 of 4: sign in to Schwab")
    fresh = c.token_file_exists and c.token_age_days is not None and c.token_age_days < 6.5
    if fresh:
        log(f"  Signed in {c.token_age_days:.1f} days ago; no browser needed.")
    else:
        log("  A browser window opens. Sign in to Schwab and approve. You then land on a page at")
        log("  https://127.0.0.1:8182/ with a certificate warning: that is expected, the token is saved from it.")
    if provider_factory is None:
        from optarb.providers.schwab import SchwabProvider

        provider_factory = SchwabProvider.from_env
    try:
        provider = provider_factory(token_path=token_path, interactive=not fresh)
    except CredentialsError as exc:
        log(f"  {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - show the user what failed, without secrets
        log(f"  Sign-in failed: {type(exc).__name__}: {exc}")
        log("  Check the app shows Ready For Use and the callback URL matches exactly, then run `optarb start` again.")
        return 1

    log(f"Step 3 of 4: one {symbol} snapshot and its vol surface")
    from optarb.cli import record_loop
    from optarb.snapshot import load
    from optarb.surface import build_surface

    written = record_loop(provider, [symbol], out, count=1, max_dte=70, strike_count=150, log=lambda m: log("  " + m))
    if not written:
        log("  No snapshot came back. The market may be closed for a while; `optarb doctor` checks the setup.")
        return 1
    surface = build_surface(load(written[0]))
    tab = surface.table()
    if tab.empty:
        log("  Recorded, but too few two-sided quotes to fit a surface (normal outside market hours).")
    else:
        for row in tab.head(6).itertuples(index=False):
            log(f"  {row.expiration}  ATM vol {row[4]:.1%}  25-delta risk reversal "
                + (f"{row[6]:.1%}" if row[6] is not None else "n/a"))  # fmt: skip

    log("Step 4 of 4: schedule the collector (10:00, 12:30 and 15:45 New York, trading days)")
    windows = sys.platform.startswith("win")
    line = schedule_line(Path.cwd(), Path(sys.argv[0]).resolve() if sys.argv[0] else Path("optarb"), windows)
    if windows:
        log("  Run this once in a Command Prompt:")
    else:
        log("  Run `crontab -e` and add this line:")
    log("    " + line)
    log("  Sign in again within 7 days when `optarb doctor` says so (Schwab's limit): `optarb start` does it.")
    return 0
