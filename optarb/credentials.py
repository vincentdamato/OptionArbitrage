"""Each user signs in with their own Schwab developer app, and nothing personal lives in the repo.

The repo ships no key, secret or token. Every Schwab command reads the user's own ``SCHWAB_API_KEY`` and
``SCHWAB_APP_SECRET`` (from the environment or their ``~/.optarb.env``), refuses to run without them, and keeps
the OAuth token in a file under the user's home directory that only they can read. A credentials file or a
token placed inside a checkout of this repo is refused, so it can't be committed by accident.
"""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path

SETUP_DOC = "docs/RECORDING.md"
PLACEHOLDERS = {"your-app-key", "your-app-secret", "your_key", "your_secret", "changeme", "xxx"}
PACKAGE_DIR = Path(__file__).resolve().parent


class CredentialsError(RuntimeError):
    """Raised when a Schwab command has no credentials of the user's own, or they sit somewhere unsafe."""


def _checkout_root(start: Path) -> Path | None:
    """The top of the optarb checkout that ``start`` sits in, if any: a folder with both ``.git`` and this
    project's ``pyproject.toml``. A dotfiles repo in someone's home folder doesn't count."""
    for p in (start, *start.parents):
        pyproject = p / "pyproject.toml"
        if (p / ".git").exists() and pyproject.exists():
            with contextlib.suppress(OSError):
                if 'name = "optarb"' in pyproject.read_text() or "name = 'optarb'" in pyproject.read_text():
                    return p
    return None


def repo_roots() -> set[Path]:
    """Checkouts of this repo that a secret must stay out of: the one this package runs from (an editable
    install) and the one the command was started in."""
    roots = {_checkout_root(PACKAGE_DIR), _checkout_root(Path.cwd().resolve())}
    return {r for r in roots if r is not None}


def inside_repo(path: Path) -> Path | None:
    """The checkout ``path`` would land in, or None."""
    resolved = Path(path).expanduser().resolve()
    for root in repo_roots():
        if resolved == root or root in resolved.parents:
            return root
    return None


def refuse_inside_repo(path: Path, what: str) -> Path:
    path = Path(path).expanduser()
    root = inside_repo(path)
    if root is not None:
        raise CredentialsError(
            f"{what} {path} is inside the repo checkout at {root}. Keep it in your home folder (the default) so "
            f"it can never be committed; see {SETUP_DOC}."
        )
    return path


def require_own_credentials() -> tuple[str, str]:
    """The user's own app key and secret, or a CredentialsError that says how to get them. Never returns or
    prints a shared or placeholder value."""
    key = os.environ.get("SCHWAB_API_KEY", "").strip()
    secret = os.environ.get("SCHWAB_APP_SECRET", "").strip()
    bad = [name for name, v in (("SCHWAB_API_KEY", key), ("SCHWAB_APP_SECRET", secret)) if not v or v in PLACEHOLDERS]
    if bad:
        raise CredentialsError(
            f"{' and '.join(bad)} {'is' if len(bad) == 1 else 'are'} not set to your own value. Each user needs "
            "their own Schwab developer account and app (developer.schwab.com, Market Data Production); this "
            f"repo ships no shared keys. Run `optarb start` to enter yours, or see {SETUP_DOC}."
        )
    return key, secret


def secure_token_file(token: Path) -> None:
    """Folder 700 and file 600 where the OS has them, so only you can read the token. Safe to call on a
    file that doesn't exist yet."""
    with contextlib.suppress(OSError):
        token.parent.mkdir(parents=True, exist_ok=True)
        token.parent.chmod(stat.S_IRWXU)
        if token.exists():
            token.chmod(stat.S_IRUSR | stat.S_IWUSR)


def readable_by_others(path: Path) -> bool:
    """True when a POSIX file is open to group or other users. Always False on Windows."""
    if os.name != "posix" or not path.exists():
        return False
    return bool(path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO))
