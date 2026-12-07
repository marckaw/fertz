"""
Where the model data lives.

`data_dir()` resolves the folder at call time, never at import time, so an
environment variable or a command-line flag set after import still counts.
The first match wins:

1. `explicit`, a folder passed in by the caller (used as given).
2. The `FERTZ_DATA_DIR` environment variable. A folder named there that is
   missing or empty is filled from `fertz/seed/` first, as in 4. The CLI's
   `--data-dir` gets the same treatment (`prepare()`), and the GUI's
   `--data-dir` sets this variable.
3. The repo's own `data/` folder: `<repo root>/data` beside a `pyproject.toml`
   (a source checkout that keeps its data in the tree), or `<exe dir>/data`
   in a frozen build (an install that already has one keeps working).
4. A per-user folder (`platformdirs.user_data_dir("fertz")`). It is filled
   from the `fertz/seed/` package data the first time it is missing or empty;
   an existing file is never overwritten, and later releases do not re-seed.

The folder is the app's writable state too: products, defaults, overrides,
solved snapshots and the GUI's annotations all save into it.
"""

from __future__ import annotations

import os
import sys
from importlib import resources
from pathlib import Path
from typing import Any

ENV_VAR = "FERTZ_DATA_DIR"
APP_NAME = "fertz"


def _repo_data_dir() -> Path | None:
    """The data folder shipped beside the code, or None when there isn't one."""
    if getattr(sys, "frozen", False):
        candidate = Path(sys.executable).resolve().parent / "data"
    else:
        root = Path(__file__).resolve().parent.parent
        if not (root / "pyproject.toml").is_file():
            return None
        candidate = root / "data"
    return candidate if candidate.is_dir() else None


def user_data_dir() -> Path:
    """The per-user data folder (not created here)."""
    from platformdirs import user_data_dir as _user_data_dir

    return Path(_user_data_dir(APP_NAME, appauthor=False))


def seed_root() -> Any:
    """The packaged seed data (`fertz/seed/`)."""
    return resources.files(__package__) / "seed"


def _copy_tree(source: Any, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        destination = target / entry.name
        if entry.is_dir():
            _copy_tree(entry, destination)
        elif not destination.exists():
            destination.write_bytes(entry.read_bytes())


def seed(target: Path) -> None:
    """Copy the packaged seed into `target`, skipping files already there."""
    _copy_tree(seed_root(), target)


def prepare(folder: str | os.PathLike) -> Path:
    """Seed a folder the user chose when it is missing or empty.

    A folder that already holds files is left alone, data or not, so a
    mistyped path to an unrelated folder still fails loudly at load time.
    """
    folder = Path(folder)
    if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
        seed(folder)
    return folder


def data_dir(explicit: str | os.PathLike | None = None) -> Path:
    """The data folder in use; see the module docstring for the order."""
    if explicit:
        return Path(explicit)
    from_env = os.environ.get(ENV_VAR)
    if from_env:
        return prepare(from_env)
    repo = _repo_data_dir()
    if repo is not None:
        return repo
    return prepare(user_data_dir())
