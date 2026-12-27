"""Runs the script-style test files (`python3 test_x.py`) under pytest, one test per script.

Each script runs in a fresh process from the repository root. It reads the
model data from a throwaway copy of the data folder, because some scripts write
into it. The copy comes from `<repo>/data` when that exists, else from the
bundled `fertz/seed/`. Markers: `fast` (CI runs these), `slow` (over 30 s) and
`gui` (needs PySide6 and is skipped without it; CI installs none). Run one group
with `pytest -m fast`.

Every root `test_*.py` is in `SCRIPTS`, or in `LEFT_OUT` with its reason. The
`PRIVATE` ones need analysis tools and saved data that only the development
repository has: they are skipped where the script or `<repo>/data` is missing (a
public clone may have its own `data/`).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# script -> marker. Keep this list explicit: pytest never collects the root
# scripts directly (pyproject sets testpaths = ["tests"]).
SCRIPTS = {
    "test_carbonate_balance.py": "fast",
    "test_chelation.py": "fast",
    "test_chemistry.py": "fast",
    "test_concentrate.py": "fast",
    "test_ec.py": "fast",
    "test_envelope.py": "fast",
    "test_evidence.py": "fast",
    "test_impurities.py": "fast",
    "test_contracts.py": "fast",
    "test_si_block.py": "fast",
    "test_paths.py": "fast",
    "test_refit_ro_alkalinity.py": "fast",
    "test_trajectory_replay.py": "fast",
    "test_reservoir.py": "gui",
    "test_mixing_sheet.py": "gui",
    "test_plantz_post.py": "gui",
    "test_slope.py": "gui",
    "test_gui_reconstructions.py": "gui",
    "test_eval_work.py": "slow",
    "test_evaluate_batch.py": "slow",
    "test_proton_band.py": "slow",
    "test_solver_state.py": "slow",
}

PRIVATE = {
    "test_eval_work.py",
    "test_refit_ro_alkalinity.py",
    "test_trajectory_replay.py",
}

# script -> why pytest does not run it.
LEFT_OUT = {
    # Until its saved-vector baseline is regenerated or retired.
    "test_ceilings.py": "fails on a stale saved-vector baseline",
    "test_legacy_excel.py": "legacy tooling, no longer maintained",
}


def _data_source() -> Path:
    repo_data = ROOT / "data"
    if (ROOT / "pyproject.toml").is_file() and repo_data.is_dir():
        return repo_data
    return ROOT / "fertz" / "seed"


@pytest.mark.parametrize(
    "script",
    [pytest.param(name, marks=getattr(pytest.mark, marker), id=name)
     for name, marker in SCRIPTS.items()])
def test_script(script, tmp_path):
    if script in PRIVATE and not ((ROOT / script).is_file() and (ROOT / "data").is_dir()):
        pytest.skip("needs files that only the development repository has")
    if SCRIPTS[script] == "gui" and importlib.util.find_spec("PySide6") is None:
        pytest.skip("needs PySide6 (uv sync --extra gui)")
    data = tmp_path / "data"
    shutil.copytree(_data_source(), data, ignore=shutil.ignore_patterns(".backups"))
    env = dict(os.environ, FERTZ_DATA_DIR=str(data), QT_QPA_PLATFORM="offscreen",
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, (
        f"{script} exited {done.returncode}\n--- stdout ---\n{done.stdout[-6000:]}"
        f"\n--- stderr ---\n{done.stderr[-3000:]}")


@pytest.mark.fast
def test_every_root_script_is_listed_or_left_out():
    unlisted = {path.name for path in ROOT.glob("test_*.py")} - SCRIPTS.keys() - LEFT_OUT.keys()
    assert not unlisted, f"add to SCRIPTS, or to LEFT_OUT with a reason: {sorted(unlisted)}"
