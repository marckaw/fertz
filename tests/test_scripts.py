"""Runs the script-style test files (`python3 test_x.py`) under pytest, one test per script.

Each script runs in a fresh process from the repository root. It reads the
model data from a throwaway copy of the data folder, because some scripts write
into it. The copy comes from `<repo>/data` when that exists, else from the
bundled `fertz/seed/`. Markers: `fast` (CI runs these), `slow` (over 30 s) and
`gui` (needs PySide6; CI installs none). Run one group with `pytest -m fast`.
"""

from __future__ import annotations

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
    "test_batch3_carbonate.py": "fast",
    "test_chelation.py": "fast",
    "test_chemistry.py": "fast",
    "test_concentrate.py": "fast",
    "test_ec.py": "fast",
    "test_envelope.py": "fast",
    "test_evidence.py": "fast",
    "test_impurities.py": "fast",
    "test_issue136_contracts.py": "fast",
    "test_issue214_si_block.py": "fast",
    "test_paths.py": "fast",
    "test_reservoir.py": "gui",
    "test_mixing_sheet.py": "gui",
    "test_plantz_post.py": "gui",
    "test_slope.py": "gui",
    "test_gui_reconstructions.py": "gui",
    "test_evaluate_batch.py": "slow",
    "test_proton_band.py": "slow",
    "test_solver_state.py": "slow",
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
    data = tmp_path / "data"
    shutil.copytree(_data_source(), data, ignore=shutil.ignore_patterns(".backups"))
    env = dict(os.environ, FERTZ_DATA_DIR=str(data), QT_QPA_PLATFORM="offscreen",
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, (
        f"{script} exited {done.returncode}\n--- stdout ---\n{done.stdout[-6000:]}"
        f"\n--- stderr ---\n{done.stderr[-3000:]}")
