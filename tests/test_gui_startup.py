"""gui.py: a failed start exits nonzero and reports the error."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gui

ROOT = Path(__file__).resolve().parent.parent


def test_bad_data_folder_fails_with_the_error(tmp_path):
    pytest.importorskip("PySide6", exc_type=ImportError)
    (tmp_path / "notes.txt").write_text("not fertz data")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env.pop("FERTZ_DATA_DIR", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "gui.py"), "--data-dir", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False)
    assert result.returncode == 1, result.stderr
    assert "no source-of-truth data found" in result.stderr
