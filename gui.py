"""
Desktop GUI for fertz.

    python gui.py [--data-dir DIR]

The window itself now lives in fertz_gui/ -- see that package's __init__.py
docstring for the module map. This file stays a thin, stable entry point so
the launch command never changes as the workbench grows. `--data-dir` is the
same as setting FERTZ_DATA_DIR (see fertz/paths.py for the full order).
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback


def _show_startup_error(error: Exception) -> None:
    """Print the error, then show it in a message box.

    The Windows build has no console, so without the box a failed start
    looks like a window that never opens. Offscreen runs (tests) only print.
    """
    traceback.print_exc()
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        return
    _app = QApplication.instance() or QApplication(sys.argv[:1])
    folder = os.environ.get("FERTZ_DATA_DIR")
    hint = (f"\n\nData folder (FERTZ_DATA_DIR or --data-dir): {folder}"
            if folder else "")
    QMessageBox.critical(None, "fertz could not start",
                         f"{type(error).__name__}: {error}{hint}")


def main() -> None:
    parser = argparse.ArgumentParser(description="fertz desktop workbench.")
    parser.add_argument("--data-dir", metavar="DIR",
                        help="model data folder; default: FERTZ_DATA_DIR, "
                        "the repo's data/, then a per-user folder")
    arguments, remaining = parser.parse_known_args()
    if arguments.data_dir:
        # Before fertz_gui is imported: some of its modules read the data
        # folder at import time.
        os.environ["FERTZ_DATA_DIR"] = arguments.data_dir
    sys.argv[1:] = remaining
    try:
        from fertz_gui import main as gui_main

        gui_main()
    except Exception as error:
        _show_startup_error(error)
        sys.exit(1)


if __name__ == "__main__":
    main()
