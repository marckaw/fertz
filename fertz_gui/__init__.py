"""
fertz_gui -- the desktop workbench for fertz.

    python gui.py

See CLAUDE.md's GUI expansion plan for the module map. `main()` is the only
symbol this package promises to keep stable; everything else is free to be
reorganized as the workbench grows.
"""

from __future__ import annotations

from .app import main

__all__ = ["main"]
