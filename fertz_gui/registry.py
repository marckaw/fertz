"""
Panel registration.

`app.py` knows how to assemble a window; it does not know what goes in it.
Every panel declares itself here with an `@panel` decorator, and the shell
walks the ordered list. Adding a tab is one new file under `panels/` plus one
import in `panels/__init__.py` -- no edit to the shell, ever.

Registration is by explicit import rather than directory scanning: ordering
stays deterministic, the imports are greppable, and it survives being frozen
into a single-file build later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover -- typing only, keeps Qt out of import
    from PySide6.QtWidgets import QWidget
    from .session import Session


@dataclass(frozen=True)
class PanelSpec:
    key: str
    title: str
    order: int
    build: Callable[["Session"], "QWidget"]
    where: str = "tab"
    """tab | dock-bottom. The shell reads this; a panel can be moved out of
    the tab strip by changing one field, which is why it exists this early."""


PANELS: list[PanelSpec] = []


def panel(key: str, title: str, order: int, where: str = "tab"):
    """Decorate a `build(session) -> QWidget` function to register it."""
    def wrap(build):
        PANELS.append(PanelSpec(key, title, order, build, where))
        return build
    return wrap


def ordered_panels() -> list[PanelSpec]:
    return sorted(PANELS, key=lambda spec: spec.order)
