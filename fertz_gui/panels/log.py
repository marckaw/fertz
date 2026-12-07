"""
The solve log -- unchanged in spirit from the original GUI's log_view.

Text arrives from Session.log_appended rather than the panel polling a
worker directly, so app.py stays the only thing that knows a worker exists;
every panel, this one included, reads only the session.
"""

from __future__ import annotations

from PySide6.QtWidgets import QPlainTextEdit

from .. import formatting
from ..registry import panel
from ..session import Session


@panel(key="log", title="Solve log", order=90)
def build(session: Session) -> QPlainTextEdit:
    view = QPlainTextEdit()
    view.setReadOnly(True)
    view.setFont(formatting.mono_font())

    session.log_appended.connect(view.appendPlainText)
    session.log_reset.connect(view.clear)
    return view
