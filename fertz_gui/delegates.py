"""
Editors chosen by `ColumnSpec.kind` -- one delegate, shared by every grid.

`QStyledItemDelegate`'s default editor is a plain `QLineEdit` for anything.
That's wrong for a bool column (wants a TRUE/FALSE choice, not free text)
and clumsy for a number (wants a spinbox, not a string to parse). This one
class is the single place that knowledge lives, so a panel that registers a
`set=` callable on a column never has to build its own editor to go with it
-- `make_grid` installs this once and every present and future editable
column picks up the right widget automatically.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainterPath
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QStyledItemDelegate

from . import formatting
from .widgets import ComboBox

_TRIANGLE_SIZE = 6  # px -- small enough to sit in a corner without crowding
# the cell's own text, matching Excel's own comment-indicator scale.


class EditorDelegate(QStyledItemDelegate):
    """Installed on every grid, editable or not -- Qt only ever calls
    createEditor() for a cell flags() has already marked ItemIsEditable, so
    this never fires on a read-only column."""

    def createEditor(self, parent, option, index):
        spec = index.model().column_at(index.column())
        if spec is None:
            return super().createEditor(parent, option, index)

        kind = spec.kind
        if kind == "text":
            # A "text" column can still mix Python types across rows -- the
            # parameters panel's one Value column carries bool/float/str
            # depending on which parameter a row names -- so spec.kind alone
            # can't choose an editor there. Fall back to the cell's actual
            # EditRole type in that case; every single-typed "text" column
            # (a real string) keeps the plain QLineEdit editor below.
            value = index.model().data(index, Qt.EditRole)
            if isinstance(value, bool):
                kind = "bool"
            elif isinstance(value, (int, float)):
                kind = "number"

        if kind == "bool":
            if spec.kind == "bool":
                # Issue #89: a real bool column now toggles with a single
                # click on the checkbox glyph itself (flags() grants
                # ItemIsUserCheckable) -- that's handled entirely inside
                # Qt's own editorEvent, off the model's flags(), independent
                # of edit triggers/createEditor. Returning None here means
                # double-click/Enter is a no-op instead of popping a
                # redundant combo-box over the checkbox. The parameters
                # panel's mixed-type "Value" column is the one exception --
                # it lands in this branch only via the runtime-type
                # detection above (its spec.kind is "text", not "bool"),
                # and keeps its combo-box editor exactly as before.
                return None
            editor = ComboBox(parent)
            editor.addItem("FALSE", False)
            editor.addItem("TRUE", True)
            return editor

        if kind == "choice":
            row = index.model().row_at(index.row())
            editor = ComboBox(parent)
            choices = spec.choices(row) if spec.choices is not None else []
            for choice in choices:
                editor.addItem(str(choice), choice)
            return editor

        if kind in ("number", "percent"):
            editor = QDoubleSpinBox(parent)
            editor.setDecimals(6)
            # A percent column stores a fraction but is presented everywhere
            # else as percentage points.  The editor follows that presentation
            # too: typing 2 means 2%, not a raw value of 2 (200%).
            scale = 100.0 if kind == "percent" else 1.0
            editor.setRange(-1_000_000_000.0 * scale,
                            1_000_000_000.0 * scale)
            editor.setSuffix("%" if kind == "percent" else "")
            editor.setButtonSymbols(QDoubleSpinBox.NoButtons)
            return editor

        return super().createEditor(parent, option, index)   # plain text

    def setEditorData(self, editor, index) -> None:
        value = index.model().data(index, Qt.EditRole)
        if isinstance(editor, QComboBox):
            found = editor.findData(value)
            editor.setCurrentIndex(found if found >= 0 else 0)
        elif isinstance(editor, QDoubleSpinBox):
            spec = index.model().column_at(index.column())
            scale = 100.0 if spec is not None and spec.kind == "percent" else 1.0
            editor.setValue(
                (float(value) * scale)
                if isinstance(value, (int, float)) else 0.0)
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index) -> None:
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentData(), Qt.EditRole)
        elif isinstance(editor, QDoubleSpinBox):
            spec = model.column_at(index.column())
            scale = 100.0 if spec is not None and spec.kind == "percent" else 1.0
            model.setData(index, editor.value() / scale, Qt.EditRole)
        else:
            super().setModelData(editor, model, index)

    def paint(self, painter, option, index) -> None:
        """The base paint, then -- M10 -- a small corner triangle when this
        cell carries a flag comment, so a commented-but-uncoloured cell
        stays discoverable without hovering every cell (a coloured flag is
        already visible via _background; a comment alone otherwise has no
        on-grid trace at all)."""
        super().paint(painter, option, index)
        flag_at = getattr(index.model(), "flag_at", None)
        if flag_at is None:
            return
        flag = flag_at(index.row(), index.column())
        if not flag or not flag.get("comment"):
            return
        rect = option.rect
        path = QPainterPath()
        top_right = QPointF(rect.right(), rect.top())
        path.moveTo(top_right)
        path.lineTo(top_right.x() - _TRIANGLE_SIZE, top_right.y())
        path.lineTo(top_right.x(), top_right.y() + _TRIANGLE_SIZE)
        path.closeSubpath()
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        painter.fillPath(path, formatting.COMMENT_INDICATOR)
        painter.restore()
