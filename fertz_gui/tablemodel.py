"""
One table model, driven entirely by rows and ColumnSpecs.

This module is written once and then left alone. Every grid in the
application -- ingredients, nutrients, parameters, doses -- is an instance of
`SpecTableModel` with a different pair of providers. New columns and new
panels therefore cost no model code at all, which is the property the whole
design is built around.

Two deliberate behaviours worth knowing about:

* A getter that raises renders as "!" in that one cell, with the exception in
  its tooltip, instead of tearing down the grid. Columns are lambdas over a
  data tree that is expected to keep changing shape; one stale getter should
  cost one cell, not the window.
* `refresh_live()` repaints only the columns marked `live`. A live solve tick
  then touches a handful of computed cells rather than the whole grid, and an
  editable cell never flickers under the cursor mid-edit.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from . import flags, formatting
from .columns import ColumnSpec

RowsProvider = Callable[[], list]
ColumnsProvider = Callable[[], list]

_RIGHT = int(Qt.AlignRight | Qt.AlignVCenter)
_LEFT = int(Qt.AlignLeft | Qt.AlignVCenter)
_CENTRE = int(Qt.AlignHCenter | Qt.AlignVCenter)


FlagScope = Callable[[object, ColumnSpec], tuple]


class SpecTableModel(QAbstractTableModel):
    def __init__(self, rows_provider: RowsProvider,
                 columns_provider: ColumnsProvider, session, parent=None,
                 flag_scope: FlagScope | None = None):
        super().__init__(parent)
        self._rows_provider = rows_provider
        self._columns_provider = columns_provider
        self.session = session
        self._rows: list = []
        self._columns: list[ColumnSpec] = []
        self._flag_scope = flag_scope
        """M10: row, spec -> (bucket, key1, key2) telling flag_at() which
        annotations.json entry a cell maps to. None on a panel that doesn't
        support flags (none, as of M10 -- every registered panel sets one)."""
        self._live_fingerprints: dict[tuple[int, int], tuple] = {}
        self.rebuild()

    # -- structure ----------------------------------------------------------

    def rebuild(self) -> None:
        """Re-read both providers. Use when the row *set* may have changed
        (a recipe reload, a new ingredient); `refresh_live` is enough when
        only values moved."""
        self.beginResetModel()
        try:
            self._rows = list(self._rows_provider())
            self._columns = list(self._columns_provider())
        finally:
            # A raising provider must not leave the view stuck mid-reset.
            self.endResetModel()
        self._seed_live_fingerprints()

    def replace_rows(self, rows: list, columns: list[ColumnSpec] | None = None
                     ) -> None:
        """Swap coordinate-stable adapters without a model reset.

        A parameter edit builds a fresh Formulation, but Parameters rows are
        only ``session + name`` adapters. When a panel has already proved the
        same row/column identity still occupies every coordinate, replacing
        those adapters is safe and preserves the view's selection, scroll,
        layout, and fitted widths. The caller must emit the appropriate
        ``dataChanged`` regions after this swap.
        """
        if len(rows) != len(self._rows):
            raise ValueError("replace_rows requires an unchanged row count")
        new_columns = list(columns) if columns is not None else self._columns
        if len(new_columns) != len(self._columns):
            raise ValueError("replace_rows requires an unchanged column count")
        if any(new.key != old.key
               for new, old in zip(new_columns, self._columns)):
            raise ValueError("replace_rows requires unchanged column identity")
        self._rows = list(rows)
        self._columns = new_columns
        self._seed_live_fingerprints()

    def sort(self, column: int, order=Qt.AscendingOrder) -> None:
        """Column-header-click sorting (M16.1) -- opt-in per grid via
        `views.make_grid(..., sortable=True)`. Deliberately a no-op rather
        than a partial reorder whenever this row set has any `SectionRow`
        heading mixed in: those grids use row order to express grouping
        (`section_rows()`/`span_sections()`), and this model has no concept
        of "sort within each group" -- only a flat grid (Doses, so far)
        should ever have `sortable=True` in the first place."""
        if not self._rows or column < 0 or column >= len(self._columns):
            return
        if any(getattr(row, "is_section", False) for row in self._rows):
            return
        spec = self._columns[column]
        key_fn = spec.sort_key or spec.get

        def _safe_key(row):
            try:
                return (0, key_fn(row))
            except Exception:
                # One bad getter sorts to the end rather than crashing the
                # whole reorder -- same spirit as data()'s own "!" cell.
                return (1, None)

        self.beginResetModel()
        try:
            self._rows.sort(key=_safe_key, reverse=(order == Qt.DescendingOrder))
        finally:
            self.endResetModel()
        self._seed_live_fingerprints()

    def refresh_live(self) -> None:
        """Repaint the columns marked `live` -- the throttled tick during a
        running solve (M3). Deliberately narrower than refresh_all: a live
        column is computed and never mid-edit, so repainting it can never
        clobber something the user is typing."""
        if not self._rows or not self._columns:
            return
        changed: dict[int, list[int]] = {}
        fingerprints: dict[tuple[int, int], tuple] = {}
        for column, spec in enumerate(self._columns):
            if not spec.live:
                continue
            for row_index, row in enumerate(self._rows):
                if getattr(row, "is_section", False):
                    continue
                key = (row_index, column)
                fingerprint = self._live_fingerprint(row, spec)
                fingerprints[key] = fingerprint
                if self._live_fingerprints.get(key) != fingerprint:
                    changed.setdefault(column, []).append(row_index)
        self._live_fingerprints = fingerprints
        for column, rows in changed.items():
            start = end = rows[0]
            for row in rows[1:]:
                if row == end + 1:
                    end = row
                    continue
                self.dataChanged.emit(self.index(start, column),
                                      self.index(end, column))
                start = end = row
            self.dataChanged.emit(self.index(start, column), self.index(end, column))

    def refresh_all(self) -> None:
        """Repaint every cell without touching the row set -- a fresh
        Evaluate/Solve result, where every column's value may have moved but
        which products exist has not. Prefer this to rebuild() whenever the
        row set is unchanged: it preserves scroll position and selection."""
        if not self._rows or not self._columns:
            return
        self.dataChanged.emit(
            self.index(0, 0),
            self.index(len(self._rows) - 1, len(self._columns) - 1))
        self._seed_live_fingerprints()

    def _seed_live_fingerprints(self) -> None:
        """Record the current live presentation after a full refresh/reset."""
        fingerprints = {}
        for column, spec in enumerate(self._columns):
            if not spec.live:
                continue
            for row_index, row in enumerate(self._rows):
                if not getattr(row, "is_section", False):
                    fingerprints[(row_index, column)] = self._live_fingerprint(
                        row, spec)
        self._live_fingerprints = fingerprints

    def _live_fingerprint(self, row, spec: ColumnSpec) -> tuple:
        """The pieces of a live cell that can affect its visible paint."""
        try:
            if getattr(row, "is_detail", False):
                value = row.value_for_column(spec.key)
            else:
                value = spec.get(row)
        except Exception as exc:
            return ("error", type(exc).__name__, str(exc))
        try:
            display = self._display(spec, value, row)
        except Exception:
            display = str(value)
        try:
            heat = spec.heat(row) if spec.heat is not None else None
        except Exception:
            heat = None
        tone = spec.tone
        if callable(tone):
            try:
                tone = tone(row)
            except Exception:
                tone = None
        try:
            tooltip = (row.tooltip_for_column(spec.key)
                       if getattr(row, "is_detail", False)
                       else spec.tooltip(row) if spec.tooltip is not None else None)
        except Exception:
            tooltip = None
        return (display, bool(value) if spec.kind == "bool" else None,
                heat, tone, tooltip, self._is_dirty(spec, row))

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._columns)

    def row_at(self, row: int):
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def column_at(self, column: int) -> ColumnSpec | None:
        return self._columns[column] if 0 <= column < len(self._columns) else None

    def flag_at(self, row: int, column: int) -> dict | None:
        """The M10 annotation entry ({"color": ..., "comment": ...}, either
        key optional) for this cell, or None if unflagged or this panel has
        no flag_scope. Row/column are model indices, matching row_at/
        column_at, not a QModelIndex -- the same convention _background/
        data() already use for spec+row."""
        scope = self.flag_scope_at(row, column)
        if scope is None:
            return None
        return self.session.get_flag(*scope)

    def flag_scope_at(self, row: int, column: int) -> tuple | None:
        """Return the annotation identity for one ordinary model cell.

        Context menus and paint-time flag lookup must use this same route:
        otherwise a panel can save an annotation under a different key from
        the one its cell renders.  Invalid coordinates, section rows, and a
        panel's own failing scope callback are deliberately non-flaggable.
        """
        if self._flag_scope is None:
            return None
        row_obj = self.row_at(row)
        spec = self.column_at(column)
        if (row_obj is None or spec is None
                or getattr(row_obj, "is_section", False)):
            return None
        try:
            return self._flag_scope(row_obj, spec)
        except Exception:
            return None

    def section_rows(self) -> list[int]:
        """Indices of heading rows, so a view can span them across the grid."""
        return [i for i, row in enumerate(self._rows)
                if getattr(row, "is_section", False)]

    # -- painting -----------------------------------------------------------

    def headerData(self, section: int, orientation, role=Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            return None
        spec = self.column_at(section)
        if spec is None:
            return None
        if role == Qt.DisplayRole:
            # Just the column's own title -- the group band is a real
            # merged row painted by views.GroupHeaderView now, not text
            # folded into this cell (M9.2; see that class for why).
            return spec.title
        if role == Qt.TextAlignmentRole:
            return _CENTRE
        return None

    def data(self, index: QModelIndex, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        spec = self._columns[index.column()]

        if getattr(row, "is_section", False):
            return self._section_data(row, index.column(), role)
        if getattr(row, "is_detail", False):
            return self._detail_data(
                row, spec, role, index.row(), index.column())

        try:
            value = spec.get(row)
        except Exception as exc:                      # one bad getter, one bad cell
            if role == Qt.DisplayRole:
                return "!"
            if role == Qt.ToolTipRole:
                return f"{spec.key}: {type(exc).__name__}: {exc}"
            return None

        if role == Qt.DisplayRole:
            text = self._display(spec, value, row)
            return f"• {text}" if text and self._is_dirty(spec, row) else text
        if role == Qt.EditRole:
            # Usually the same value DisplayRole formats -- but a column
            # whose `get` returns a pre-formatted string (issue #118: the
            # parameters panel's mixed-type Value column) needs the raw
            # typed value here instead, so the editor delegate's runtime
            # bool/number detection actually sees it.
            return spec.get_edit(row) if spec.get_edit is not None else value
        if role == Qt.FontRole and self._is_dirty(spec, row):
            from PySide6.QtGui import QFont
            font = QFont()
            font.setBold(True)
            return font
        if role == Qt.CheckStateRole and spec.kind == "bool":
            # Rendered by the standard delegate. Without ItemIsUserCheckable
            # in flags() it draws but does not respond, which is exactly the
            # read-only checkbox the sheet's On?/Static?/Min? columns look
            # like.
            return Qt.Checked if value else Qt.Unchecked
        if role == Qt.TextAlignmentRole:
            if spec.kind in ("number", "percent"):
                return _RIGHT
            return _CENTRE if spec.kind == "bool" else _LEFT
        if role == Qt.BackgroundRole:
            return self._background(spec, row, index.row(), index.column())
        if role == Qt.ToolTipRole:
            return self._tooltip(spec, row, index.row(), index.column())
        return None

    def _detail_data(self, row, spec: ColumnSpec, role,
                     row_idx: int, col_idx: int):
        """Render the small protocol used by expandable read-only rows.

        Detail adapters supply values by stable ColumnSpec key rather than
        pretending to implement every getter in their parent panel. This is
        what keeps control/dose cells genuinely empty (including bool cells,
        which would otherwise paint an unchecked checkbox for None).
        """
        try:
            value = row.value_for_column(spec.key)
        except Exception as exc:
            if role == Qt.DisplayRole:
                return "!"
            if role == Qt.ToolTipRole:
                return f"{spec.key}: {type(exc).__name__}: {exc}"
            return None

        if role == Qt.DisplayRole:
            return self._display(spec, value, row)
        if role == Qt.TextAlignmentRole:
            if spec.kind in ("number", "percent"):
                return _RIGHT
            return _CENTRE if spec.kind == "bool" else _LEFT
        if role == Qt.BackgroundRole:
            flag = self.flag_at(row_idx, col_idx)
            if flag and flag.get("color"):
                hex_color = flags.PALETTE.get(flag["color"])
                if hex_color:
                    return formatting.flag_brush(hex_color)
            tone = ("output"
                    if isinstance(value, (int, float)) and value else "plain")
            return formatting.tone_brush(tone)
        if role == Qt.ToolTipRole:
            try:
                base = row.tooltip_for_column(spec.key)
            except Exception:
                base = None
            flag = self.flag_at(row_idx, col_idx)
            comment = flag.get("comment") if flag else None
            if not comment:
                return base
            return (f"{base}\n\U0001F6A9 {comment}"
                    if base else f"\U0001F6A9 {comment}")
        if role == Qt.FontRole:
            from PySide6.QtGui import QFont
            font = QFont()
            font.setItalic(True)
            return font
        return None

    def _tooltip(self, spec: ColumnSpec, row, row_idx: int, col_idx: int) -> str | None:
        base = None
        if spec.tooltip is not None:
            try:
                base = spec.tooltip(row)
            except Exception:
                base = None
        flag = self.flag_at(row_idx, col_idx)
        comment = flag.get("comment") if flag else None
        if not comment:
            return base
        return f"{base}\n\U0001F6A9 {comment}" if base else f"\U0001F6A9 {comment}"

    def _is_dirty(self, spec: ColumnSpec, row) -> bool:
        if spec.dirty is None:
            return False
        try:
            return bool(spec.dirty(row))
        except Exception:
            return False

    def _display(self, spec: ColumnSpec, value, row) -> str:
        if spec.kind == "bool":
            return ""                                  # the checkbox carries it
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)):
            fmt = spec.fmt
            if callable(fmt):
                try:
                    fmt = fmt(row)
                except Exception:
                    fmt = "{:.4f}"                      # ColumnSpec's own default
            try:
                return fmt.format(value)
            except (ValueError, TypeError):
                return str(value)
        return str(value)

    def _background(self, spec: ColumnSpec, row, row_idx: int, col_idx: int):
        # M10: a manual flag colour wins outright, the same way a
        # manually-coloured Excel cell visually replaces its conditional
        # formatting rather than blending with it -- checked ahead of
        # heat/tone, not merged with either.
        flag = self.flag_at(row_idx, col_idx)
        if flag and flag.get("color"):
            # flag["color"] is a PALETTE *name* (e.g. "yellow"), not a hex
            # string -- see flags.PALETTE and flag_dialog.py's combo, whose
            # currentData() is the name.
            hex_color = flags.PALETTE.get(flag["color"])
            if hex_color:
                return formatting.flag_brush(hex_color)
        if spec.heat is not None:
            try:
                heat = spec.heat(row)
            except Exception:
                return None
            # Conditional formatting owns the whole fill: even a cold cell
            # is white, rather than inheriting its column's static tone.
            return formatting.heat_brush(heat)
        tone = spec.tone
        if callable(tone):
            try:
                tone = tone(row)
            except Exception:
                return None
        return formatting.tone_brush(tone)

    def _section_data(self, row, column: int, role):
        if role == Qt.ToolTipRole:
            return getattr(row, "tooltip", "") or None
        if role == Qt.DisplayRole:
            if column == 0:
                return row.title
            # Most section rows are one merged heading. A row with group
            # labels has a subheading merged over its relevant values (for
            # example, one ppm label over water composition). Return it only
            # at that group's first column; views.span_sections supplies the
            # visual merge.
            group = self._columns[column].group
            label = row.group_labels.get(group)
            if not label:
                return ""
            first = next((i for i, spec in enumerate(self._columns)
                          if spec.group == group), column)
            return label if column == first else ""
        if role == Qt.TextAlignmentRole:
            # The group label occupies a merged cell (views.span_sections),
            # so centre it across the whole value block rather than leaving
            # it against the group's first nutrient column.
            group = self._columns[column].group
            if row.group_labels.get(group):
                return _CENTRE
        if role == Qt.BackgroundRole:
            return formatting.tone_brush("section") or None
        if role == Qt.ForegroundRole:
            from PySide6.QtGui import QBrush
            return QBrush(formatting.SECTION_TEXT)
        if role == Qt.FontRole:
            from PySide6.QtGui import QFont
            font = QFont()
            font.setBold(True)
            return font
        return None

    # -- interaction --------------------------------------------------------

    def flags(self, index: QModelIndex):
        if not index.isValid():
            return Qt.NoItemFlags
        row = self._rows[index.row()]
        if getattr(row, "is_section", False):
            return Qt.ItemIsEnabled
        base = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if getattr(row, "is_detail", False):
            return base
        spec = self._columns[index.column()]
        if spec.set is None:
            return base                                # M2 is read-only throughout
        if spec.editable is not None:
            try:
                if not spec.editable(row):
                    return base
            except Exception:
                return base
        result = base | Qt.ItemIsEditable
        if spec.kind == "bool":
            # Issue #89: grants single-click checkbox toggling. Qt's own
            # QAbstractItemDelegate.editorEvent handles a checkable cell's
            # mouse click directly off this flag, independent of edit
            # triggers/createEditor -- ItemIsEditable stays alongside it
            # (EditorDelegate.createEditor returns None for a bool column,
            # so double-click/Enter is inert rather than conflicting).
            result |= Qt.ItemIsUserCheckable
        return result

    def setData(self, index: QModelIndex, value, role=Qt.EditRole) -> bool:
        if not index.isValid():
            return False
        spec = self._columns[index.column()]
        if spec.set is None:
            return False
        if role == Qt.CheckStateRole:
            # Delivered by Qt's own checkbox-click handling (see flags()
            # above) -- issue #89. Crossing PySide6's generic QVariant-typed
            # setData(index, value, role) binding, the Qt::CheckState a real
            # click sends arrives here as a plain int (2/0), not the
            # Qt.CheckState enum -- and Qt.CheckState is a plain Enum, not
            # an IntEnum, so `value == Qt.Checked` is silently False for a
            # bare int even when it's 2. That happened to still read as
            # "uncheck" (0 == Qt.Checked is also False), which is why a
            # single uncheck always worked while every attempt to recheck
            # silently wrote False again -- found live, post-#89.
            # Qt.CheckState(value) normalizes either shape before comparing.
            if spec.kind != "bool":
                return False
            spec.set(self._rows[index.row()], Qt.CheckState(value) == Qt.Checked)
            return True                                # the session's signal repaints
        if role != Qt.EditRole:
            return False
        spec.set(self._rows[index.row()], value)
        return True                                    # the session's signal repaints
