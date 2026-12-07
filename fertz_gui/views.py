"""
Grid construction, plus the one column chooser every grid shares.

One helper so every panel's table looks and behaves the same way, and so a
change to grid presentation is a change in one place. Panels build a
`SpecTableModel` and hand it here; they never configure a QTableView
themselves.

Column visibility, width and order persist via QSettings, keyed by
`ColumnSpec.key` rather than column position -- exactly what that key exists
for (see columns.py's own docstring on it). A column added to a panel later
therefore lands at the end of a user's saved order rather than resetting
their whole layout, and a renamed title never disturbs a saved preference
that a changed key would.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QRect, QSettings, Qt
from PySide6.QtGui import QAction, QFontMetrics, QGuiApplication, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHeaderView, QMenu,
                                QMessageBox, QProxyStyle, QScrollArea, QStyle,
                                QTableView, QVBoxLayout, QWidget)

from . import flags, formatting
from .delegates import EditorDelegate
from .flag_dialog import FlagDialog
from .tablemodel import SpecTableModel

_ORG, _APP = "fertz", "fertz_gui"


class GroupHeaderView(QHeaderView):
    """A horizontal header with a second row above the normal one, merging
    `ColumnSpec.group` into a real spanning band -- Qt has no native
    two-row header (`SpecTableModel.headerData`'s old comment said so; this
    class is the fix M9.2 asked for), so it's painted by hand:

    - `paintSection` still draws each column's own title via the base
      implementation, just into a rect shortened by `BAND_HEIGHT` so it
      settles into the row *below* the band.
    - `paintEvent` then runs a second pass over the *currently visible*
      sections in *visual* (not logical) order, merges consecutive runs
      that share a non-empty `group`, and paints one label across the
      merged width.

    Nothing here is cached -- `_group_runs` recomputes fresh on every
    paint from `sectionViewportPosition`/`sectionSize`/`isSectionHidden`,
    so a drag-reorder, a resize, or a column-chooser show/hide (`views.py`'s
    own `_set_visible`) all just change what the next paint merges, with no
    separate invalidation path to keep in sync.
    """

    BAND_HEIGHT = 18

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)

    def _any_group(self) -> bool:
        model = self.model()
        if model is None:
            return False
        for column in range(model.columnCount()):
            spec = model.column_at(column)
            if spec is not None and spec.group:
                return True
        return False

    def sizeHint(self):
        hint = super().sizeHint()
        if self._any_group():
            hint.setHeight(hint.height() + self.BAND_HEIGHT)
        return hint

    def _band_font(self):
        """The bold font a group label actually paints in -- shared with
        `_ensure_group_widths` (views.py) so the width it measures a label
        against is the same font `paintEvent` below uses to draw it."""
        font = self.font()
        font.setBold(True)
        return font

    def paintSection(self, painter, rect, logical_index) -> None:
        if not self._any_group():
            super().paintSection(painter, rect, logical_index)
            return
        # Leave the band strip untouched here -- paintEvent's second pass
        # covers it, including the run-merged label. Only the title row
        # below it is this call's job.
        lower = QRect(rect.x(), rect.y() + self.BAND_HEIGHT,
                      rect.width(), rect.height() - self.BAND_HEIGHT)
        super().paintSection(painter, lower, logical_index)

    def paintEvent(self, event) -> None:
        # Two things learned the hard way (confirmed against a minimal
        # repro under `QT_QPA_PLATFORM=offscreen`, the platform the M9.2
        # smoke test renders through -- see gui_smoke.py in scratch):
        # 1. `QHeaderView` is a `QAbstractScrollArea` under the hood even
        #    though it never actually scrolls on its own -- painting must
        #    target `self.viewport()`, not `self`. `QPainter(self)` here
        #    silently returns an inactive painter (a null paint engine;
        #    every draw call is then a no-op) rather than raising, which
        #    would have made a swallowed group band very easy to miss.
        # 2. Don't call `super().paintEvent(event)` and then open a
        #    *second* independent painter afterward for the overlay pass --
        #    also unreliable once the base implementation's own painter has
        #    already opened and closed one. One painter, one session:
        #    replicate the section loop ourselves (the same thing
        #    QHeaderView::paintEvent does in C++ for a horizontal header)
        #    and paint the group overlay in the same pass.
        painter = QPainter(self.viewport())
        try:
            clip = event.rect()
            for visual in range(self.count()):
                logical = self.logicalIndex(visual)
                if self.isSectionHidden(logical):
                    continue
                section_rect = QRect(self.sectionViewportPosition(logical), 0,
                                     self.sectionSize(logical), self.height())
                if section_rect.intersects(clip):
                    self.paintSection(painter, section_rect, logical)
            if not self._any_group():
                return
            painter.setFont(self._band_font())
            for left, width, group, _last_logical in self._group_runs():
                band = QRect(left, 0, width, self.BAND_HEIGHT)
                painter.fillRect(band, formatting.SECTION)
                painter.setPen(formatting.SECTION_TEXT)
                painter.drawText(band, Qt.AlignCenter, group)
                painter.setPen(self.palette().mid().color())
                painter.drawRect(band.adjusted(0, 0, -1, -1))
        finally:
            painter.end()

    def _group_runs(self) -> list[tuple[int, int, str, int]]:
        """(left, width, group, last_logical) for each contiguous run of
        currently visible sections sharing a group, in current visual
        order. `last_logical` is the run's rightmost column -- the one
        `_ensure_group_widths` grows when a group's own label needs more
        room than its columns currently add up to."""
        model = self.model()
        if model is None:
            return []
        runs: list[tuple[int, int, str, int]] = []
        current_group = ""
        current_left = 0
        current_right = 0
        current_last = -1
        for visual in range(self.count()):
            logical = self.logicalIndex(visual)
            if self.isSectionHidden(logical):
                continue
            spec = model.column_at(logical)
            group = spec.group if spec is not None else ""
            left = self.sectionViewportPosition(logical)
            right = left + self.sectionSize(logical)
            if group and group == current_group:
                current_right = right
                current_last = logical
                continue
            if current_group:
                runs.append((current_left, current_right - current_left,
                            current_group, current_last))
            current_group = group
            current_left, current_right = (left, right) if group else (0, 0)
            current_last = logical if group else -1
        if current_group:
            runs.append((current_left, current_right - current_left,
                        current_group, current_last))
        return runs


class _CenteredItemCheckStyle(QProxyStyle):
    """Centre item-view check indicators without changing their native size.

    Both QStyledItemDelegate's painter and its editorEvent ask the view's
    style for this same sub-element rectangle.  Moving it here therefore
    keeps the visible indicator and its mouse hit target together, while
    every other part of the platform style remains untouched.
    """

    def subElementRect(self, element, option, widget=None):
        rect = super().subElementRect(element, option, widget)
        if element == QStyle.SE_ItemViewItemCheckIndicator:
            return QStyle.alignedRect(
                option.direction, Qt.AlignCenter, rect.size(), option.rect)
        return rect


class _AutoFitTableView(QTableView):
    """A QTableView that tops up its columns to fill the viewport on every
    resize -- see `_redistribute_surplus`, which replaces Qt's
    `setStretchLastSection` (100% of any surplus dumped into the last
    column alone) with a proportional fill shared across every eligible
    visible column. `make_grid` assigns `_redistribute` once its model/state
    exist; a resizeEvent that lands before that (the first one or two,
    fired while the widget is still being laid out) is a harmless no-op --
    `apply_widths`/`_restore_layout` haven't run yet either at that point."""

    _redistribute: Callable[[], None] | None = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._redistribute is not None:
            self._redistribute()


def make_grid(model: SpecTableModel, *, row_height: int = 20,
              panel_key: str | None = None, sortable: bool = False) -> QTableView:
    """A dense, spreadsheet-shaped view over a SpecTableModel.

    `panel_key` turns on saved layout and the right-click column chooser --
    omit it (the log tab has no grid at all, so this never applies there;
    every table panel should pass its own PANEL constant) only for a grid
    that deliberately wants no persistence.

    `sortable` (M16.1) turns on column-header-click sorting via
    `SpecTableModel.sort()`. Off by default -- leave it off for any grid
    whose row order expresses grouping via `SectionRow`s (that model method
    itself refuses to reorder such a grid, but there is no reason to invite
    a user click that will visibly do nothing).
    """
    view = _AutoFitTableView()
    # A fresh, view-owned proxy avoids taking ownership of QApplication's
    # shared style.  The proxy changes only item-view checkbox geometry, so
    # standalone toolbar/dialog checkboxes retain the platform default.
    check_style = _CenteredItemCheckStyle()
    check_style.setParent(view)
    view.setStyle(check_style)
    view.setHorizontalHeader(GroupHeaderView(view))
    view.setModel(model)
    view.setAlternatingRowColors(True)
    view.setSelectionBehavior(QAbstractItemView.SelectItems)
    view.setSelectionMode(QAbstractItemView.ContiguousSelection)
    # flags() is what actually gates editing per-cell (a column with no
    # `set`, or `editable(row)` returning False, stays read-only regardless
    # of these triggers) -- so enabling triggers here is safe for every
    # panel, not just the ones M4 makes editable.
    view.setEditTriggers(
        QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
    view.setItemDelegate(EditorDelegate(view))
    view.setWordWrap(False)
    view.setCornerButtonEnabled(False)

    vertical = view.verticalHeader()
    vertical.setVisible(False)
    vertical.setDefaultSectionSize(row_height)
    vertical.setSectionResizeMode(QHeaderView.Fixed)

    horizontal = view.horizontalHeader()
    horizontal.setSectionResizeMode(QHeaderView.Interactive)
    horizontal.setDefaultAlignment(Qt.AlignCenter)
    horizontal.setHighlightSections(False)
    horizontal.setSectionsMovable(panel_key is not None)
    # Issue #89 follow-up: GroupHeaderView hand-paints its merged group
    # band, and its paintEvent only repaints a section's title text when it
    # intersects Qt's own dirty rect for that paint call -- a reasonable
    # optimization for an ordinary repaint, but during a live column-width
    # drag it can leave a stale section title on screen if a given frame's
    # dirty rect doesn't happen to cover every section whose position just
    # shifted (reported live as the header looking duplicated/partially
    # stale while resizing). Forcing a full header repaint on every resize
    # is cheap for a widget this small, and sidesteps needing to reason
    # about exactly which frames Qt's own invalidation covers. Unconditional
    # (not gated on panel_key) since GroupHeaderView is always installed
    # above, independent of layout persistence.
    horizontal.sectionResized.connect(lambda *_: horizontal.viewport().update())
    if sortable:
        # Qt's QHeaderView defaults its sort indicator to (column 0,
        # Descending) -- setSortingEnabled(True) immediately acts on
        # *whatever* indicator is current, so without this it silently
        # resorts the grid before any user click, clobbering build_rows()'s
        # own chosen default order. Clearing to no-column-active first
        # means that first enable is a no-op (SpecTableModel.sort() returns
        # immediately for a negative column) -- the panel's own row order
        # stands until a real header click picks a column.
        horizontal.setSortIndicator(-1, Qt.AscendingOrder)
    view.setSortingEnabled(sortable)

    # Reentrancy guard: apply_widths/_restore_layout move and resize
    # sections programmatically, which fires the same Qt signals a user's
    # drag does. Without this, restoring a saved layout would immediately
    # re-save it -- harmless (the values match), but noisy, and it would
    # mask a real bug in the restore path behind an identical round trip.
    state = {"restoring": False, "redistributing": False, "sorting": False,
             "fitted": set()}
    view._redistribute = lambda: _redistribute_surplus(view, model, state)

    # A panel is constructed before Session has a formulation, so the first
    # call usually sees no rows and lays out only headers. `fitted` stays
    # empty in that case; the first non-empty reset below performs one
    # display-only fit. Ordinary later resets retain widths instead of
    # repeatedly asking Qt for every role in every cell (issue #145).
    span_sections(view, model)
    apply_widths(view, model, state["fitted"])

    def _on_reset():
        # M16.1: model.sort() is itself a beginResetModel/endResetModel
        # pair, so the reapply-sort call below re-fires modelReset and
        # would re-enter this handler forever without this guard.
        if state["sorting"]:
            return
        state["restoring"] = True
        try:
            span_sections(view, model)
            if panel_key:
                state["fitted"].update(_restore_layout(view, model, panel_key))
            apply_widths(view, model, state["fitted"])
        finally:
            state["restoring"] = False
        _redistribute_surplus(view, model, state)
        # A beginResetModel/endResetModel rebuild (recipe reload) does not
        # itself re-trigger Qt's header-click sort machinery, so a user's
        # active sort would otherwise silently revert to whatever order
        # build_rows() produced. sortByColumn re-fires model.sort() with
        # the header's own current indicator, a no-op if none is set.
        if sortable and horizontal.isSortIndicatorShown():
            state["sorting"] = True
            try:
                view.sortByColumn(horizontal.sortIndicatorSection(),
                                  horizontal.sortIndicatorOrder())
            finally:
                state["sorting"] = False

    model.modelReset.connect(_on_reset)

    if panel_key:
        _install_column_chooser(view, model, panel_key, state)
        state["restoring"] = True
        try:
            state["fitted"].update(_restore_layout(view, model, panel_key))
        finally:
            state["restoring"] = False

        def _on_section_resized(logical_index: int, old_size: int,
                                new_size: int) -> None:
            if state["restoring"] or state["redistributing"]:
                return
            _save_widths(view, model, panel_key)
            # Share any newly-opened gap over the *other* columns --
            # excluding the one just dragged so the user's manual resize
            # doesn't get partially undone by redistribution handing some
            # of the freed space right back to it.
            _redistribute_surplus(view, model, state,
                                  exclude=frozenset({logical_index}))

        horizontal.sectionResized.connect(_on_section_resized)
        horizontal.sectionMoved.connect(
            lambda *_: state["restoring"]
            or _save_order(view, model, panel_key))

    return view


def install_row_expansion(view: QTableView, model: SpecTableModel,
                          expanded: set[str]) -> None:
    """Toggle a panel's expandable product rows from its Ingredient cell.

    The set belongs to the panel instance, so it naturally survives model
    rebuilds and remains independent from the same product's state on a
    different tab. It is intentionally not QSettings-backed: disclosure
    state lasts for the open application only.
    """
    def _toggle(index) -> None:
        spec = model.column_at(index.column())
        row = model.row_at(index.row())
        if (spec is None or spec.key not in ("name", "product")
                or not getattr(row, "range_expandable", False)):
            return
        name = row.product.name
        if name in expanded:
            expanded.remove(name)
        else:
            expanded.add(name)

        # Keep the clicked source at the same viewport position when its two
        # children appear/disappear; rebuilding is also what reapplies the
        # section spans and current saved column layout correctly.
        scrollbar = view.verticalScrollBar()
        scroll_position = scrollbar.value()
        model.rebuild()
        scrollbar.setValue(scroll_position)

    view.clicked.connect(_toggle)


def apply_widths(view: QTableView, model: SpecTableModel,
                 fitted: set[str] | None = None) -> None:
    """Apply default widths without Qt's all-role, all-cell content scan.

    Qt's ``resizeColumnsToContents()`` asks the model for every paint role
    across every row. That made an otherwise 14 ms Parameters edit spend
    nearly a second remeasuring 680 unchanged rows. The initial/default fit
    below needs only DisplayRole once per ordinary cell; after that a key in
    ``fitted`` keeps its live or saved width through ordinary resets.
    """
    fitted = fitted if fitted is not None else set()
    columns = []
    for column in range(model.columnCount()):
        spec = model.column_at(column)
        if spec is None:
            continue
        view.setColumnHidden(column, not spec.visible)
        if not spec.visible or spec.key in fitted:
            continue
        columns.append((column, spec))

    if not columns:
        return

    # A fit before Session has loaded a recipe can only use the header. Do
    # not mark those columns fitted yet: the first populated reset should
    # still get one content-aware default width.
    has_rows = bool(model.rowCount())
    header_metrics = QFontMetrics(view.horizontalHeader().font())
    cell_metrics = QFontMetrics(view.font())
    padding = 16
    widths = {}
    for column, spec in columns:
        if spec.width is not None:
            widths[column] = spec.width
            continue
        width = header_metrics.horizontalAdvance(spec.title) + padding
        if spec.kind == "bool":
            width = max(width, view.style().pixelMetric(
                QStyle.PM_IndicatorWidth) + padding)
        widths[column] = width

    if has_rows:
        for row in range(model.rowCount()):
            # Section labels deliberately span their row and must not widen
            # column zero (the #129 behavior this replaces).
            if getattr(model.row_at(row), "is_section", False):
                continue
            for column, spec in columns:
                if spec.width is not None:
                    continue
                value = model.data(model.index(row, column), Qt.DisplayRole)
                text = "" if value is None else str(value)
                widths[column] = max(
                    widths[column], cell_metrics.horizontalAdvance(text) + padding)

    for column, spec in columns:
        view.setColumnWidth(column, widths[column])
        if has_rows or spec.width is not None:
            fitted.add(spec.key)


def span_sections(view: QTableView, model: SpecTableModel) -> None:
    """Run each heading row across the full width, the way the sheet's blank
    separator rows read as one band rather than a row of empty cells. A
    section with group labels instead has a left title band plus merged
    subheaders positioned over their own column groups."""
    # QTableView keeps spans by row/column coordinate across a model reset.
    # Expansion inserts two rows, so an old section span otherwise lands on
    # whichever detail/product row moved into that coordinate (issue #82).
    # Always discard the previous coordinate map before rebuilding it from
    # the model's current SectionRows.
    view.clearSpans()
    columns = model.columnCount()
    if columns < 1:
        return
    for row in model.section_rows():
        group_labels = getattr(model.row_at(row), "group_labels", None)
        if group_labels:
            # Keep the section name in its own left-hand band, then merge
            # each labelled group so e.g. one "ppm" clearly covers the
            # entire water-composition block rather than repeating 22 times.
            labelled = [(column, model.column_at(column).group)
                        for column in range(columns)
                        if model.column_at(column).group in group_labels]
            if not labelled:
                continue
            first_labelled = labelled[0][0]
            if first_labelled:
                view.setSpan(row, 0, 1, first_labelled)
            run_start, run_group = labelled[0]
            previous = run_start
            for column, group in labelled[1:] + [(None, None)]:
                if (column is not None and column == previous + 1
                        and group == run_group):
                    previous = column
                    continue
                view.setSpan(row, run_start, 1, previous - run_start + 1)
                if column is not None:
                    run_start = previous = column
                    run_group = group
            continue
        view.setSpan(row, 0, 1, columns)


def _ensure_group_widths(view: QTableView, model: SpecTableModel) -> None:
    """Floor every group band's spanned run at the width its own label
    needs, the same tier of guarantee `resizeColumnsToContents()` already
    gives an ordinary column header -- `apply_widths()` sizes each column
    off its header text and cell content, but never measures a *group*
    label's text, so a run whose columns are individually well-fitted can
    still be too narrow for the band drawn across them (issue #96: with
    `kind`/`purity` hidden by default, "Analysis" spans only
    `rate`, which content-fits far short of the word "Analysis").

    This is a minimum, not a surplus grant -- it runs unconditionally
    before `_redistribute_surplus`'s own gap check, and grows the run's
    last visible column even when the panel is already overflowing (that
    IS the "Analysis" case), and regardless of that column's `stretch`
    setting."""
    header = view.horizontalHeader()
    if not isinstance(header, GroupHeaderView) or not header._any_group():
        return
    metrics = QFontMetrics(header._band_font())
    padding = 12  # matches the couple of pixels resizeColumnsToContents()
                  # leaves around ordinary header text; not exact, just in
                  # the same ballpark -- there's no fixed Qt constant for
                  # this, so it's measured against a comfortable margin,
                  # not a hardcoded pixel width for any *column*.
    for left, width, group, last_logical in header._group_runs():
        if last_logical < 0:
            continue
        needed = metrics.horizontalAdvance(group) + padding
        if needed > width:
            shortfall = needed - width
            view.setColumnWidth(last_logical,
                                view.columnWidth(last_logical) + shortfall)


def _redistribute_surplus(view: QTableView, model: SpecTableModel,
                          state: dict, *,
                          exclude: frozenset[int] = frozenset()) -> None:
    """Top up visible columns to fill any leftover viewport width,
    proportional to each column's current width -- replaces Qt's
    `setStretchLastSection`, which dumps 100% of any surplus into the last
    column alone. `exclude` omits the column(s) that just changed size by
    a direct user drag, so redistribution doesn't hand some of the freed
    space right back to the column the user just resized. Columns declaring
    `ColumnSpec.stretch=False` are likewise left at their current content-fit
    or user-selected width. A no-op when the table already fills or overflows
    the viewport -- this only ever grows columns, never shrinks them, so a
    too-narrow window still just gets a horizontal scrollbar, same as before
    this existed.

    Always applies the group-band width floor first (`_ensure_group_widths`)
    -- that floor is unconditional and independent of whether there's any
    surplus to redistribute at all."""
    _ensure_group_widths(view, model)
    visible = [c for c in range(model.columnCount())
              if not view.isColumnHidden(c)]
    if not visible:
        return
    widths = {c: view.columnWidth(c) for c in visible}
    gap = view.viewport().width() - sum(widths.values())
    if gap <= 0:
        return

    eligible = []
    for column in visible:
        spec = model.column_at(column)
        if column not in exclude and (spec is None or spec.stretch):
            eligible.append(column)
    eligible_total = sum(widths[c] for c in eligible)
    if eligible_total <= 0:
        return

    state["redistributing"] = True
    try:
        distributed = 0
        for index, column in enumerate(eligible):
            if index == len(eligible) - 1:
                extra = gap - distributed
            else:
                extra = round(gap * widths[column] / eligible_total)
                distributed += extra
            if extra:
                view.setColumnWidth(column, widths[column] + extra)
    finally:
        state["redistributing"] = False


# -- growing dialogs ----------------------------------------------------

def wrap_scrollable(dialog: QDialog) -> tuple[QVBoxLayout, QVBoxLayout]:
    """Give `dialog` a QScrollArea-backed body instead of letting its
    top-level layout's sizeHint (and so exec()'s window size) grow
    unbounded with its content -- the shape that let "Edit ingredient..."'s
    RateExpressionEditor (an unbounded add-term/add-factor widget) push the
    dialog taller than the screen, with the OK/Cancel buttons unreachable
    below the fold.

    Call this first, before adding any other widgets; call
    `finalize_scrollable_dialog(dialog)` last, after every widget is in
    place, to actually size it (see that function -- QScrollArea's own
    sizeHint deliberately does not grow with arbitrary content, so sizing
    has to happen once the real content exists to measure). Returns
    `(inner, outer)`: build the dialog's growing content into `inner`
    exactly as before (every existing addLayout/addWidget call needs no
    other change); add the button box to `outer` afterward so it stays
    fixed and visible below the scroll area regardless of scroll position.
    """
    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)

    container = QWidget()
    inner = QVBoxLayout(container)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setWidget(container)
    outer.addWidget(scroll)

    return inner, outer


def finalize_scrollable_dialog(dialog: QDialog, *,
                                height_fraction: float = 0.85) -> None:
    """Size a `wrap_scrollable`-wrapped dialog once its content is
    complete. QScrollArea.sizeHint() deliberately does not track its
    widget's real size once that content grows past a modest built-in
    default (confirmed empirically -- 50 rows of real content still
    reports the same ~336px sizeHint as 5 rows), so leaving sizing to the
    normal exec()/show() sizeHint negotiation would either always open
    tiny (undersized, wasting the screen room a short dialog like "New
    ingredient" actually has) or, if sized off the *content*'s own
    sizeHint directly, right back to the unbounded-growth problem this
    whole mechanism exists to fix.

    Splits the difference explicitly: give the scroll area a minimum
    height of the *lesser* of its real content and a height budget (the
    screen-fraction ceiling minus everything else in the dialog -- the
    button box, margins, whatever's below/around the scroll area), so a
    short dialog ends up exactly its natural size with no empty scroll
    chrome, and a long one is clamped to the ceiling with an internal
    scrollbar doing the rest. `setMaximumHeight` on the dialog itself is a
    second, cheaper-to-reason-about backstop in case that budget estimate
    is ever off.
    """
    scroll = dialog.findChild(QScrollArea)
    if scroll is None or scroll.widget() is None:
        return

    screen = dialog.screen() or QGuiApplication.primaryScreen()
    if screen is None:
        return
    ceiling = int(screen.availableGeometry().height() * height_fraction)

    # Everything else the dialog's own sizeHint currently counts besides
    # the scroll area's own (still-default-sized) contribution -- the
    # button box, any widgets outside the scroll area, margins.
    chrome = dialog.sizeHint().height() - scroll.sizeHint().height()
    budget = max(ceiling - chrome, 50)

    scroll.setMinimumHeight(min(scroll.widget().sizeHint().height(), budget))
    dialog.setMaximumHeight(ceiling)
    dialog.resize(dialog.sizeHint())


# -- column chooser + saved layout -------------------------------------------

def _settings() -> QSettings:
    return QSettings(_ORG, _APP)


def _visible_key(panel_key: str, column_key: str) -> str:
    return f"columns/{panel_key}/{column_key}/visible"


def _width_key(panel_key: str, column_key: str) -> str:
    return f"columns/{panel_key}/{column_key}/width"


def _order_key(panel_key: str) -> str:
    return f"columns/{panel_key}/order"


def _install_column_chooser(view: QTableView, model: SpecTableModel,
                            panel_key: str, state: dict) -> None:
    header = view.horizontalHeader()
    header.setContextMenuPolicy(Qt.CustomContextMenu)

    def _show_menu(pos) -> None:
        menu = QMenu(view)
        for column in range(model.columnCount()):
            spec = model.column_at(column)
            if spec is None:
                continue
            action = QAction(spec.title or spec.key, menu)
            action.setCheckable(True)
            action.setChecked(not view.isColumnHidden(column))
            action.toggled.connect(
                lambda checked, col=column, key=spec.key: _set_visible(
                    view, model, state, panel_key, col, key, checked))
            menu.addAction(action)
        menu.addSeparator()
        reset = QAction("Reset columns to defaults", menu)
        reset.triggered.connect(
            lambda: _reset_layout(view, model, panel_key, state))
        menu.addAction(reset)
        menu.exec(header.mapToGlobal(pos))

    header.customContextMenuRequested.connect(_show_menu)


def _set_visible(view: QTableView, model: SpecTableModel, state: dict,
                 panel_key: str, column: int, key: str, visible: bool
                 ) -> None:
    view.setColumnHidden(column, not visible)
    _settings().setValue(_visible_key(panel_key, key), visible)
    # Hiding a column frees space that should be shared over the rest
    # immediately, not just on the next window resize.
    _redistribute_surplus(view, model, state)


def _save_widths(view: QTableView, model: SpecTableModel,
                 panel_key: str) -> None:
    settings = _settings()
    for column in range(model.columnCount()):
        spec = model.column_at(column)
        if spec is None or view.isColumnHidden(column):
            continue
        settings.setValue(_width_key(panel_key, spec.key),
                          view.columnWidth(column))


def _save_order(view: QTableView, model: SpecTableModel,
                panel_key: str) -> None:
    header = view.horizontalHeader()
    keys = []
    for visual in range(model.columnCount()):
        spec = model.column_at(header.logicalIndex(visual))
        if spec is not None:
            keys.append(spec.key)
    _settings().setValue(_order_key(panel_key), ",".join(keys))


def _restore_layout(view: QTableView, model: SpecTableModel,
                    panel_key: str) -> set[str]:
    settings = _settings()
    header = view.horizontalHeader()

    key_to_logical: dict[str, int] = {}
    restored_widths: set[str] = set()
    for column in range(model.columnCount()):
        spec = model.column_at(column)
        if spec is None:
            continue
        key_to_logical[spec.key] = column
        visible = settings.value(_visible_key(panel_key, spec.key),
                                 spec.visible, type=bool)
        view.setColumnHidden(column, not visible)
        width = settings.value(_width_key(panel_key, spec.key), None)
        if width is not None:
            view.setColumnWidth(column, int(width))
            restored_widths.add(spec.key)

    stored = settings.value(_order_key(panel_key), "", type=str)
    if not stored:
        return restored_widths
    # Newly registered columns absent from a saved order land at the end,
    # in registration order, rather than resetting the layout entirely.
    desired = [key for key in stored.split(",") if key in key_to_logical]
    desired += [key for key in key_to_logical if key not in desired]

    for target_visual, key in enumerate(desired):
        logical = key_to_logical[key]
        current_visual = header.visualIndex(logical)
        if current_visual != target_visual:
            header.moveSection(current_visual, target_visual)
    return restored_widths


def _reset_layout(view: QTableView, model: SpecTableModel, panel_key: str,
                  state: dict) -> None:
    settings = _settings()
    settings.beginGroup(f"columns/{panel_key}")
    settings.remove("")
    settings.endGroup()

    # Guard the same way _on_reset does: apply_widths/moveSection fire a
    # sectionResized/sectionMoved per column touched, and settings were
    # just cleared above, so there's nothing worth re-saving out of that
    # churn -- future loads should fall through to fresh defaults anyway.
    state["restoring"] = True
    try:
        state["fitted"].clear()
        apply_widths(view, model, state["fitted"])
        header = view.horizontalHeader()
        for target_visual in range(model.columnCount()):
            current_visual = header.visualIndex(target_visual)
            if current_visual != target_visual:
                header.moveSection(current_visual, target_visual)
    finally:
        state["restoring"] = False
    _redistribute_surplus(view, model, state)


# -- cell flags (M10) --------------------------------------------------------

def install_flag_context_menu(view: QTableView, model: SpecTableModel,
                              session) -> None:
    """Install the standard cell-flag menu for a flaggable grid.

    Panels with additional actions keep their custom menus, but ordinary
    grids should not repeat coordinate validation or reimplement their own
    annotation identity.  ``SpecTableModel.flag_scope_at`` is the single
    source of truth for both this menu and paint-time flag lookup.
    """
    def _show_menu(point) -> None:
        index = view.indexAt(point)
        if not index.isValid():
            return
        scope = model.flag_scope_at(index.row(), index.column())
        if scope is None:
            return
        menu = QMenu(view)
        add_flag_actions(menu, view, session, scope)
        menu.exec(view.viewport().mapToGlobal(point))

    view.setContextMenuPolicy(Qt.CustomContextMenu)
    view.customContextMenuRequested.connect(_show_menu)

def add_flag_actions(menu: QMenu, parent_widget, session, scope: tuple) -> None:
    """Append the shared recipe/layer/everywhere flag editor.

    ``scope`` is always the logical cell identity ``(bucket, key1, key2)``;
    Session supplies the current chain for effective lookup and persistence.
    """
    existing = session.get_flag(*scope)
    action = menu.addAction("Edit flag..." if existing else "Flag cell...")

    def _open() -> None:
        from .layers import discover_layers
        regular, solved = discover_layers(session.data_dir)
        records = session.flag_records(*scope)
        dialog = FlagDialog(parent_widget, records=records,
                             chain=session.chain, regular_layers=regular,
                             solved_layers=solved,
                             chain_label=session.describe_chain())
        if dialog.exec() != QDialog.Accepted:
            return
        target = dialog.target(session.chain_key())
        if target.kind == "layers" and dialog.detach_selected():
            target = flags.FlagTarget.layer_group(target.layers, linked=False)
        if dialog.cleared:
            session.clear_scoped_flag(*scope, target,
                                      whole_group=not dialog.detach_selected())
            return
        if target.kind == "layers":
            desired = {key: value for key, value in {
                "color": dialog.color_name(),
                "comment": dialog.comment_text() or None,
            }.items() if value is not None}
            selected = set(target.layers)
            conflict = any(
                selected.intersection(group.get("layers", ()))
                and (set(group.get("layers", ())) != selected
                     or group.get("flag", {}) != desired)
                for group in records.get("layers", []))
            if conflict and QMessageBox.question(
                    parent_widget, "Replace layer flag?",
                    "The selected layers already carry a different flag or "
                    "belong to another linked group. Replace those targets?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        session.set_scoped_flag(*scope, target, color=dialog.color_name(),
                                comment=dialog.comment_text() or None)

    action.triggered.connect(_open)
