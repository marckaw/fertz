"""
Full-record ingredient editor -- embedded tab (issue #98).

The Ingredients grid's inline columns (Push, Bounce?, Min?) cover most
*scalar* spec fields. This tab covers what doesn't fit a grid cell at all
-- composition is a whole nutrient x fraction table, not a number, and a
rate_expression is a small tree, not a scalar -- plus the handful of scalar
fields that don't currently have a grid column of their own (common name,
kind, unit, is trace) and, as of M15.1, Purity (moved here exclusively,
default-hidden on the grid since it's a real assay fraction feeding dose
math, not display furniture). Reachable either directly (it's a static tab,
like every other panel) or via the Ingredients grid's right-click "Edit
ingredient...", which switches to this tab with that product preselected
(app.py mediates the cross-tab wiring).

Renaming a product is deliberately not offered here -- see the master GUI
plan's M5 notes: a name change would ripple into p_name/on_name/the slug/
every override layer that references the old parameter names, which is a
correctness-sensitive change this dialog has no business making silently.

Issue #98 also replaced the old OK/Cancel modal contract with instant
live-commit per field, matching how every other editable surface in the app
already works (Session.push_product_field_edit, the same undoable entry
point the Ingredients grid's own inline cells use) -- there is no
Apply/Save step here anymore, and Undo/Redo (already wired app-wide) is the
sole revert mechanism, same as it is for a grid cell. Neither this tab nor
the grid writes to disk directly -- that's still "Save ingredient
changes...", same explicit-save discipline as the rest of M5. Issue #119:
that button now lives on both tabs (this one has its own toolbar button,
wired in app.py the same way the grid's is), since every edit this tab
makes needs it too.
"""

from __future__ import annotations

import re
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QDoubleSpinBox, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QRadioButton, QScrollArea, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from fertz.model import K2O_TO_K, P2O5_TO_P
from fertz import impurities, store

from ..evidence_view import (
    evidence_blocks, has_evidence, purity_tooltip, render_html,
)
from ..registry import panel
from ..rows import _is_furniture
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..widgets import ComboBox

KINDS = ["product", "buffer", "acid", "water"]
UNITS = ["mg", "mL", "qts"]
_KEY_RE = re.compile(r"[^a-z0-9]+")


def _suggest_key(name: str) -> str:
    return _KEY_RE.sub("_", name.lower()).strip("_")

# (element, oxide, factor) -- element = oxide * factor, per fertz/model.py's
# own batch-level derivation (Formulation._add_dosed/_evaluate_batch).
# Issue #60: entering only one half through this editor used to save a
# composition dict where the two silently disagreed, with the derivation
# step then discarding whatever independent number the other half held.
_OXIDE_PAIRS = [("P", "P2O5", P2O5_TO_P), ("K", "K2O", K2O_TO_K)]
_OXIDE_TOLERANCE = 1e-4


class NullableDoubleSpinBox(QDoubleSpinBox):
    """A numeric editor whose empty text is a real ``None`` value.

    QDoubleSpinBox normally converts an empty edit back to zero, losing the
    important distinction between an explicit zero range endpoint and an
    endpoint inherited from nominal composition.
    """
    optionalValueChanged = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._blank = False
        self._reported_blank = False
        # Report a value only once the edit completes (Enter/Tab/focus
        # out), not on every keystroke -- each report is a session rebuild.
        self.setKeyboardTracking(False)
        self.valueChanged.connect(self._numeric_changed)
        self.lineEdit().textEdited.connect(self._text_edited)
        self.editingFinished.connect(self._editing_finished)

    def _numeric_changed(self, _value: float) -> None:
        self._blank = False
        self._reported_blank = False
        self.optionalValueChanged.emit()

    def _text_edited(self, text: str) -> None:
        self._blank = not text.strip()

    def _editing_finished(self) -> None:
        """An emptied field is reported as a real None once, when editing
        ends -- not mid-edit, where a backspace-then-retype would commit
        None and then the number."""
        if self._blank != self._reported_blank:
            self._reported_blank = self._blank
            self.optionalValueChanged.emit()

    def optional_value(self) -> float | None:
        return None if self._blank else self.value()

    def set_optional_value(self, value: float | None) -> None:
        with QSignalBlocker(self):
            self._blank = value is None
            self._reported_blank = self._blank
            if value is not None:
                super().setValue(value)
        if value is None:
            self.lineEdit().setText("")


class CompositionEditor(QWidget):
    """One row per nutrient, an editable spin box each, plus a read-only
    informational running sum -- deliberately not enforced, since
    water/anchor rows (chemistry-derived, not a plain mass fraction)
    legitimately don't sum to 1. Shared verbatim by M5.3's new-ingredient
    dialog.

    M15.3 (issue #60): P/P2O5 and K/K2O are paired -- editing either half of
    a pair live-updates the other via _OXIDE_PAIRS' conversion factors, so
    saving a composition with the two halves out of sync is no longer
    possible from here. A composition loaded already out of sync (an
    existing product hand-edited outside the GUI, or a pre-M15.3 mismatch)
    shows a warning rather than silently picking a side.

    Display units (added alongside issue #60's percentage rework):
    `Product.composition` is a mass fraction for a plain/buffer/acid
    product but raw ppm for a water product (its own docstring,
    fertz/model.py). Every spin box here shows -- and lets the user type --
    a *percentage* (fraction x100) for the former, and the untouched raw
    number for the latter; `values()`/`set_values()` still read and write
    the underlying raw units unchanged, via `_raw()`/`_display()` below, so
    what lands in data/products/<slug>.json never changes shape. `set_kind`
    lets the caller flip modes live as the Kind combo changes, converting
    every spin's *displayed* number so nothing is silently rescaled.

    Issue #98: emits `valuesChanged` once per genuine user edit (including
    a paired P/P2O5 edit, which touches two spins but should read as one
    logical change), and never during a programmatic reload
    (set_values()/set_kind()). The new-ingredient dialog never connects to
    this signal, so it sees no behavior change at all.

    Issue #99 (`show_range=True` in the shared editor): two extra columns, Low and High,
    editing `Product.composition_low`/`composition_high`. A nutrient's
    low/high is "unset" (falls back to the average, `model.py`'s own
    `product.composition_low or product.composition` then per-nutrient
    `.get(nutrient, average)`) unless it carries an explicit key in the
    dict -- and 0.0 is a legitimate explicit value there, not a signal of
    "unset," so override state is tracked explicitly (`_low_keys`/
    `_high_keys`, seeded from the loaded dict's own keys, grown only by a
    genuine edit) rather than inferred from the displayed number, which
    would also be vulnerable to a percent/ppm display-rounding trip
    misclassifying an untouched cell as "changed." An unset Low/High
    cell is shown *blank* (NullableDoubleSpinBox: an empty field is a real
    None, distinct from an explicit 0), and the model falls back to the
    average for it. Typing a number sets the override; emptying the field
    unsets it. A per-row Clear button removes a nutrient's override outright
    (whether it was just typed or was already on disk), leaving both cells
    blank; emits `rangeChanged`, kept separate from `valuesChanged` since
    the two map to different product fields (composition_low/
    composition_high vs. composition) that the panel commits independently
    -- see issue #99's docs/issues file for the full design."""

    valuesChanged = Signal()
    rangeChanged = Signal()

    def __init__(self, nutrients: list[str], composition: dict[str, float],
                 kind: str, parent: QWidget | None = None, *,
                 show_range: bool = False) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._is_percent = kind != "water"
        self._show_range = show_range

        self.heading_label = QLabel()
        layout.addWidget(self.heading_label)

        self.table = QTableWidget(0, 5 if show_range else 2, self)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        layout.addWidget(self.table)

        self.sum_label = QLabel()
        self.sum_label.setWordWrap(True)
        layout.addWidget(self.sum_label)

        self.oxide_warning_label = QLabel()
        self.oxide_warning_label.setWordWrap(True)
        self.oxide_warning_label.setStyleSheet("color: #b03030;")
        layout.addWidget(self.oxide_warning_label)

        if show_range:
            # Issue #99: same "flagged, not enforced" house style as
            # oxide_warning_label above -- informational only.
            self.range_warning_label = QLabel()
            self.range_warning_label.setWordWrap(True)
            self.range_warning_label.setStyleSheet("color: #b03030;")
            layout.addWidget(self.range_warning_label)

        # Wired *after* every spin's initial setValue in _populate_rows, so
        # seeding the table (construction, or a later set_values()/
        # rebuild_nutrients()) never itself fires a live-pairing update --
        # only a genuine user edit (or a programmatic setValue from
        # set_values(), which reseeds a pair together anyway) does.
        # _seeding_range is issue #99's analogous guard for the Low/High
        # columns -- see set_range_values()/set_kind()/_clear_range().
        self._pairing_active = False
        self._seeding_range = False
        # Issue #202: why the Low/High cells are read-only for an evidence
        # product (None = editable); see set_range_locked().
        self._range_lock_reason: str | None = None
        self._spins: dict[str, QDoubleSpinBox] = {}
        self._low_spins: dict[str, NullableDoubleSpinBox] = {}
        self._high_spins: dict[str, NullableDoubleSpinBox] = {}
        self._clear_buttons: dict[str, QPushButton] = {}
        self._low_keys: set[str] = set()
        self._high_keys: set[str] = set()
        self._oxide_pairs: list[tuple[str, str, float]] = []
        self._populate_rows(nutrients, composition)

        self._update_heading()
        self._update_sum()
        self._check_oxide_pairs()
        if show_range:
            self._check_range_order()

    def _populate_rows(self, nutrients: list[str],
                        composition: dict[str, float], *,
                        low: dict[str, float] | None = None,
                        high: dict[str, float] | None = None) -> None:
        """(Re)build `self.table`'s rows and `self._spins` from scratch for
        `nutrients`, seeding each spin from `composition` (or 0.0). Shared
        by __init__ (the real initial nutrient list, or issue #120's
        permanently-empty one at panel-construction time) and
        rebuild_nutrients (issue #120's later fix-up once a real list
        exists) -- callers own updating the heading/sum/oxide-warning
        afterward, same as __init__ always has.

        Issue #99: when `show_range` is set, also (re)builds the Low/High
        spins and per-row Clear button, seeded from `low`/`high` (each
        nutrient's key membership, not just its value, tracked via
        `_low_keys`/`_high_keys` -- see the class docstring). `low`/`high`
        default to `{}` rather than reusing `composition`'s absence, since
        an absent low/high key means "unset" while an absent composition
        key means "zero," two different things."""
        low = low or {}
        high = high or {}
        self.table.setRowCount(len(nutrients))
        self._spins = {}
        self._low_spins = {}
        self._high_spins = {}
        self._clear_buttons = {}
        if self._show_range:
            self._low_keys = set(low.keys()) & set(nutrients)
            self._high_keys = set(high.keys()) & set(nutrients)
        for row, nutrient in enumerate(nutrients):
            name_item = QTableWidgetItem(nutrient)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, name_item)

            spin = QDoubleSpinBox()
            self._configure_spin(spin)
            spin.setValue(self._display(float(composition.get(nutrient, 0.0))))
            self.table.setCellWidget(row, 1, spin)
            self._spins[nutrient] = spin

            if self._show_range:
                low_spin = NullableDoubleSpinBox()
                self._configure_spin(low_spin)
                low_spin.set_optional_value(
                    None if nutrient not in low else self._display(float(low[nutrient])))
                low_spin.optionalValueChanged.connect(
                    lambda n=nutrient: self._on_range_edited(n, "low"))
                self.table.setCellWidget(row, 2, low_spin)
                self._low_spins[nutrient] = low_spin

                high_spin = NullableDoubleSpinBox()
                self._configure_spin(high_spin)
                high_spin.set_optional_value(
                    None if nutrient not in high else self._display(float(high[nutrient])))
                high_spin.optionalValueChanged.connect(
                    lambda n=nutrient: self._on_range_edited(n, "high"))
                self.table.setCellWidget(row, 3, high_spin)
                self._high_spins[nutrient] = high_spin

                clear_button = QPushButton("Clear")
                clear_button.clicked.connect(
                    lambda _c=False, n=nutrient: self._clear_range(n))
                self.table.setCellWidget(row, 4, clear_button)
                self._clear_buttons[nutrient] = clear_button

        self._oxide_pairs = [(element, oxide, factor)
                             for element, oxide, factor in _OXIDE_PAIRS
                             if element in self._spins and oxide in self._spins]
        for element, oxide, factor in self._oxide_pairs:
            self._spins[element].valueChanged.connect(
                lambda _v, e=element, o=oxide, f=factor:
                    self._sync_oxide_pair(e, o, f, from_element=True))
            self._spins[oxide].valueChanged.connect(
                lambda _v, e=element, o=oxide, f=factor:
                    self._sync_oxide_pair(e, o, f, from_element=False))

        # Connected *last* (after the oxide-pairing lambdas above), on
        # purpose -- issue #98: Qt runs a signal's connected slots in
        # connection order, so for a paired spin this guarantees
        # _sync_oxide_pair has already resynced the partner spin before
        # _update_sum recomputes the sum and considers emitting
        # valuesChanged. Without this ordering, editing (say) P would emit
        # valuesChanged with P2O5 not yet resynced -- a listener reading
        # values() at that instant would see a momentarily-inconsistent
        # pair, and a live-commit caller could push it to the session.
        for spin in self._spins.values():
            spin.valueChanged.connect(self._update_sum)

    def rebuild_nutrients(self, nutrients: list[str]) -> None:
        """Rebuild the row set for a nutrient list that didn't exist yet at
        construction time (issue #120: IngredientEditorPanel.__init__ runs
        before any recipe is loaded, so the nutrient list it hands to this
        widget's constructor is always empty at first). Called from
        IngredientEditorPanel._refresh_products before its own set_values()
        reseed, so that reseed lands on real rows instead of zero of them.
        New rows seed at 0.0 -- fine, since the caller's set_values() runs
        immediately after this and overwrites them with real values.
        No-op if the nutrient list hasn't actually changed, so a
        chain_changed that doesn't touch the nutrient set doesn't churn
        the table."""
        if nutrients == list(self._spins.keys()):
            return
        self._populate_rows(nutrients, {})
        self._update_heading()
        self._update_sum()
        self._check_oxide_pairs()
        if self._show_range:
            self._check_range_order()

    # -- display <-> raw storage units ----------------------------------

    def _display(self, raw: float) -> float:
        """Raw stored value (fraction, or ppm for a water product) -> what
        a spin box shows."""
        return raw * 100 if self._is_percent else raw

    def _raw(self, displayed: float) -> float:
        """Inverse of `_display` -- what a spin box shows -> the raw value
        that goes into data/products/<slug>.json."""
        return displayed / 100 if self._is_percent else displayed

    def _configure_spin(self, spin: QDoubleSpinBox) -> None:
        """Apply the current mode's decimals/suffix/range to one spin box.
        Called per-spin at construction (before its initial setValue, so
        the value isn't clamped by the *default* QDoubleSpinBox range) and
        again over every spin from set_kind()."""
        spin.blockSignals(True)
        # Commit on Enter/Tab/focus-out, not per keystroke: every
        # valueChanged is a full session rebuild + undo entry.
        spin.setKeyboardTracking(False)
        if self._is_percent:
            spin.setDecimals(4)
            spin.setSuffix("%")
            spin.setRange(0.0, 200.0)
        else:
            spin.setDecimals(6)
            spin.setSuffix("")
            spin.setRange(0.0, 1_000_000.0)
        spin.blockSignals(False)

    def _configure_spins(self) -> None:
        """(Re)apply the current mode's decimals/suffix/range to every
        already-constructed spin box. Called from set_kind()."""
        for spin in self._spins.values():
            self._configure_spin(spin)

    def _update_heading(self) -> None:
        if self._is_percent:
            self.heading_label.setText("Composition (%):")
            labels = ["Nutrient", "%"]
        else:
            self.heading_label.setText(
                "Composition (raw ppm -- water ingredient):")
            labels = ["Nutrient", "ppm"]
        if self._show_range:
            labels += ["Low", "High", ""]
        self.table.setHorizontalHeaderLabels(labels)

    def set_kind(self, kind: str) -> None:
        """Flip display mode to match a Kind combo change, rescaling every
        spin's *displayed* number so the underlying raw value it represents
        doesn't change. No-op if the mode doesn't actually change (most
        Kind edits: product <-> buffer <-> acid are all percent-mode)."""
        new_is_percent = kind != "water"
        if new_is_percent == self._is_percent:
            return
        raws = {nutrient: self._raw(spin.value())
                for nutrient, spin in self._spins.items()}
        low_raws = {nutrient: (None if spin.optional_value() is None
                               else self._raw(spin.value()))
                    for nutrient, spin in self._low_spins.items()}
        high_raws = {nutrient: (None if spin.optional_value() is None
                                else self._raw(spin.value()))
                     for nutrient, spin in self._high_spins.items()}
        self._is_percent = new_is_percent
        self._configure_spins()
        for spin in self._low_spins.values():
            self._configure_spin(spin)
        for spin in self._high_spins.values():
            self._configure_spin(spin)
        # issue #98: _update_heading/_update_sum/_check_oxide_pairs moved
        # inside this guarded block (they used to run just after it) so
        # _update_sum's own valuesChanged emission stays suppressed for
        # this whole programmatic rescale, not just the setValue loop.
        # Issue #99: _seeding_range held the same way over the Low/High
        # rescale below, so it doesn't misread as a genuine edit either.
        self._pairing_active = True
        self._seeding_range = True
        try:
            for nutrient, spin in self._spins.items():
                spin.setValue(self._display(raws[nutrient]))
            for nutrient, spin in self._low_spins.items():
                value = low_raws[nutrient]
                spin.set_optional_value(None if value is None else self._display(value))
            for nutrient, spin in self._high_spins.items():
                value = high_raws[nutrient]
                spin.set_optional_value(None if value is None else self._display(value))
            self._update_heading()
            self._update_sum()
            self._check_oxide_pairs()
            if self._show_range:
                self._check_range_order()
        finally:
            self._pairing_active = False
            self._seeding_range = False

    # -- sum / oxide pairing ----------------------------------------------

    def _update_sum(self, *_args) -> None:
        total_raw = sum(self._raw(spin.value()) for spin in self._spins.values())
        total = self._display(total_raw)
        suffix = "%" if self._is_percent else ""
        self.sum_label.setText(
            f"Sum: {total:.4f}{suffix} -- informational only, not enforced "
            "(water/anchor rows legitimately don't sum to 1)")
        # Issue #98: gated on _pairing_active, which set_values()/set_kind()
        # hold for their entire reseed and _sync_oxide_pair holds for its
        # own resync -- so only a spin edited directly by the user (with
        # any paired partner already resynced, see the connection-order
        # comment in __init__) reaches here.
        if not self._pairing_active:
            self.valuesChanged.emit()

    def _sync_oxide_pair(self, element: str, oxide: str, factor: float, *,
                         from_element: bool) -> None:
        """Live-pair one P/P2O5 or K/K2O spin box against the other.
        Re-entrancy guarded: programmatically setting the other spin's
        value below fires *its* valueChanged right back into this method,
        which must no-op rather than bounce back and forth. Always computes
        in raw units (_raw()/_display()) so the pairing factor and
        tolerance stay correct regardless of the current display mode."""
        if self._pairing_active:
            return
        self._pairing_active = True
        try:
            if from_element:
                element_raw = self._raw(self._spins[element].value())
                self._spins[oxide].setValue(
                    self._display(element_raw / factor if factor else 0.0))
            else:
                oxide_raw = self._raw(self._spins[oxide].value())
                self._spins[element].setValue(
                    self._display(oxide_raw * factor))
        finally:
            self._pairing_active = False
        self._check_oxide_pairs()

    def _check_oxide_pairs(self) -> None:
        """Flags a pair that disagrees beyond rounding -- including the
        exact issue #60 shape (only one half ever entered, the other stuck
        at its 0.0 default). Only fires for a pair with at least one
        nonzero half; a product that carries neither P/P2O5 nor K/K2O at
        all (most of them) shows nothing. Compares in raw units so
        _OXIDE_TOLERANCE means the same thing regardless of display mode."""
        messages = []
        for element, oxide, factor in self._oxide_pairs:
            element_value = self._raw(self._spins[element].value())
            oxide_value = self._raw(self._spins[oxide].value())
            if element_value == 0.0 and oxide_value == 0.0:
                continue
            expected_oxide = element_value / factor if factor else 0.0
            if abs(oxide_value - expected_oxide) > _OXIDE_TOLERANCE:
                messages.append(
                    f"{element}={element_value:.6f} and {oxide}={oxide_value:.6f} "
                    f"disagree (expected {oxide}={expected_oxide:.6f} from "
                    f"{element}, or vice versa) -- edit either to resync.")
        self.oxide_warning_label.setText("\n".join(messages))
        self.oxide_warning_label.setVisible(bool(messages))

    def values(self) -> dict[str, float]:
        """Every nonzero fraction, in raw storage units. A composition dict
        in data/products/ only ever carries nutrients actually present in
        the product."""
        return {nutrient: self._raw(spin.value())
                for nutrient, spin in self._spins.items() if spin.value() != 0.0}

    def set_values(self, composition: dict[str, float]) -> None:
        """Reseed every spin box from raw storage units -- M5.3's
        new-ingredient dialog uses this to reload the table when the clone
        source changes, without rebuilding the widget; issue #98's
        IngredientEditorPanel uses it the same way on a product switch.
        Reseeding runs with live-pairing suppressed (same reason __init__
        wires the pairing connections only after its own initial setValue
        calls): without the guard, setting P2O5 then P from an incoming
        *mismatched* dict would have the P2O5 setValue immediately
        overwrite the not-yet-applied P value via _sync_oxide_pair, before
        this loop ever got to it -- silently losing the very mismatch the
        warning below exists to catch."""
        self._pairing_active = True
        try:
            for nutrient, spin in self._spins.items():
                spin.setValue(self._display(float(composition.get(nutrient, 0.0))))
        finally:
            self._pairing_active = False
        self._check_oxide_pairs()

    # -- low/high range (issue #99, show_range=True only) -----------------

    def low_values(self) -> dict[str, float]:
        """Every nutrient with a genuine Low override, in raw storage
        units -- same shape as values(). A nutrient absent here falls back
        to the model's own average, exactly as an absent key in
        data/products/<slug>.json's composition_low already does."""
        return {nutrient: self._raw(self._low_spins[nutrient].value())
                for nutrient in self._low_keys
                if self._low_spins[nutrient].optional_value() is not None}

    def high_values(self) -> dict[str, float]:
        """High-side twin of low_values()."""
        return {nutrient: self._raw(self._high_spins[nutrient].value())
                for nutrient in self._high_keys
                if self._high_spins[nutrient].optional_value() is not None}

    def set_range_values(self, low: dict[str, float] | None,
                          high: dict[str, float] | None) -> None:
        """Reseed every Low/High spin and the override key sets from raw
        storage units -- IngredientEditorPanel calls this on a product
        switch, right after its own set_values() call, same pairing as
        rebuild_nutrients()+set_values(). `low`/`high` may be None (a
        product with no range at all, e.g. composition_low never set) --
        treated the same as {}, no overrides anywhere, every cell showing
        the average."""
        if not self._show_range:
            return
        low = low or {}
        high = high or {}
        self._low_keys = set(low.keys()) & set(self._low_spins.keys())
        self._high_keys = set(high.keys()) & set(self._high_spins.keys())
        self._seeding_range = True
        try:
            for nutrient, spin in self._low_spins.items():
                spin.set_optional_value(None if nutrient not in low else
                                        self._display(float(low[nutrient])))
            for nutrient, spin in self._high_spins.items():
                spin.set_optional_value(None if nutrient not in high else
                                        self._display(float(high[nutrient])))
        finally:
            self._seeding_range = False
        self._refresh_clear_buttons()
        self._check_range_order()

    def set_range_enabled(self, enabled: bool) -> None:
        """Enable/disable every Low/High spin and Clear button -- called by
        the panel on a Kind change (water only) or a product switch, same
        kind-gated pattern _update_purity_enabled already uses for Purity.
        The main composition column is unaffected -- low/high is the only
        part of this table that's ever water-only, per issue #99's own
        scoping (composition_low/composition_high are inert outside water,
        see issue #123). A range locked by set_range_locked() stays
        disabled whatever the caller asks."""
        if not self._show_range:
            return
        enabled = enabled and self._range_lock_reason is None
        for spin in self._low_spins.values():
            spin.setEnabled(enabled)
        for spin in self._high_spins.values():
            spin.setEnabled(enabled)
        for button in self._clear_buttons.values():
            button.setEnabled(enabled)

    def set_range_locked(self, reason: str | None) -> None:
        """Issue #202: lock the Low/High cells with `reason` as their
        tooltip (None unlocks them). An evidence product's range is derived
        from its `composition_evidence` block, which `evidence.derive`
        refuses to combine with explicit composition_low/high, so an edit
        here could only fail; the cells show the derived values read-only."""
        if not self._show_range:
            return
        self._range_lock_reason = reason
        self.set_range_enabled(reason is None)
        for widget in (*self._low_spins.values(), *self._high_spins.values(),
                       *self._clear_buttons.values()):
            widget.setToolTip(reason or "")

    @property
    def range_locked(self) -> bool:
        return self._range_lock_reason is not None

    def _on_range_edited(self, nutrient: str, which: str) -> None:
        """Wired to a Low/High spin's valueChanged. Marks that nutrient as
        genuinely overridden (unless this edit is a programmatic reseed --
        set_range_values()/set_kind()/_clear_range() all hold
        _seeding_range for exactly that reason) and emits rangeChanged."""
        if self._seeding_range:
            return
        spin = (self._low_spins if which == "low" else self._high_spins)[nutrient]
        keys = self._low_keys if which == "low" else self._high_keys
        if spin.optional_value() is None:
            keys.discard(nutrient)
        else:
            keys.add(nutrient)
        if not self._pairing_active:
            for element, oxide, factor in self._oxide_pairs:
                if nutrient not in (element, oxide):
                    continue
                partner = oxide if nutrient == element else element
                value = spin.optional_value()
                paired = (None if value is None else
                          (self._raw(value) / factor if nutrient == element
                           else self._raw(value) * factor))
                self._pairing_active = True
                self._seeding_range = True
                try:
                    partner_spin = (self._low_spins if which == "low"
                                    else self._high_spins)[partner]
                    partner_spin.set_optional_value(
                        None if paired is None else self._display(paired))
                    if paired is None:
                        keys.discard(partner)
                    else:
                        keys.add(partner)
                finally:
                    self._seeding_range = False
                    self._pairing_active = False
                break
        self._check_range_order()
        self.rangeChanged.emit()

    def _clear_range(self, nutrient: str) -> None:
        """Drop `nutrient`'s override from both key sets (whether it was
        just typed this session or was already on disk before the panel
        ever loaded) and reseed its Low/High cells back to the average --
        the same average the model itself falls back to for an unranged
        nutrient, so this is always a faithful "unset," never a
        display-only reset that leaves stale data behind. Rides the exact
        same rangeChanged -> IngredientEditorPanel._commit_range ->
        push_product_field_edit path as a typed edit, so it lands on the
        undo stack the same way -- no separate mechanism needed."""
        if nutrient not in self._low_spins:
            return
        targets = {nutrient}
        for element, oxide, _factor in self._oxide_pairs:
            if nutrient == element:
                targets.add(oxide)
            elif nutrient == oxide:
                targets.add(element)
        self._seeding_range = True
        try:
            for target in targets:
                self._low_keys.discard(target)
                self._high_keys.discard(target)
                self._low_spins[target].set_optional_value(None)
                self._high_spins[target].set_optional_value(None)
        finally:
            self._seeding_range = False
        self._check_range_order()
        self.rangeChanged.emit()

    def _refresh_clear_buttons(self) -> None:
        """No-op placeholder kept deliberately trivial: the Clear button
        itself never changes appearance by override state (it always just
        means "remove this row's override, if any"), so there's nothing to
        refresh beyond what set_range_enabled already covers. Called from
        set_range_values() for symmetry with the rest of this section and
        as an obvious hook if that ever changes."""

    def _check_range_order(self) -> None:
        """Flags an overridden nutrient whose Low exceeds its High --
        informational only, same "flagged, not enforced" house style as
        _check_oxide_pairs. Only checks nutrients carrying a genuine
        override in *both* directions; an unedited cell just mirrors the
        average and can't disagree with itself."""
        messages = []
        for nutrient in sorted(self._low_keys & self._high_keys):
            low_raw = self._raw(self._low_spins[nutrient].value())
            high_raw = self._raw(self._high_spins[nutrient].value())
            if low_raw > high_raw:
                messages.append(
                    f"{nutrient}: Low ({self._display(low_raw):.4f}) exceeds "
                    f"High ({self._display(high_raw):.4f}).")
        self.range_warning_label.setText("\n".join(messages))
        self.range_warning_label.setVisible(bool(messages))


class RateExpressionEditor(QWidget):
    """
    Structured editor for a rate_expression tree (M15.1b) -- the shape
    fertz/expressions.py's own docstring describes: an optional max/min
    aggregate over one or more terms, each term a product of factors, each
    factor a named parameter, a running nutrient total, or a plain
    constant, any factor optionally inverted (1/x).

    Edited as typed rows -- a term is a group box, a factor is a row in
    that group's own small table -- never as an Excel-style formula string,
    per the user's explicit ask. Real data (data/products/*.json, checked while
    planning this) tops out at 4 terms and 3 factors per term, but nothing
    here hard-caps either; add/remove both work at any size. Shared
    verbatim by the New Ingredient dialog, same as CompositionEditor.

    Issue #98: emits `valuesChanged` once per structural edit (a term or
    factor added/removed, a factor's type/value/invert changed, or the
    aggregate combo switched), guarded by `self._loading` -- held for the
    whole of set_values() -- so a programmatic reload never emits. The
    new-ingredient dialog never connects to this signal.
    """

    _FACTOR_TYPES = ["Parameter", "Nutrient total", "Constant"]

    valuesChanged = Signal()

    def __init__(self, parameter_names: list[str], nutrient_names: list[str],
                 expression: dict | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._parameter_names = sorted(parameter_names)
        self._nutrient_names = list(nutrient_names)
        self._terms: list[dict[str, Any]] = []
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        hint = QLabel(
            "\"Parameter\" is any named value from the Parameters tab "
            "(including the two unit-conversion constants, P2O5_to_P/"
            "K2O_to_K). \"Nutrient total\" is the running ppm total this "
            "recipe has built up so far for that nutrient.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        aggregate_row = QHBoxLayout()
        aggregate_row.addWidget(QLabel("Combine terms:"))
        self.aggregate_combo = ComboBox()
        self.aggregate_combo.addItem("(single term)", None)
        self.aggregate_combo.addItem("Max of...", "max")
        self.aggregate_combo.addItem("Min of...", "min")
        self.aggregate_combo.currentIndexChanged.connect(self._changed)
        aggregate_row.addWidget(self.aggregate_combo)
        aggregate_row.addStretch()
        layout.addLayout(aggregate_row)

        # A rate can have several independent terms, but showing every
        # term's factor table at once makes this editor grow with the term
        # count. Keep the complete tree alive for values(), but expose one
        # term page at a time (issue #133).
        term_navigation = QHBoxLayout()
        self.previous_term_button = QPushButton("Previous")
        self.previous_term_button.clicked.connect(self._previous_term)
        term_navigation.addWidget(self.previous_term_button)
        self.term_page_label = QLabel()
        term_navigation.addWidget(self.term_page_label)
        self.next_term_button = QPushButton("Next")
        self.next_term_button.clicked.connect(self._next_term)
        term_navigation.addWidget(self.next_term_button)
        term_navigation.addStretch()
        layout.addLayout(term_navigation)

        self.term_stack = QStackedWidget()
        self.term_stack.currentChanged.connect(self._update_term_navigation)
        layout.addWidget(self.term_stack)

        self.add_term_button = QPushButton("Add term")
        self.add_term_button.clicked.connect(
            lambda: self._add_term({"factors": [{"parameter": ""}]}))
        layout.addWidget(self.add_term_button)

        self.set_values(expression)

    def _changed(self, *_args) -> None:
        """Issue #98's live-commit hook -- fires once per genuine
        structural edit, never during set_values' reseed."""
        if not self._loading:
            self.valuesChanged.emit()

    def set_names(self, parameter_names: list[str],
                  nutrient_names: list[str]) -> None:
        """Refresh the name lists a factor row's dropdowns are built from
        (issue #120: at panel-construction time no formulation/snapshot
        exists yet, so the lists __init__ received are always empty).
        Called from IngredientEditorPanel._refresh_products before its own
        set_values() reseed. Existing factor rows keep whatever they
        already show -- their combos were populated at row-creation time --
        until that following set_values() rebuilds every row from these
        now-current lists."""
        self._parameter_names = sorted(parameter_names)
        self._nutrient_names = list(nutrient_names)

    def set_values(self, expression: dict | None) -> None:
        """Reseed the whole tree -- mirrors CompositionEditor.set_values'
        role for the New Ingredient dialog's clone-source switch, and
        (issue #98) IngredientEditorPanel's product-switch reload."""
        self._loading = True
        try:
            for entry in list(self._terms):
                self._remove_term(entry)
            expression = expression or {}
            terms = expression.get("terms") or [{"factors": [{"parameter": ""}]}]
            index = self.aggregate_combo.findData(expression.get("aggregate"))
            self.aggregate_combo.setCurrentIndex(index if index >= 0 else 0)
            for term in terms:
                self._add_term(term)
            self._set_current_term(0)
        finally:
            self._loading = False

    def _add_term(self, term: dict) -> None:
        box = QGroupBox()
        box_layout = QVBoxLayout(box)

        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["Type", "Name / value", "Invert?", ""])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        box_layout.addWidget(table)

        add_factor_button = QPushButton("Add factor")
        remove_term_button = QPushButton("Remove term")
        button_row = QHBoxLayout()
        button_row.addWidget(add_factor_button)
        button_row.addWidget(remove_term_button)
        button_row.addStretch()
        box_layout.addLayout(button_row)

        entry = {"box": box, "table": table}
        # Add the page before adding its factors: a user-created term's
        # first factor emits valuesChanged, and values() must already see
        # that term when IngredientEditorPanel commits the edit.
        self._terms.append(entry)
        self.term_stack.addWidget(box)
        self._renumber_terms()
        self._set_current_term(len(self._terms) - 1)

        for factor in term.get("factors") or [{"parameter": ""}]:
            # Each _add_factor call below already fires _changed() once
            # (guarded by self._loading), so adding a term needs no
            # separate emission of its own.
            self._add_factor(table, factor)

        add_factor_button.clicked.connect(
            lambda: self._add_factor(table, {"parameter": ""}))
        remove_term_button.clicked.connect(lambda: self._remove_term(entry))

    def _remove_term(self, entry: dict) -> None:
        removed_index = self._terms.index(entry)
        self._terms.remove(entry)
        self.term_stack.removeWidget(entry["box"])
        entry["box"].setParent(None)
        entry["box"].deleteLater()
        self._renumber_terms()
        self._set_current_term(min(removed_index, len(self._terms) - 1))
        self._changed()

    def _renumber_terms(self) -> None:
        for index, entry in enumerate(self._terms):
            entry["box"].setTitle(f"Term {index + 1}")

    def _set_current_term(self, index: int) -> None:
        """Select one term page, or leave the stack empty after the user
        removes its final term. Page changes are pure presentation and must
        not look like an expression edit to valuesChanged listeners."""
        if self._terms:
            self.term_stack.setCurrentIndex(
                max(0, min(index, len(self._terms) - 1)))
        self._update_term_navigation()

    def _previous_term(self) -> None:
        self._set_current_term(self.term_stack.currentIndex() - 1)

    def _next_term(self) -> None:
        self._set_current_term(self.term_stack.currentIndex() + 1)

    def _update_term_navigation(self, *_args) -> None:
        """Keep the pager status honest through loading, adds, and removes.
        This deliberately has no _changed() call: page selection never
        alters the serialized expression."""
        count = len(self._terms)
        current = self.term_stack.currentIndex()
        if not count:
            self.term_page_label.setText("No terms")
            self.previous_term_button.setEnabled(False)
            self.next_term_button.setEnabled(False)
            return
        self.term_page_label.setText(f"Term {current + 1} of {count}")
        self.previous_term_button.setEnabled(current > 0)
        self.next_term_button.setEnabled(current < count - 1)

    def _add_factor(self, table: QTableWidget, factor: dict) -> None:
        row = table.rowCount()
        table.insertRow(row)

        type_combo = ComboBox()
        type_combo.addItems(self._FACTOR_TYPES)
        table.setCellWidget(row, 0, type_combo)

        parameter_combo = ComboBox()
        parameter_combo.setEditable(True)
        parameter_combo.addItems(self._parameter_names)

        nutrient_combo = ComboBox()
        nutrient_combo.addItems(self._nutrient_names)

        constant_spin = QDoubleSpinBox()
        constant_spin.setKeyboardTracking(False)
        constant_spin.setDecimals(6)
        constant_spin.setRange(-1_000_000.0, 1_000_000.0)

        value_stack = QStackedWidget()
        value_stack.addWidget(parameter_combo)
        value_stack.addWidget(nutrient_combo)
        value_stack.addWidget(constant_spin)
        table.setCellWidget(row, 1, value_stack)

        invert_check = QCheckBox()
        table.setCellWidget(row, 2, invert_check)

        remove_button = QPushButton("Remove")
        table.setCellWidget(row, 3, remove_button)
        remove_button.clicked.connect(
            lambda: self._remove_factor(table, remove_button))

        if "total" in factor:
            type_combo.setCurrentIndex(1)
            value_stack.setCurrentIndex(1)
            found = nutrient_combo.findText(factor["total"])
            if found >= 0:
                nutrient_combo.setCurrentIndex(found)
        elif "constant" in factor:
            type_combo.setCurrentIndex(2)
            value_stack.setCurrentIndex(2)
            constant_spin.setValue(float(factor["constant"]))
        else:
            type_combo.setCurrentIndex(0)
            value_stack.setCurrentIndex(0)
            parameter_combo.setCurrentText(str(factor.get("parameter", "")))
        invert_check.setChecked(bool(factor.get("invert")))

        type_combo.currentIndexChanged.connect(value_stack.setCurrentIndex)

        # Issue #98: wired only after the block above seeds each widget's
        # initial state -- same ordering discipline the type_combo
        # connection immediately above already follows -- so constructing
        # a fresh row (here, or via set_values' reseed, guarded by
        # self._loading) never itself counts as an edit.
        type_combo.currentIndexChanged.connect(self._changed)
        # Commit a typed parameter name when the edit finishes, or a
        # dropdown pick -- not on every keystroke.
        parameter_combo.lineEdit().editingFinished.connect(self._changed)
        parameter_combo.activated.connect(lambda _index: self._changed())
        nutrient_combo.currentTextChanged.connect(self._changed)
        constant_spin.valueChanged.connect(self._changed)
        invert_check.toggled.connect(self._changed)

        self._changed()

    def _remove_factor(self, table: QTableWidget, button: QPushButton) -> None:
        for row in range(table.rowCount()):
            if table.cellWidget(row, 3) is button:
                table.removeRow(row)
                self._changed()
                return

    def values(self) -> dict | None:
        """The exact fertz/expressions.py tree shape, or None if every term
        ended up empty (no factor with a real name/value) -- None means
        "no expression," matching Product.rate_expression's own type."""
        terms = []
        for entry in self._terms:
            table = entry["table"]
            factors = []
            for row in range(table.rowCount()):
                type_combo = table.cellWidget(row, 0)
                value_stack = table.cellWidget(row, 1)
                invert_check = table.cellWidget(row, 2)
                kind = type_combo.currentIndex()
                if kind == 0:
                    name = value_stack.widget(0).currentText().strip()
                    if not name:
                        continue
                    factor: dict[str, Any] = {"parameter": name}
                elif kind == 1:
                    factor = {"total": value_stack.widget(1).currentText()}
                else:
                    factor = {"constant": value_stack.widget(2).value()}
                if invert_check.isChecked():
                    factor["invert"] = True
                factors.append(factor)
            if factors:
                terms.append({"factors": factors})
        if not terms:
            return None
        expression: dict[str, Any] = {"terms": terms}
        aggregate = self.aggregate_combo.currentData()
        if aggregate:
            expression["aggregate"] = aggregate
        return expression


class IngredientEditorPanel(QWidget):
    """Embedded "Edit Ingredient" tab (issue #98) -- was
    IngredientEditorDialog, a modal popup opened only from the Ingredients
    grid's right-click menu. Now a static tab like every other panel
    (`@panel` below), with its own product-selector combo so it works
    standalone too, not only via that right-click -- see module docstring
    for the live-commit contract and why renaming isn't offered.

    `select_product()` is the public entry point app.py calls from the
    grid's right-click wiring; everything else here is this tab's own
    business."""

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self._current_name: str | None = None
        self._is_acid_stock = False
        self._has_evidence = False
        self._creating = False
        self._previous_name: str | None = None
        self._key_manually_edited = False
        self._common_name_manually_edited = False
        # Held for the duration of _load() -- every _commit*/ method checks
        # it first, so reseeding a field from a newly-selected product's
        # spec is never mistaken for a live user edit. Widgets whose
        # "changed" signal only ever fires on real interaction (the two
        # editingFinished-based spins, the QLineEdit) don't strictly need
        # it, but every commit slot checks it uniformly for one predictable
        # rule rather than a widget-by-widget exception list.
        self._loading = False
        # The reverse guard (issue #126): held for the duration of any
        # _commit*/_commit_rate() call. push_product_field_edit's
        # synchronous _rebuild_with_edits() re-emits chain_changed as a
        # side effect of the very edit a commit method is making, which
        # _refresh_products turns straight back into a reentrant _load()
        # call *mid-commit* -- with a two-field macro (_commit_rate,
        # _commit_range), from a spec that only has the first of the two
        # fields applied yet. _load() checks this to skip reseeding
        # entirely when reentered for the product already open, rather
        # than clobbering a widget the commit hasn't reached yet with a
        # partially-committed spec.
        self._committing = False
        # Issue #222: the message of the last refused Kind switch.
        self.last_kind_refusal: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.header_label = QLabel("No ingredient selected.")
        outer.addWidget(self.header_label)

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Ingredient:"))
        self.product_combo = ComboBox()
        self.product_combo.currentTextChanged.connect(self._on_product_selected)
        selector_row.addWidget(self.product_combo, 1)
        outer.addLayout(selector_row)

        # Issue #119: "Save ingredient changes..." used to exist only on
        # the Ingredients grid tab, even though every field edited here
        # (composition, rate, purity, density, kind, unit, common name,
        # is-trace) needs it too -- app.py wires this up the same way it
        # wires the grid's own save_button (enable/disable off
        # session.product_edits, the shared
        # Session.save_product_edits/_save_product_edits logic).
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 4, 0, 4)
        self.save_button = QPushButton("Save ingredient changes...")
        self.save_button.setEnabled(False)
        self.save_button.setToolTip(
            "Write this ingredient's pending edits (composition, rate, "
            "purity, density, push, bounce, minimize, kind, unit, common "
            "name, is-trace) to data/products/<slug>.json.")
        toolbar.addWidget(self.save_button)
        self.create_button = QPushButton("Create ingredient")
        self.create_button.clicked.connect(self.create_new_product)
        toolbar.addWidget(self.create_button)
        self.cancel_create_button = QPushButton("Cancel")
        self.cancel_create_button.clicked.connect(self.cancel_new_product)
        toolbar.addWidget(self.cancel_create_button)
        toolbar.addStretch(1)
        outer.addLayout(toolbar)

        # A plain QScrollArea, not views.wrap_scrollable/
        # finalize_scrollable_dialog -- those are calibrated for a modal
        # exec()'s screen-fraction sizing, which doesn't apply to a tab
        # sized by the workspace splitter.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer.addWidget(scroll, 1)

        self.form_container = QWidget()
        scroll.setWidget(self.form_container)
        container_layout = QVBoxLayout(self.form_container)

        form = QFormLayout()
        self._form = form

        self.name_edit = QLineEdit()
        self.name_edit.textChanged.connect(self._draft_name_changed)
        form.addRow("Name", self.name_edit)
        self.key_edit = QLineEdit()
        self.key_edit.textEdited.connect(self._draft_key_edited)
        form.addRow("Parameter key", self.key_edit)

        self.common_name_edit = QLineEdit()
        self.common_name_edit.textEdited.connect(self._draft_common_name_edited)
        self.common_name_edit.editingFinished.connect(
            lambda: self._commit(
                "common_name", self.common_name_edit.text().strip() or None))
        form.addRow("Common name", self.common_name_edit)

        self.kind_combo = ComboBox()
        self.kind_combo.addItems(KINDS)
        form.addRow("Kind", self.kind_combo)

        self.unit_combo = ComboBox()
        self.unit_combo.addItems(UNITS)
        self.unit_combo.currentTextChanged.connect(
            lambda unit: self._commit("unit", unit))
        form.addRow("Unit", self.unit_combo)

        self.purity_spin = QDoubleSpinBox()
        self.purity_spin.setDecimals(6)
        self.purity_spin.setRange(0.0, 2.0)
        self.purity_spin.editingFinished.connect(
            lambda: self._commit("purity", self.purity_spin.value()))
        form.addRow("Purity", self.purity_spin)
        self.kind_combo.currentTextChanged.connect(self._update_purity_enabled)
        # composition_editor doesn't exist yet -- wired to set_kind(), and
        # the live commit added, once it's constructed below.

        self.density_spin = QDoubleSpinBox()
        self.density_spin.setDecimals(4)
        self.density_spin.setRange(0.0, 5.0)
        self.density_spin.editingFinished.connect(self._commit_density)
        form.addRow("Density (g/mL)", self.density_spin)
        self.unit_combo.currentTextChanged.connect(self._update_density_enabled)

        self.push_spin = QDoubleSpinBox()
        self.push_spin.setDecimals(6)
        self.push_spin.setRange(0.0, 1_000_000.0)
        self.push_spin.editingFinished.connect(
            lambda: self._commit("push", self.push_spin.value()))
        form.addRow("Push", self.push_spin)

        self.bounce_check = QCheckBox()
        self.bounce_check.toggled.connect(
            lambda checked: self._commit("bounce", checked))
        form.addRow("Bounce", self.bounce_check)

        self.minimize_check = QCheckBox()
        self.minimize_check.toggled.connect(
            lambda checked: self._commit("minimize", checked))
        form.addRow("Min", self.minimize_check)

        self.trace_check = QCheckBox()
        self.trace_check.toggled.connect(
            lambda checked: self._commit("is_trace", checked))
        form.addRow("Is trace?", self.trace_check)

        self.fe_chelate_check = QCheckBox()
        self.fe_chelate_check.toggled.connect(
            lambda checked: self._commit("is_fe_chelate", checked))
        form.addRow("Fe chelate?", self.fe_chelate_check)

        self._creation_fields = (self.name_edit, self.key_edit)
        self._set_creation_controls(False)

        container_layout.addLayout(form)

        container_layout.addWidget(
            QLabel("Rate (M15.1b -- only the checked mode is active; while "
                   "Computed is checked, Value is a live read-only preview, "
                   "issue #127):"))
        rate_mode_row = QHBoxLayout()
        self.rate_fixed_radio = QRadioButton("Fixed value")
        self.rate_computed_radio = QRadioButton("Computed")
        rate_mode_group = QButtonGroup(self)
        rate_mode_group.addButton(self.rate_fixed_radio)
        rate_mode_group.addButton(self.rate_computed_radio)
        rate_mode_row.addWidget(self.rate_fixed_radio)
        rate_mode_row.addWidget(self.rate_computed_radio)
        rate_mode_row.addStretch()
        container_layout.addLayout(rate_mode_row)

        self.rate_value_spin = QDoubleSpinBox()
        self.rate_value_spin.setDecimals(6)
        self.rate_value_spin.setRange(0.0, 1_000_000.0)
        self.rate_value_spin.editingFinished.connect(self._commit_rate)
        rate_value_row = QFormLayout()
        rate_value_row.addRow("Value", self.rate_value_spin)
        container_layout.addLayout(rate_value_row)

        parameter_names = (list(session.snapshot.parameters)
                           if session.snapshot is not None else [])
        nutrients = (session.formulation.nutrients
                    if session.formulation is not None else [])
        self.rate_expression_editor = RateExpressionEditor(
            parameter_names, nutrients, None, self)
        self.rate_expression_editor.valuesChanged.connect(self._commit_rate)
        container_layout.addWidget(self.rate_expression_editor)

        # Issue #126: both rate widgets stay visible all the time, rather
        # than being swapped through a QStackedWidget keyed off the radio's
        # toggled signal -- Qt only emits toggled for a button whose checked
        # state actually *changes*, so on a fresh panel's very first _load()
        # (the button group starts with neither button checked) setChecked
        # (True) on whichever radio matched the product's mode could leave
        # the stack showing its construction-time default page regardless of
        # what the radio said. Showing both at once has no stale page to
        # fall out of sync in the first place. Only the checked radio
        # decides which one is actually active/saved (_commit_rate below).
        #
        # Issue #127: rate_value_spin itself is no longer unconditionally
        # *enabled* the way rate_expression_editor is, though -- while
        # Computed is checked it's a read-only live preview of what Computed
        # currently evaluates to for the loaded recipe (_refresh_rate_preview
        # below), not an editable literal, so there is nothing meaningful a
        # user could "prepare" in it. rate_expression_editor still is a
        # genuine staging area: it stays enabled in both modes so a
        # Computed expression can be built (or kept) while Fixed is active
        # and survives a save made in that state.
        self.rate_fixed_radio.toggled.connect(lambda _checked: self._commit_rate())

        self.composition_editor = CompositionEditor(
            nutrients, {}, "product", self, show_range=True)
        self.composition_editor.valuesChanged.connect(self._commit_composition)
        self.composition_editor.rangeChanged.connect(self._commit_range)
        container_layout.addWidget(self.composition_editor)

        # Issue #202: read-only Evidence section, shown only for a product
        # whose record carries composition_evidence / acid strength_range.
        # No write path: the evidence stays in data/products/<slug>.json.
        self.evidence_section = QWidget()
        evidence_layout = QVBoxLayout(self.evidence_section)
        evidence_layout.setContentsMargins(0, 0, 0, 0)
        self.evidence_toggle = QToolButton()
        self.evidence_toggle.setText("Evidence")
        self.evidence_toggle.setCheckable(True)
        self.evidence_toggle.setChecked(True)
        self.evidence_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.evidence_toggle.setArrowType(Qt.DownArrow)
        self.evidence_toggle.setToolTip(
            "Read-only: the composition evidence (assays, priors, spec, "
            "moisture, stock preparation, titration endpoints) is edited in "
            "products/<slug>.json in the data folder, never rewritten by the GUI.")
        self.evidence_toggle.toggled.connect(self._toggle_evidence)
        evidence_layout.addWidget(self.evidence_toggle)
        self.evidence_text = QTextBrowser()
        self.evidence_text.setOpenLinks(False)
        self.evidence_text.setMinimumHeight(180)
        evidence_layout.addWidget(self.evidence_text)
        self.evidence_section.setVisible(False)
        container_layout.addWidget(self.evidence_section)
        self.kind_combo.currentTextChanged.connect(
            self.composition_editor.set_kind)
        self.kind_combo.currentTextChanged.connect(
            lambda _kind: self.composition_editor.set_range_enabled(
                not self._is_acid_stock))
        self.kind_combo.currentTextChanged.connect(self._commit_kind)

        bind_tab_refresh(self, session, rebuild=self._refresh_products,
                         settled=self._refresh_rate_preview)
        self._refresh_products()

    # -- reload / selection --------------------------------------------------

    def _set_creation_controls(self, creating: bool) -> None:
        for field in self._creation_fields:
            field.setVisible(creating)
            label = self._form.labelForField(field)
            if label is not None:
                label.setVisible(creating)
        self.create_button.setVisible(creating)
        self.cancel_create_button.setVisible(creating)
        self.save_button.setVisible(not creating)

    def _draft_name_changed(self, name: str) -> None:
        if not self._creating or self._loading:
            return
        if not self._key_manually_edited:
            with QSignalBlocker(self.key_edit):
                self.key_edit.setText(_suggest_key(name))
        if not self._common_name_manually_edited:
            with QSignalBlocker(self.common_name_edit):
                self.common_name_edit.setText(name)

    def _draft_key_edited(self, _text: str) -> None:
        if self._creating and not self._loading:
            self._key_manually_edited = True

    def _draft_common_name_edited(self, _text: str) -> None:
        if self._creating and not self._loading:
            self._common_name_manually_edited = True

    def begin_new_product(self) -> None:
        """Enter one persistent blank draft; repeated requests keep it."""
        if self._creating:
            self.name_edit.setFocus()
            return
        self._previous_name = self._current_name
        self._creating = True
        self._is_acid_stock = False
        self._key_manually_edited = False
        self._common_name_manually_edited = False
        self.product_combo.setEnabled(False)
        self._set_creation_controls(True)
        self._loading = True
        try:
            self._current_name = None
            self.header_label.setText("New ingredient")
            self.form_container.setEnabled(True)
            self.name_edit.clear()
            self.key_edit.clear()
            self.common_name_edit.clear()
            self.kind_combo.setCurrentText("product")
            self.unit_combo.setCurrentText("mg")
            self.purity_spin.setValue(1.0)
            self.purity_spin.setToolTip("")
            self.push_spin.setValue(0.0)
            self.bounce_check.setChecked(False)
            self.minimize_check.setChecked(False)
            self.trace_check.setChecked(False)
            self.fe_chelate_check.setChecked(False)
            self.rate_fixed_radio.setChecked(True)
            self.rate_value_spin.setValue(0.0)
            self.rate_expression_editor.set_values(None)
            self.composition_editor.set_kind("product")
            self.composition_editor.set_values({})
            self.composition_editor.set_range_values(None, None)
            self._has_evidence = False
            self.composition_editor.set_range_locked(None)
            self.composition_editor.setEnabled(True)
            self.evidence_section.setVisible(False)
        finally:
            self._loading = False
        self.name_edit.setFocus()

    def cancel_new_product(self) -> None:
        if not self._creating:
            return
        previous = self._previous_name
        self._creating = False
        self.product_combo.setEnabled(True)
        self._set_creation_controls(False)
        self.select_product(previous or self.product_combo.currentText())

    def create_new_product(self) -> None:
        name = self.name_edit.text().strip()
        key = self.key_edit.text().strip()
        if (not name or not key
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or not store.slugify(name)):
            QMessageBox.warning(self, "Invalid ingredient", "Name and a valid parameter key are required.")
            return
        if self.session.formulation is None:
            return
        if any(p.name == name for p in self.session.formulation.products):
            QMessageBox.warning(self, "Ingredient exists", f"{name!r} already exists.")
            return
        parameters = self.session.formulation.parameter_set.defaults
        if f"P_{key}" in parameters or f"On_{key}" in parameters:
            QMessageBox.warning(self, "Parameter key exists", f"{key!r} is already in use.")
            return
        spec = {
            "name": name, "common_name": self.common_name_edit.text().strip() or name,
            "kind": self.kind_combo.currentText(), "unit": self.unit_combo.currentText(),
            "composition": self.composition_editor.values(),
            "composition_low": self.composition_editor.low_values() or None,
            "composition_high": self.composition_editor.high_values() or None,
            "purity": self.purity_spin.value(), "push": self.push_spin.value(),
            "density_g_ml": self.density_spin.value() or None,
            "bounce": self.bounce_check.isChecked(), "minimize": self.minimize_check.isChecked(),
            "is_trace": self.trace_check.isChecked(), "is_fe_chelate": self.fe_chelate_check.isChecked(),
            "p_name": f"P_{key}", "on_name": f"On_{key}", "static": False,
            "static_name": f"Static_{key}", "min_name": f"Min_{key}",
            "push_name": f"Push_{key}", "bounce_name": f"Bounce_{key}",
            "rate_value": (self.rate_value_spin.value()
                           if self.rate_fixed_radio.isChecked() else None),
            "rate_expression": (None if self.rate_fixed_radio.isChecked()
                                else self.rate_expression_editor.values()),
        }
        slug = store.slugify(name)
        try:
            store.save_product(self.session.data_dir, spec)
            order, order_mtime = store.load_product_order(self.session.data_dir)
            store.save_product_order(self.session.data_dir, order + [slug],
                                     expected_mtime=order_mtime)
            defaults, defaults_mtime = store.load_defaults(self.session.data_dir)
            store.save_defaults(
                self.session.data_dir,
                {**defaults, f"On_{key}": {"value": False},
                 f"P_{key}": {"value": 0.0},
                 f"Static_{key}": {"value": False},
                 f"Min_{key}": {"value": self.minimize_check.isChecked()},
                 f"Push_{key}": {"value": self.push_spin.value()},
                 f"Bounce_{key}": {"value": self.bounce_check.isChecked()}},
                expected_mtime=defaults_mtime)
        except Exception as exc:
            QMessageBox.critical(self, "Create ingredient failed", str(exc))
            return
        self._creating = False
        self.product_combo.setEnabled(True)
        self._set_creation_controls(False)
        self.session.refresh_catalog()
        self.select_product(name)

    def _refresh_products(self) -> None:
        """Repopulate the selector from the current formulation. Only on
        session.chain_changed (a real formulation swap can change the
        product set entirely) -- deliberately not on session.
        snapshot_changed, which fires on every recompute anywhere in the
        app and would otherwise reload this tab's fields far more often
        than the product set actually changes, stomping in-progress
        typing. Preserves the current selection if it still exists, else
        falls back to the first product, else the empty state."""
        previous = self._current_name
        formulation = self.session.formulation
        names = ([product.name for product in formulation.products
                  if not _is_furniture(product)]
                 if formulation is not None else [])
        with QSignalBlocker(self.product_combo):
            self.product_combo.clear()
            self.product_combo.addItems(names)
            if previous in names:
                self.product_combo.setCurrentText(previous)
        # Issue #120: the nutrient/parameter lists computed at __init__
        # time are always empty (no formulation/snapshot exists yet then).
        # chain_changed only fires once _rebuild_with_edits has set both
        # session.formulation and session.snapshot, so by the time this
        # runs the real lists are available whenever a formulation exists
        # at all -- refresh both widgets before _load() reseeds values
        # into them.
        parameter_names = (list(self.session.snapshot.parameters)
                           if self.session.snapshot is not None else [])
        nutrients = (self.session.formulation.nutrients
                    if self.session.formulation is not None else [])
        self.composition_editor.rebuild_nutrients(nutrients)
        self.rate_expression_editor.set_names(parameter_names, nutrients)
        if not self._creating:
            self._load(self.product_combo.currentText() if names else None)

    def _on_product_selected(self, name: str) -> None:
        if not name or self._creating:
            return
        self._load(name)

    def select_product(self, name: str | None) -> None:
        """Public entry point for the Ingredients grid's "Edit
        ingredient..." right-click (wired in app.py). Sets the combo under
        a signal blocker so the explicit _load() call below is the only
        reseed that happens, not a second one via currentTextChanged."""
        if self._creating:
            return
        with QSignalBlocker(self.product_combo):
            self.product_combo.setCurrentText(name or "")
        self._load(name)

    def _load(self, name: str | None) -> None:
        """(Re)seed every field from `name`'s current spec -- product_spec()
        reads the *display* formulation, already patched with any pending
        product_edits, so this is naturally "spec + pending edits" with no
        extra merge needed, same as the old dialog's reopen behavior.

        Guarded by self._loading throughout, so none of the programmatic
        setValue/setChecked/set_values calls below are mistaken for a live
        user edit by _commit/_commit_rate/_commit_composition."""
        if self._creating:
            return
        if self._committing and name == self._current_name:
            # Issue #126: a commit method further up this same tab's own
            # call stack (_commit/_commit_rate/_commit_composition/
            # _commit_range) is what triggered this call, via
            # push_product_field_edit's synchronous _rebuild_with_edits ->
            # chain_changed -> _refresh_products -- not a genuinely
            # external change. Reseeding here would reread a
            # partially-committed spec mid-macro (e.g. a two-field commit
            # that has only pushed the first of its two fields so far) and
            # clobber a widget the commit hasn't reached yet -- concretely,
            # _commit_rate's rate_value push used to reenter here while
            # rate_expression hadn't been nulled out yet, so this method
            # would reseed rate_expression_editor from that stale-but-still
            # -truthy expression, and the *second* push's own reentrant
            # call would then reseed it again from the just-nulled
            # rate_expression -- wiping the live expression the user was
            # switching away from, not just displaying it, so switching
            # back read nothing back out of it. name == self._current_name
            # keeps this scoped to "reentrant for the product already
            # open," not a genuinely different reseed this guard has no
            # business swallowing.
            return
        self._loading = True
        try:
            self._current_name = name
            if name is None:
                self.header_label.setText("No ingredient selected.")
                self.form_container.setEnabled(False)
                return
            # The supplemental-water instance ("Extra RO H2O") has no spec
            # file of its own, so an edit could never be saved: show it
            # read-only and point at its source product.
            virtual = not self.session.product_spec(name)
            self.header_label.setText(
                f"{name} -- derived supplemental-water instance; edit its "
                "source water product instead" if virtual
                else f"Editing: {name}")
            self.form_container.setEnabled(not virtual)

            current = self.session.product_spec(name)
            self._is_acid_stock = bool(current.get("acid_stock"))

            self.common_name_edit.setText(current.get("common_name") or "")

            self.kind_combo.setCurrentIndex(
                max(0, self.kind_combo.findText(current.get("kind", "product"))))
            self.kind_combo.setEnabled(not self._is_acid_stock)

            self.unit_combo.setCurrentIndex(
                max(0, self.unit_combo.findText(current.get("unit") or "mg")))

            purity_value = current.get("purity")
            self.purity_spin.setValue(
                float(purity_value) if isinstance(purity_value, (int, float))
                else 1.0)
            # kind_combo's currentTextChanged (just above) may not have
            # fired at all if the new product's kind matches the old
            # selection's, so these need an explicit re-run regardless.
            self._update_purity_enabled(self.kind_combo.currentText())

            density_value = current.get("density_g_ml")
            self.density_spin.setValue(
                float(density_value)
                if isinstance(density_value, (int, float)) else 0.0)
            # unit_combo's currentTextChanged (above) may not have fired --
            # same reasoning as _update_purity_enabled's own re-run.
            self._update_density_enabled(self.unit_combo.currentText())

            self.push_spin.setValue(float(current.get("push") or 0.0))
            self.bounce_check.setChecked(bool(current.get("bounce")))
            self.minimize_check.setChecked(bool(current.get("minimize")))
            self.trace_check.setChecked(bool(current.get("is_trace")))
            self.fe_chelate_check.setChecked(bool(current.get("is_fe_chelate")))

            # Issue #127: rate_mode decides the active side explicitly --
            # not inferred from which of rate_value/rate_expression happens
            # to be truthy, since both can now carry real, preserved data
            # at once. Falls back to the old truthiness inference only for
            # a spec that predates the field (matches Product's own parser).
            mode = current.get("rate_mode") or (
                "computed" if current.get("rate_expression") else "fixed")
            if mode == "computed":
                self.rate_computed_radio.setChecked(True)
            else:
                self.rate_fixed_radio.setChecked(True)
            self.rate_value_spin.setEnabled(mode == "fixed")
            if mode == "fixed":
                rate_value = current.get("rate_value")
                self.rate_value_spin.setValue(
                    float(rate_value)
                    if isinstance(rate_value, (int, float)) else 0.0)
            self.rate_expression_editor.set_values(current.get("rate_expression"))
            self._refresh_rate_preview()

            self.composition_editor.set_kind(self.kind_combo.currentText())
            self.composition_editor.set_values(current.get("composition") or {})
            self._seed_derived_view(name, current)
            # kind_combo's currentTextChanged (wired in __init__) may not
            # have fired -- same reasoning as _update_purity_enabled's own
            # explicit re-run above.
            self.composition_editor.set_range_enabled(not self._is_acid_stock)
            self.composition_editor.setEnabled(not self._is_acid_stock)
            self.composition_editor.setToolTip(
                "Formula-defined acid stock: composition is derived from "
                "acid_stock atoms and cannot be edited independently."
                if self._is_acid_stock else "")
        finally:
            self._loading = False

    @staticmethod
    def _evidence_provenance(product) -> str:
        provenance = getattr(product, "range_provenance", None) or {}
        return next(iter(provenance.values()), "see the Evidence section")

    def _seed_derived_view(self, name: str | None, current: dict) -> None:
        """Issue #202: everything shown from the *derived* Product -- an
        evidence product's locked Low/High cells, the purity tooltip and the
        Evidence section. Called by _load() and again after a commit, since
        _load() skips its own reseed while a commit is on the stack and the
        derived values change with the edit (a label composition or purity
        edit moves every central/low/high)."""
        formulation = self.session.formulation
        product = (formulation.by_name.get(name)
                   if formulation is not None and name is not None else None)
        self._has_evidence = bool(current.get("composition_evidence"))
        low = current.get("composition_low")
        high = current.get("composition_high")
        if (self._has_evidence and product is not None
                and product.composition_low is not None):
            low, high = product.composition_low, product.composition_high
        was_loading, self._loading = self._loading, True
        try:
            # #216: the trace-contaminant tooltip rides the reseed path so it
            # survives a commit.
            self.name_edit.setToolTip(
                impurities.describe(product) if product is not None else "")
            self.composition_editor.set_range_values(low, high)
            self.composition_editor.set_range_locked(
                "Derived from this product's composition_evidence "
                f"({self._evidence_provenance(product)}); the range cannot "
                "be combined with explicit Low/High values. Edit "
                f"products/{store.slugify(name)}.json in the data folder to change it."
                if self._has_evidence and name is not None else None)
            self.purity_spin.setToolTip(
                purity_tooltip(product, current) if product is not None
                else "")
            if (product is None or formulation is None
                    or not has_evidence(current)):
                self.evidence_section.setVisible(False)
                self.evidence_text.setHtml("")
                return
            self.evidence_section.setVisible(True)
            snapshot = self.session.snapshot
            state = (formulation.is_stock(product, snapshot.parameters)
                     if (current.get("composition_evidence") or {}).get("stock")
                     and snapshot is not None else None)
            self.evidence_text.setHtml(
                render_html(evidence_blocks(product, current, state)))
        finally:
            self._loading = was_loading

    def _refresh_after_commit(self) -> None:
        """Re-seed the derived-value widgets once a commit has finished
        (see _seed_derived_view); a no-op for an unsaved/unselected row."""
        name = self._current_name
        if name is None or self._creating or self._loading:
            return
        self._seed_derived_view(name, self.session.product_spec(name))

    def _toggle_evidence(self, expanded: bool) -> None:
        self.evidence_toggle.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow)
        self.evidence_text.setVisible(expanded)

    def _update_purity_enabled(self, kind: str) -> None:
        """Water rows hold a label ("Total") in this field on the sheet,
        not an assay fraction -- Formulation._build_product already reads
        that as "no derate" (purity 1.0) rather than a real number. Editing
        it here would silently overwrite that label with a fabricated
        fraction -- this is the only place Purity is edited at all
        (M15.1), so this is the sole remaining guard for it."""
        self.purity_spin.setEnabled(kind != "water" and not self._is_acid_stock)

    def _update_density_enabled(self, unit: str) -> None:
        """Density only means something for an mL-dosed product, and acids
        already carry their own sourced density under acid_stock.density --
        a second, conflicting top-level figure for them would be confusing
        and unused (only _add_dosed's liquid-composition path reads
        density_g_ml; acid_stock's own molarity math reads its own nested
        field). Same kind-gated pattern _update_purity_enabled already uses
        for Purity. Issue #153."""
        self.density_spin.setEnabled(unit == "mL" and not self._is_acid_stock)

    # -- live commit -----------------------------------------------------

    def _commit(self, field: str, value: Any) -> None:
        """Live-commit one field the instant its edit completes -- issue
        #98, mirrors ingredients.py's _field_set(field) factory for the
        grid's own inline cells. Guarded by self._loading so a reload
        never manufactures an edit; self._committing (issue #126) guards
        the reverse direction, so this push's own reentrant _load() can't
        clobber a widget the commit hasn't reached yet."""
        if self._loading or self._creating or self._current_name is None:
            return
        self._committing = True
        try:
            self.session.push_product_field_edit(self._current_name, field, value)
        finally:
            self._committing = False
        self._refresh_after_commit()

    def kind_switch_refusal(self, name: str, kind: str) -> str | None:
        """Issue #222: why ``name`` can't become ``kind``, or None. The
        impurity block is validated against the product's kind, so a switch
        it would fail (a water's `in_composition` metals) is refused up
        front instead of raising inside the undo command (the user, 2026-11-23:
        refuse with a message, change no data)."""
        spec = self.session.product_spec(name)
        try:
            impurities.parse(name, {**spec, "kind": kind})
        except ValueError as exc:
            metals = sorted(
                metal for metal, entry in
                ((spec.get("impurities") or {}).get("metals") or {}).items()
                if isinstance(entry, dict)
                and entry.get("status") == "in_composition")
            if kind != "water" and metals and "in_composition" in str(exc):
                return (f"{name} can't become a {kind}: its impurity "
                        f"metal(s) {', '.join(metals)} are marked "
                        "'in composition', which only a water may use. "
                        "Change those entries in its data/products record "
                        "first.")
            return f"{name} can't become a {kind}: {exc}"
        return None

    def _commit_kind(self, kind: str) -> None:
        if self._loading or self._creating or self._current_name is None:
            return
        name = self._current_name
        self.last_kind_refusal = None
        reason = self.kind_switch_refusal(name, kind)
        if reason is None:
            self._commit("kind", kind)
            return
        # The combo's earlier slots already re-shaped the editor for the
        # refused kind (set_kind rescales ppm into percent spins, clamped):
        # reload the product so the combo and every value match its spec.
        self._load(name)
        self.last_kind_refusal = reason
        QMessageBox.warning(self, "Kind not changed", reason)

    def _commit_density(self) -> None:
        """A density spin left at 0 over an unset (None) density is not an
        edit: committing 0.0 would turn "no sourced density" (which the
        model reads as 1.0 g/mL) into a literal zero."""
        value = self.density_spin.value()
        if (value == 0 and self._current_name is not None
                and self.session.product_spec(
                    self._current_name).get("density_g_ml") is None):
            return
        self._commit("density_g_ml", value)

    def _commit_composition(self) -> None:
        if (self._loading or self._creating or self._current_name is None
                or self._is_acid_stock):
            return
        self._committing = True
        try:
            self.session.push_product_field_edit(
                self._current_name, "composition", self.composition_editor.values())
        finally:
            self._committing = False
        self._refresh_after_commit()

    def _commit_range(self) -> None:
        """Issue #99: composition_low/composition_high commit as one undo
        atomic update, same two-field-pair pattern _commit_rate uses below
        -- a Clear click touches both fields at once and should undo as a
        single step, not two. Guarded the same way _commit_composition is;
        an acid-stock product's range is exactly as derived/uneditable as
        its composition, and set_range_enabled already keeps this disabled
        for anything but a water-kind product regardless.

        Both values are read off composition_editor before the atomic push.
        The previous two individual pushes could reenter through
        Session._rebuild_with_edits, which emits
        chain_changed synchronously, which _refresh_products handles by
        reseeding this whole panel (including composition_editor, via
        set_range_values()) from the session's live spec. Reading
        a lazy second value could therefore have been read after a reseed
        from the temporary half-state, resurrecting an on-disk high value.
        Capturing both values remains an extra guard, while the one atomic
        session mutation removes that transient state altogether."""
        if (self._loading or self._creating or self._current_name is None
                or self._is_acid_stock or self._has_evidence):
            # Issue #202: an evidence product's Low/High are derived and
            # locked; evidence.derive would refuse the pair and the failed
            # commit used to leave a no-op undo step behind.
            return
        low_values = self.composition_editor.low_values() or None
        high_values = self.composition_editor.high_values() or None
        self._committing = True
        try:
            self.session.push_product_field_edits(
                self._current_name,
                {"composition_low": low_values, "composition_high": high_values},
                f"edit {self._current_name} composition range")
        finally:
            self._committing = False

    def _commit_rate(self) -> None:
        """Issue #127: rate_mode is the explicit, persisted decision of
        which side is active -- not inferred from which of rate_value/
        rate_expression happens to be truthy. rate_expression is pushed
        whenever the expression editor holds real data, *regardless* of
        which mode is active, so a Computed expression built (or already
        saved) survives a save made while Fixed is active -- the user's
        original "prepare a value in the other mode before switching"
        intent from issue #126, now scoped to this one field.

        rate_value, by contrast, is only ever a real literal while Fixed is
        active: it's pushed from the spinner when Fixed is checked, and
        forced to None whenever Computed is checked, because the spinner is
        a read-only live preview in that state (_refresh_rate_preview), not
        something a user edited -- there is nothing meaningful to preserve.

        One atomic multi-field undo command either way, so Undo reverts a
        mode switch's fields together, same as before."""
        if self._loading or self._creating or self._current_name is None:
            return
        mode = "computed" if self.rate_computed_radio.isChecked() else "fixed"
        rate_expression = self.rate_expression_editor.values()
        if mode == "computed" and rate_expression is None:
            # Issue #121: switching to Computed with nothing built yet (or
            # cleared down to nothing) has no valid expression to commit --
            # pushing rate_mode="computed" here would still leave _load()
            # unable to show anything for it. Leave any prior commit alone;
            # the first real factor the user adds fires valuesChanged ->
            # _commit_rate() again with a genuine expression to push.
            return
        payload: dict[str, Any] = {
            "rate_mode": mode,
            "rate_value": self.rate_value_spin.value() if mode == "fixed" else None,
        }
        if rate_expression is not None:
            payload["rate_expression"] = rate_expression
        self._committing = True
        try:
            self.session.push_product_field_edits(
                self._current_name, payload, f"edit {self._current_name} rate")
        finally:
            self._committing = False
        self.rate_value_spin.setEnabled(mode == "fixed")
        self._refresh_rate_preview()

    def _refresh_rate_preview(self) -> None:
        """Issue #127: while Computed is active, rate_value_spin shows a
        live, read-only preview of what Computed currently evaluates to for
        the loaded recipe -- reusing the exact same number the Ingredients
        grid already displays for this product (ProductRow.rate in
        rows.py), not a re-implementation of expression evaluation here.
        No-op while Fixed is active, where the spinner is a genuine literal
        the user edits directly."""
        if not self.rate_computed_radio.isChecked() or self._current_name is None:
            return
        rates = (self.session.snapshot.result.rates
                if self.session.snapshot is not None else {})
        self.rate_value_spin.setValue(float(rates.get(self._current_name, 0.0)))


@panel(key="ingredient_editor", title="Edit Ingredient", order=12)
def build(session: Session) -> QWidget:
    return IngredientEditorPanel(session)
