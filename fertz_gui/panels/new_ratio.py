"""
New-ratio-block creation (M17.5). "New ratio..." on the Ratios tab's
context menu -- the tooling gap that milestone flags: adding a new
data/ratio_blocks.json entry was hand-edit-JSON-only before this.

Never re-derives validation: every check happens inside
fertz.ratio_blocks.add_ratio_block, the same function add_ratio_block.py
(the CLI) calls -- this dialog is a thin Qt form around it, mirroring how
Ingredient creation is a mode of the shared Edit Ingredient panel; both it
and this form use direct fertz.store
calls. The one exception is the label-uniqueness check surfaced live as
you type, purely for responsive UI feedback (add_ratio_block() enforces
the same thing authoritatively at Accept; this isn't a second
implementation of that rule, just the same simple membership test run
early against data already in memory).

A new block needs no data/scalars.json entry -- range_weight/ideal_weight
are plain numeric literals on the block itself (see
fertz.ratio_blocks.add_ratio_block's docstring). Both default to zero
here too: a brand-new block starts completely inert, the same "zero
weight means not scored" convention every other weighted term follows.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QRadioButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from fertz.ratio_blocks import RatioBlockError, add_ratio_block

from ..session import Session
from ..widgets import ComboBox


def _parse_optional_float(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


class NewRatioDialog(QDialog):
    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("New ratio")

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.label_edit = QLineEdit()
        self.label_edit.textChanged.connect(self._validate)
        form.addRow("Label", self.label_edit)

        layout.addLayout(form)

        kind_row = QHBoxLayout()
        self.ratio_radio = QRadioButton("Ratio (numerator:denominator)")
        self.nutrient_radio = QRadioButton("Nutrient band")
        kind_group = QButtonGroup(self)
        kind_group.addButton(self.ratio_radio)
        kind_group.addButton(self.nutrient_radio)
        kind_row.addWidget(self.ratio_radio)
        kind_row.addWidget(self.nutrient_radio)
        kind_row.addStretch()
        layout.addLayout(kind_row)

        nutrients = (list(session.formulation.nutrients)
                     if session.formulation is not None else [])

        ratio_form = QFormLayout()
        self.numerator_combo = ComboBox()
        self.numerator_combo.addItems(nutrients)
        self.denominator_combo = ComboBox()
        self.denominator_combo.addItems(nutrients)
        ratio_form.addRow("Numerator", self.numerator_combo)
        ratio_form.addRow("Denominator", self.denominator_combo)
        ratio_container = QWidget()
        ratio_container.setLayout(ratio_form)

        nutrient_form = QFormLayout()
        self.nutrient_combo = ComboBox()
        self.nutrient_combo.addItems(nutrients)
        nutrient_form.addRow("Nutrient", self.nutrient_combo)
        nutrient_container = QWidget()
        nutrient_container.setLayout(nutrient_form)

        self.kind_stack = QStackedWidget()
        self.kind_stack.addWidget(ratio_container)
        self.kind_stack.addWidget(nutrient_container)
        layout.addWidget(self.kind_stack)
        self.ratio_radio.toggled.connect(
            lambda checked: self.kind_stack.setCurrentIndex(0 if checked else 1))
        self.ratio_radio.setChecked(True)

        band_form = QFormLayout()
        self.min_edit = QLineEdit()
        self.min_edit.setPlaceholderText("(no floor)")
        band_form.addRow("Min", self.min_edit)
        self.ideal_edit = QLineEdit()
        self.ideal_edit.setPlaceholderText("(no ideal)")
        band_form.addRow("Ideal", self.ideal_edit)
        self.max_edit = QLineEdit()
        self.max_edit.setPlaceholderText("(no ceiling)")
        band_form.addRow("Max", self.max_edit)
        layout.addLayout(band_form)

        weight_form = QFormLayout()
        self.range_weight_spin = QDoubleSpinBox()
        self.range_weight_spin.setDecimals(6)
        self.range_weight_spin.setRange(0.0, 1_000_000.0)
        weight_form.addRow("Range weight", self.range_weight_spin)
        self.ideal_weight_spin = QDoubleSpinBox()
        self.ideal_weight_spin.setDecimals(6)
        self.ideal_weight_spin.setRange(0.0, 1_000_000.0)
        weight_form.addRow("Ideal weight", self.ideal_weight_spin)
        layout.addLayout(weight_form)

        layout.addWidget(QLabel(
            "Both weights start at zero -- inert until you raise one, the "
            "same convention every other weighted term follows. Worst-of-"
            "nine (range) is scored across all 9 water combinations; ideal "
            "is checked on average water only."))

        self.error_label = QLabel()
        self.error_label.setStyleSheet("color: #b03030;")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self._validate()

    def _error(self) -> str | None:
        label = self.label_edit.text().strip()
        if not label:
            return "Label is required."
        formulation = self.session.formulation
        existing = ({b["label"] for b in formulation.ratio_blocks}
                    if formulation is not None else set())
        if label in existing:
            return f"A ratio_blocks entry labeled {label!r} already exists."
        for text, field in ((self.min_edit.text(), "Min"),
                            (self.ideal_edit.text(), "Ideal"),
                            (self.max_edit.text(), "Max")):
            try:
                _parse_optional_float(text)
            except ValueError:
                return f"{field} must be blank or a number."
        return None

    def _validate(self) -> None:
        error = self._error()
        self.error_label.setText(error or "")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(error is None)

    def _accept(self) -> None:
        error = self._error()
        if error:
            self.error_label.setText(error)
            return

        try:
            add_ratio_block(
                self.session.data_dir,
                label=self.label_edit.text().strip(),
                numerator=(self.numerator_combo.currentText()
                          if self.ratio_radio.isChecked() else None),
                denominator=(self.denominator_combo.currentText()
                            if self.ratio_radio.isChecked() else None),
                nutrient=(self.nutrient_combo.currentText()
                         if self.nutrient_radio.isChecked() else None),
                minimum=_parse_optional_float(self.min_edit.text()),
                maximum=_parse_optional_float(self.max_edit.text()),
                ideal=_parse_optional_float(self.ideal_edit.text()),
                range_weight=self.range_weight_spin.value(),
                ideal_weight=self.ideal_weight_spin.value())
        except RatioBlockError as exc:
            self.error_label.setText(str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, "New ratio -- failed",
                                  f"Could not write ratio_blocks.json:\n{exc}")
            return

        # refresh_catalog, not load(): the file is already written, and
        # load() would also discard every pending parameter edit and the
        # undo history. A failed reload is reported, not allowed to escape
        # the slot.
        try:
            self.session.refresh_catalog()
        except Exception as exc:
            QMessageBox.critical(
                self, "New ratio -- reload failed",
                f"ratio_blocks.json was written, but reloading the recipe "
                f"failed:\n{exc}")
        self.accept()
