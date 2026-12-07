"""
Edit-existing-ratio-block definition (issue #100). "Edit ratio..." on the
Ratios tab's context menu, alongside M17.5's "New ratio..." -- the gap
that issue flags: no way to change a block's own numerator/denominator
(or bare-nutrient) definition short of deleting it and recreating it via
"New ratio...", which loses the block's `row` provenance and any live-
resolved `*_name` band/weight links.

Deliberately narrower than NewRatioDialog: only kind + numerator/
denominator/nutrient are editable here. Label stays fixed (it's the flag-
annotation scope key -- see fertz_gui/panels/ratios.py/rows.py's
`("ratios", row.label, spec.key)`, so renaming would silently orphan
existing flags), and min/ideal/max/the two weights are already the
in-grid-editable territory of the Parameters tab for every block that
carries a `*_name` (all 17 shipped blocks do).

Never re-derives validation: every check happens inside
fertz.ratio_blocks.edit_ratio_block, the same function edit_ratio_block.py
(the CLI) calls -- this dialog is a thin Qt form around it, mirroring
new_ratio.py's relationship to add_ratio_block.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QRadioButton, QStackedWidget, QVBoxLayout, QWidget,
)

from fertz.ratio_blocks import RatioBlockError, edit_ratio_block

from ..session import Session
from ..widgets import ComboBox

_NAME_FIELDS = ("min_name", "max_name", "ideal_name",
                "range_weight_name", "ideal_weight_name")


class EditRatioDialog(QDialog):
    def __init__(self, session: Session, block: dict,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.block = block
        label = block["label"]
        self.setWindowTitle(f"Edit ratio -- {label}")

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Label", QLabel(label))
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

        nutrients = list(session.formulation.nutrients)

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

        # Pre-fill from the block being edited.
        if block.get("kind") == "nutrient":
            self.nutrient_radio.setChecked(True)
            self.kind_stack.setCurrentIndex(1)
            nutrient = block.get("nutrient")
            if nutrient:
                self.nutrient_combo.setCurrentText(nutrient)
        else:
            self.ratio_radio.setChecked(True)
            self.kind_stack.setCurrentIndex(0)
            numerator = block.get("numerator")
            denominator = block.get("denominator")
            if numerator:
                self.numerator_combo.setCurrentText(numerator)
            if denominator:
                self.denominator_combo.setCurrentText(denominator)

        note = ("Only the block's definition (kind + numerator/"
               "denominator/nutrient) is editable here. Min/ideal/max and "
               "the two weights are edited in-grid on the Parameters tab.")
        layout.addWidget(_wrapped_label(note))

        if any(block.get(name) for name in _NAME_FIELDS):
            warning = QLabel(
                "⚠ This block has live-resolved band/weight links "
                "(e.g. min_name/max_name) that stay attached to whatever "
                "you change the definition to -- they are not cleared or "
                "re-derived automatically.")
            warning.setStyleSheet("color: #b07d00;")
            warning.setWordWrap(True)
            layout.addWidget(warning)

        self.error_label = QLabel()
        self.error_label.setStyleSheet("color: #b03030;")
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _accept(self) -> None:
        try:
            edit_ratio_block(
                self.session.data_dir,
                label=self.block["label"],
                numerator=(self.numerator_combo.currentText()
                          if self.ratio_radio.isChecked() else None),
                denominator=(self.denominator_combo.currentText()
                            if self.ratio_radio.isChecked() else None),
                nutrient=(self.nutrient_combo.currentText()
                         if self.nutrient_radio.isChecked() else None))
        except RatioBlockError as exc:
            self.error_label.setText(str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, "Edit ratio -- failed",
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
                self, "Edit ratio -- reload failed",
                f"ratio_blocks.json was written, but reloading the recipe "
                f"failed:\n{exc}")
        self.accept()


def _wrapped_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label
