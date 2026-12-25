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

from PySide6.QtWidgets import QFormLayout, QLabel, QVBoxLayout, QWidget

from fertz.ratio_blocks import edit_ratio_block

from ..session import Session
from ..widgets import ComboBox
from .ratio_dialog import RatioDialog

_NAME_FIELDS = ("min_name", "max_name", "ideal_name",
                "range_weight_name", "ideal_weight_name")


class EditRatioDialog(RatioDialog):
    TITLE = "Edit ratio"

    def __init__(self, session: Session, block: dict,
                 parent: QWidget | None = None) -> None:
        super().__init__(session, parent)
        self.block = block
        label = block["label"]
        self.setWindowTitle(f"Edit ratio -- {label}")

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Label", QLabel(label))
        layout.addLayout(form)

        self._add_kind_selector(layout)

        # Pre-fill from the block being edited.
        if block.get("kind") == "nutrient":
            self.nutrient_radio.setChecked(True)
            nutrient = block.get("nutrient")
            if nutrient:
                self.nutrient_combo.setCurrentText(nutrient)
        else:
            _select_operand(self.numerator_combo, block.get("numerator"))
            _select_operand(self.denominator_combo, block.get("denominator"))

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

        self._add_error_and_buttons(layout)

    def _accept(self) -> None:
        self._write_and_close(lambda: edit_ratio_block(
            self.session.data_dir,
            label=self.block["label"],
            numerator=(_operand(self.numerator_combo)
                      if self.ratio_radio.isChecked() else None),
            denominator=(_operand(self.denominator_combo)
                        if self.ratio_radio.isChecked() else None),
            nutrient=(self.nutrient_combo.currentText()
                     if self.nutrient_radio.isChecked() else None)))


def _select_operand(combo: ComboBox, operand: list[str] | str | None) -> None:
    """Show a block's operand. Operands are stored as nutrient lists; a sum
    gets its own entry ("NH4+Urea") carrying the list, so saving without
    touching the combo keeps every member."""
    if isinstance(operand, str):
        operand = [operand]
    if not operand:
        return
    if len(operand) == 1:
        combo.setCurrentText(operand[0])
        return
    combo.addItem("+".join(operand), list(operand))
    combo.setCurrentIndex(combo.count() - 1)


def _operand(combo: ComboBox) -> list[str] | str:
    return combo.currentData() or combo.currentText()


def _wrapped_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label
