"""
What "New ratio..." and "Edit ratio..." share: the ratio/nutrient-band
selector, the error line with OK/Cancel, and the write-then-reload step.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QHBoxLayout, QFormLayout,
    QLabel, QMessageBox, QRadioButton, QStackedWidget, QVBoxLayout, QWidget,
)

from fertz.ratio_blocks import RatioBlockError

from ..session import Session
from ..widgets import ComboBox


class RatioDialog(QDialog):
    """Base class. A subclass builds its layout around `_add_kind_selector`
    and `_add_error_and_buttons`, and defines `_accept`."""

    TITLE = ""      # used in the failure dialogs

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session

    def _add_kind_selector(self, layout: QVBoxLayout) -> None:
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

        nutrients = (list(self.session.formulation.nutrients)
                     if self.session.formulation is not None else [])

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

    def _add_error_and_buttons(self, layout: QVBoxLayout) -> None:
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
        raise NotImplementedError

    def _write_and_close(self, write: Callable[[], object]) -> None:
        """Run `write` (a fertz.ratio_blocks call, which does the
        validating), reload the recipe's catalog and close."""
        try:
            write()
        except RatioBlockError as exc:
            self.error_label.setText(str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, f"{self.TITLE} -- failed",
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
                self, f"{self.TITLE} -- reload failed",
                f"ratio_blocks.json was written, but reloading the recipe "
                f"failed:\n{exc}")
        self.accept()
