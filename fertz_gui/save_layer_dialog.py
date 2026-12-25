"""The "Save as layer..." dialog -- pick which pending parameter edits land
in a named data/overrides/<name>.json.

Replaces what used to be a QInputDialog.getItem (layer name) followed by a
QMessageBox.question (merge vs. replace): one dialog is the only shape that
can know the typed layer name *while* the checkbox list is on screen, which
is what lets it warn live about the -SOLVED expansion below. Follows
flag_dialog.FlagDialog's checkable-QListWidget idiom (Qt.UserRole-carried
names, a bulk setCheckState helper for its "select all" role) rather than
inventing a second one.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QRadioButton, QVBoxLayout,
)

from fertz.recipes import solved_result_overrides
from .rows import format_parameter_value
from .session import Session
from .views import finalize_scrollable_dialog, wrap_scrollable
from .widgets import ComboBox


class SaveLayerDialog(QDialog):
    """Pick a destination layer, which of session.edits to write into it,
    and merge-vs-replace -- everything _save_as_layer used to gather across
    three separate dialogs.

    The checkbox list only ever scopes session.edits. A -SOLVED destination
    additionally always carries the loaded formulation's full solved-result
    payload (proportions, buffer total, benchmarks) -- see
    fertz.recipes.solved_result_overrides's own docstring for why that must
    stay unconditional -- so this dialog surfaces that as a fact (with a
    live count) rather than offering it as something to opt in or out of.
    """

    def __init__(self, session: Session, *, regular_layers: list[str],
                 solved_layers: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save as layer")
        self._session = session
        self._existing_names = sorted(set(regular_layers) | set(solved_layers))
        self._file_exists = False
        """Tracks whether the typed name's file exists on disk, refreshed by
        _refresh() alongside merge_box's visibility. merge() reads this
        rather than merge_box.isVisible(): QDialog.accept() hides the dialog
        before a caller reading merge() after exec() returns ever gets to
        it, and an already-hidden widget's isVisible() is unconditionally
        False regardless of what it showed while the dialog was up."""

        inner, outer = wrap_scrollable(self)

        name_box = QGroupBox("Layer name")
        name_layout = QVBoxLayout(name_box)
        self.name_combo = ComboBox(self)
        self.name_combo.setEditable(True)
        self.name_combo.addItems(self._existing_names)
        self.name_combo.setCurrentIndex(0 if self._existing_names else -1)
        if not self._existing_names:
            self.name_combo.setCurrentText("")
        name_layout.addWidget(self.name_combo)
        name_hint = QLabel("overrides/<name>.json in the data folder -- pick an existing "
                            "one to update it, or type a new name.")
        name_hint.setWordWrap(True)
        name_layout.addWidget(name_hint)
        inner.addWidget(name_box)

        edits_box = QGroupBox("Edits to save")
        edits_layout = QVBoxLayout(edits_box)
        self.edit_list = QListWidget(self)
        for name in sorted(session.edits):
            old = format_parameter_value(
                session._baseline_parameters.get(name))
            new = format_parameter_value(session.edits[name])
            item = QListWidgetItem(f"{name}   {old} -> {new}")
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.edit_list.addItem(item)
        edits_layout.addWidget(self.edit_list)

        select_row = QHBoxLayout()
        select_all = QPushButton("Select all", self)
        select_all.setFlat(True)
        select_all.clicked.connect(lambda: self._set_all_checked(Qt.Checked))
        deselect_all = QPushButton("Deselect all", self)
        deselect_all.setFlat(True)
        deselect_all.clicked.connect(lambda: self._set_all_checked(Qt.Unchecked))
        select_row.addWidget(select_all)
        select_row.addWidget(deselect_all)
        select_row.addStretch(1)
        edits_layout.addLayout(select_row)
        inner.addWidget(edits_box)

        self.solved_note = QLabel(self)
        self.solved_note.setWordWrap(True)
        self.solved_note.setVisible(False)
        inner.addWidget(self.solved_note)

        self.merge_box = QGroupBox("This layer already exists", self)
        merge_layout = QVBoxLayout(self.merge_box)
        self.merge_radio = QRadioButton(
            "Merge these edits into it (keep everything else it already has)",
            self.merge_box)
        self.replace_radio = QRadioButton(
            "Replace it outright with only these edits", self.merge_box)
        self.merge_radio.setChecked(True)
        merge_layout.addWidget(self.merge_radio)
        merge_layout.addWidget(self.replace_radio)
        self.merge_box.setVisible(False)
        inner.addWidget(self.merge_box)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.button(QDialogButtonBox.Ok).setText("Save")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)

        self.name_combo.currentTextChanged.connect(self._refresh)
        self.edit_list.itemChanged.connect(self._refresh)
        self._refresh()

        finalize_scrollable_dialog(self)

    # -- bulk check helpers -------------------------------------------------

    def _set_all_checked(self, state) -> None:
        for index in range(self.edit_list.count()):
            self.edit_list.item(index).setCheckState(state)

    # -- live state -----------------------------------------------------

    def _refresh(self, *_args) -> None:
        name = self.layer_name()
        is_solved = name.endswith("-SOLVED")
        if is_solved:
            session = self._session
            if session.formulation is not None and session.snapshot is not None:
                count = len(solved_result_overrides(
                    session.formulation, session.snapshot.result))
                self.solved_note.setText(
                    f"'{name}' is a -SOLVED residual: {count} solved "
                    "proportion(s)/benchmark(s) from the current result are "
                    "always written too, whatever is checked above.")
            else:
                self.solved_note.setText(
                    f"'{name}' is a -SOLVED residual, but there is no "
                    "current solve result to draw proportions/benchmarks "
                    "from -- only the checked edit(s) above will be "
                    "written.")
        self.solved_note.setVisible(is_solved)

        name_error = self.name_error(name)
        self._file_exists = (name_error is None
                             and self._layer_path(name).exists())
        self.merge_box.setVisible(self._file_exists)

        ok_button = self.buttons.button(QDialogButtonBox.Ok)
        ok_button.setEnabled(name_error is None and bool(self.selected_names()))
        ok_button.setToolTip(name_error or "")

    @staticmethod
    def name_error(name: str) -> str | None:
        """Why `name` can't be a layer file name, or None. The name becomes
        data/overrides/<name>.json, so it must stay inside that directory."""
        if not name:
            return "Enter a layer name."
        if "/" in name or "\\" in name or ".." in name:
            return "A layer name may not contain '/', '\\' or '..'."
        return None

    def _layer_path(self, name: str) -> Path:
        return Path(self._session.data_dir) / "overrides" / f"{name}.json"

    # -- accessors --------------------------------------------------------

    def layer_name(self) -> str:
        return self.name_combo.currentText().strip()

    def selected_names(self) -> list[str]:
        return [self.edit_list.item(i).data(Qt.UserRole)
                for i in range(self.edit_list.count())
                if self.edit_list.item(i).checkState() == Qt.Checked]

    def merge(self) -> bool:
        """True (the default, matching write_override_layer's own default)
        whenever the target file doesn't exist yet -- the merge/replace
        choice only has a decision to make once there's something on disk
        to merge into or replace. Reads _file_exists, not merge_box's own
        visibility -- see that attribute's docstring for why."""
        return not self._file_exists or self.merge_radio.isChecked()
