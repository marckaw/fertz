"""
The Notes tab -- issue #87.

A recipe has no single file to attach a note to (it's a chain of
override-layer names, and the override-layer JSON is parameter data that
ParameterSet loads back as formulation input -- free text must never go
through that path). This reuses `flags.py`'s scoped-cell-annotation system
instead: "presentation metadata, never formulation input" already covers
exactly this case, and its FlagTarget scopes (everywhere / this exact
recipe chain / one or more specific layers) are exactly the choice the user
asked for when a note should survive a chain gaining a `-SOLVED` residual
versus when it shouldn't.

There is exactly one note per scope choice, not one per grid cell, so this
uses a single fixed CellKey rather than one keyed per row/column like every
other bucket.

Unlike `flag_dialog.FlagDialog` (a modal committed by clicking OK), this
tab is always visible, so it autosaves on an idle debounce instead -- see
`_on_text_changed`/`_flush` for why immediate per-keystroke saves are
avoided (`store.save_json` backs up the file on every write).
"""

from __future__ import annotations

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QGroupBox, QHBoxLayout, QListWidget, QListWidgetItem,
    QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from .. import flags
from ..layers import discover_layers
from ..registry import panel
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..widgets import ComboBox

class _AutosaveTextEdit(QPlainTextEdit):
    """A QPlainTextEdit that flushes a pending edit when it loses focus."""

    def __init__(self, on_focus_out, parent=None) -> None:
        super().__init__(parent)
        self._on_focus_out = on_focus_out

    def focusOutEvent(self, event) -> None:
        self._on_focus_out()
        super().focusOutEvent(event)


class _NotesPanel(QWidget):
    """Stateful Notes tab with one explicit owner for its pending target.

    The target always names the entry currently shown in ``text_edit``.
    Scope controls update before their signals fire, so saving from their
    handlers must use this stored target rather than re-read the widgets.
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session
        self._loading = False
        self._records: dict = {}
        self._chain = tuple(session.chain)
        self._target: flags.FlagTarget | None = None
        self._loaded_text = ""

        layout = QVBoxLayout(self)
        self.scope_combo = ComboBox(self)
        layout.addWidget(self.scope_combo)

        self.layer_box = QGroupBox("Layers", self)
        layer_layout = QVBoxLayout(self.layer_box)
        self.layer_list = QListWidget(self.layer_box)
        layer_layout.addWidget(self.layer_list)
        self.linked_check = QCheckBox("Keep selected layers linked", self.layer_box)
        self.linked_check.setChecked(True)
        layer_layout.addWidget(self.linked_check)
        layout.addWidget(self.layer_box)

        self.text_edit = _AutosaveTextEdit(self._on_focus_out, self)
        self.text_edit.setPlaceholderText("Notes for this scope...")
        layout.addWidget(self.text_edit, stretch=1)

        buttons = QHBoxLayout()
        self.clear_button = QPushButton("Clear note", self)
        buttons.addStretch(1)
        buttons.addWidget(self.clear_button)
        layout.addLayout(buttons)

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(800)

        self.scope_combo.currentIndexChanged.connect(self._on_scope_index_changed)
        self.layer_list.itemChanged.connect(self._layers_changed)
        self.text_edit.textChanged.connect(self._on_text_changed)
        self.save_timer.timeout.connect(self._flush)
        self.clear_button.clicked.connect(self._on_clear_clicked)

        self._records = session.flag_records("notes", "recipe")
        self._populate_scope_combo()
        self._pick_initial_scope()
        bind_tab_refresh(self, session, rebuild=self._rebuild,
                         annotations=self._on_annotations)

    def _on_focus_out(self) -> None:
        self._flush()

    def _add_layers(self, regular: list[str], solved: list[str]) -> None:
        self.layer_list.clear()
        active = list(dict.fromkeys(self._chain))
        remaining_regular = [name for name in regular if name not in active]
        remaining_solved = [name for name in solved if name not in active]
        for heading, names in (("Active chain", active),
                               ("Other layers", remaining_regular),
                               ("Solved layers", remaining_solved)):
            if not names:
                continue
            heading_item = QListWidgetItem(heading)
            heading_item.setFlags(Qt.NoItemFlags)
            self.layer_list.addItem(heading_item)
            for name in names:
                item = QListWidgetItem(name)
                item.setData(Qt.UserRole, name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                self.layer_list.addItem(item)

    def _layer_names(self) -> list[str]:
        return [self.layer_list.item(i).data(Qt.UserRole)
                for i in range(self.layer_list.count())
                if self.layer_list.item(i).data(Qt.UserRole)
                and self.layer_list.item(i).checkState() == Qt.Checked]

    def _select_layers(self, names) -> None:
        selected = set(names)
        for i in range(self.layer_list.count()):
            item = self.layer_list.item(i)
            if item.data(Qt.UserRole):
                item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in selected
                                   else Qt.Unchecked)

    def _layer_entry(self) -> dict | None:
        wanted = set(self._layer_names())
        for group in self._records.get("layers", []):
            if set(group.get("layers", ())) == wanted:
                self.linked_check.setChecked(len(group.get("layers", ())) > 1)
                return group.get("flag")
        return None

    def _entry_and_target_for_scope(
            self, kind: str) -> tuple[dict | None, flags.FlagTarget | None]:
        if kind == "everywhere":
            return self._records.get("everywhere"), flags.FlagTarget.everywhere()
        if kind == "recipe":
            return (self._records.get("recipe"),
                    flags.FlagTarget.recipe_chain("+".join(self._chain)))
        layers = self._layer_names()
        if not layers:
            return None, None
        return (self._layer_entry(), flags.FlagTarget.layer_group(
            layers, linked=self.linked_check.isChecked()))

    def _load_entry(self, entry: dict | None,
                    target: flags.FlagTarget | None) -> None:
        self._loading = True
        try:
            self.text_edit.setPlainText(entry.get("comment", "") if entry else "")
            self.clear_button.setEnabled(bool(entry))
        finally:
            self._loading = False
        self._target = target
        # What the editor holds right now is, by definition, what is on
        # disk for this target; _flush only writes when the text differs.
        self._loaded_text = self.text_edit.toPlainText()

    def _flush(self) -> None:
        if self._loading:
            return
        self.save_timer.stop()
        target = self._target
        if target is None or (target.kind == "layers" and not target.layers):
            return
        text = self.text_edit.toPlainText()
        if text == self._loaded_text:
            # Untouched editor: never write or clear. An empty editor shown
            # for a freshly ticked layer set must not clear_scoped_flag(
            # whole_group=True) -- that deleted the linked group's real
            # note when the layer boxes changed.
            return
        self._loaded_text = text
        if not text.strip():
            self._session.clear_scoped_flag(
                "notes", "recipe", None, target, whole_group=True)
        else:
            self._session.set_scoped_flag(
                "notes", "recipe", None, target, comment=text)
        self._records = self._session.flag_records("notes", "recipe")
        self.clear_button.setEnabled(bool(text.strip()))

    def _populate_scope_combo(self) -> None:
        self._loading = True
        try:
            self.scope_combo.clear()
            if self._chain:
                self.scope_combo.addItem(
                    f"This recipe ({self._session.describe_chain()})", "recipe")
            self.scope_combo.addItem("Layers", "layers")
            self.scope_combo.addItem("Everywhere", "everywhere")
            regular, solved = discover_layers(self._session.data_dir)
            self._add_layers(regular, solved)
        finally:
            self._loading = False

    def _pick_initial_scope(self) -> None:
        resolved = self._records.get("resolved")
        initial = (resolved.target.kind if resolved is not None
                   else "recipe" if self._chain else "everywhere")
        found = self.scope_combo.findData(initial)
        self._loading = True
        try:
            self.scope_combo.setCurrentIndex(
                found if found >= 0 else self.scope_combo.findData("everywhere"))
            if resolved is not None and resolved.target.kind == "layers":
                self._select_layers(resolved.target.layers)
                self.linked_check.setChecked(resolved.target.linked)
        finally:
            self._loading = False
        self._scope_changed()

    def _scope_changed(self, *_args) -> None:
        is_layers = self.scope_combo.currentData() == "layers"
        self.layer_box.setVisible(is_layers)
        if self._loading:
            return
        entry, target = self._entry_and_target_for_scope(
            self.scope_combo.currentData())
        self._load_entry(entry, target)

    def _layers_changed(self, *_args) -> None:
        if not self._loading and self.scope_combo.currentData() == "layers":
            self._flush()
            entry, target = self._entry_and_target_for_scope("layers")
            self._load_entry(entry, target)

    def _on_scope_index_changed(self, *_args) -> None:
        if self._loading:
            self._scope_changed()
            return
        self._flush()
        self._scope_changed()

    def _on_text_changed(self) -> None:
        if not self._loading:
            self.save_timer.start()

    def _on_clear_clicked(self) -> None:
        self.save_timer.stop()
        target = self._target
        if target is not None:
            self._session.clear_scoped_flag(
                "notes", "recipe", None, target, whole_group=True)
            self._records = self._session.flag_records("notes", "recipe")
        self._load_entry(None, target)

    def _rebuild(self) -> None:
        self._flush()
        self._chain = tuple(self._session.chain)
        self._records = self._session.flag_records("notes", "recipe")
        self._populate_scope_combo()
        self._pick_initial_scope()

    def _on_annotations(self) -> None:
        self._records = self._session.flag_records("notes", "recipe")
        if self._loading or self.text_edit.hasFocus():
            return
        entry, target = self._entry_and_target_for_scope(
            self.scope_combo.currentData())
        self._load_entry(entry, target)


@panel(key="notes", title="Notes", order=85)
def build(session: Session) -> QWidget:
    return _NotesPanel(session)
