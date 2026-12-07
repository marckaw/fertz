"""The shared scoped-cell-flag editor."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QListWidget, QListWidgetItem, QPlainTextEdit, QVBoxLayout,
)

from . import flags
from .widgets import ComboBox

_SWATCH_SIZE = 14


def _swatch_icon(hex_color: str | None) -> QIcon:
    pixmap = QPixmap(_SWATCH_SIZE, _SWATCH_SIZE)
    pixmap.fill(Qt.transparent if hex_color is None else QColor(hex_color))
    return QIcon(pixmap)


class FlagDialog(QDialog):
    """Edit one exact scope of a logical cell annotation.

    The caller supplies the current effective flag and the exact global and
    recipe records.  Switching scope seeds from that scope (never from an
    effective fallback); layer mode starts from the winning layer group.
    """

    def __init__(self, parent=None, *, records: dict | None = None,
                 chain: list[str] | tuple[str, ...] = (),
                 regular_layers: list[str] | None = None,
                 solved_layers: list[str] | None = None,
                 chain_label: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Flag cell")
        self.cleared = False
        self._records = records or {}
        self._chain = list(chain)
        self._loading = False

        self.color_combo = ComboBox(self)
        self.color_combo.addItem(_swatch_icon(None), "(no colour)", None)
        for name, hex_color in flags.PALETTE.items():
            self.color_combo.addItem(
                _swatch_icon(hex_color), name.replace("_", " ").title(), name)
        self.comment_edit = QPlainTextEdit(self)
        self.comment_edit.setFixedHeight(80)

        self.scope_combo = ComboBox(self)
        if self._chain:
            text = f"This recipe ({chain_label})" if chain_label else "This recipe"
            self.scope_combo.addItem(text, "recipe")
        self.scope_combo.addItem("Layers", "layers")
        self.scope_combo.addItem("Everywhere", "everywhere")

        self.layer_box = QGroupBox("Layers", self)
        layer_layout = QVBoxLayout(self.layer_box)
        self.layer_list = QListWidget(self.layer_box)
        layer_layout.addWidget(self.layer_list)
        self.linked_check = QCheckBox("Keep selected layers linked", self.layer_box)
        self.linked_check.setChecked(True)
        self.detach_check = QCheckBox("Detach selected members from this linked group", self.layer_box)
        self._detach_available = False
        self.detach_check.setVisible(False)
        layer_layout.addWidget(self.linked_check)
        layer_layout.addWidget(self.detach_check)
        self._add_layers(regular_layers or [], solved_layers or [])

        form = QFormLayout()
        form.addRow("Colour:", self.color_combo)
        form.addRow("Comment:", self.comment_edit)
        form.addRow("Applies to:", self.scope_combo)
        form.addRow(self.layer_box)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        self.clear_button = buttons.addButton("Clear flag", QDialogButtonBox.DestructiveRole)
        self.clear_button.clicked.connect(self._on_clear)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)
        self.scope_combo.currentIndexChanged.connect(self._scope_changed)
        self.layer_list.itemChanged.connect(self._layers_changed)

        resolved = self._records.get("resolved")
        initial = (resolved.target.kind if resolved is not None
                   else "recipe" if self._chain else "everywhere")
        found = self.scope_combo.findData(initial)
        self.scope_combo.setCurrentIndex(found if found >= 0 else self.scope_combo.findData("everywhere"))
        if resolved is not None and resolved.target.kind == "layers":
            self._select_layers(resolved.target.layers)
            self.linked_check.setChecked(resolved.target.linked)
            self._set_detach_available(
                resolved.target.linked and len(resolved.target.layers) > 1)
        self._scope_changed()

    def _add_layers(self, regular: list[str], solved: list[str]) -> None:
        active = list(dict.fromkeys(self._chain))
        remaining_regular = [name for name in regular if name not in active]
        remaining_solved = [name for name in solved if name not in active]
        for heading, names in (("Active chain", active), ("Other layers", remaining_regular),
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

    def _select_layers(self, names) -> None:
        selected = set(names)
        for index in range(self.layer_list.count()):
            item = self.layer_list.item(index)
            if item.data(Qt.UserRole):
                item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in selected else Qt.Unchecked)

    def _load_flag(self, entry: dict | None) -> None:
        self._loading = True
        try:
            entry = entry or {}
            index = self.color_combo.findData(entry.get("color"))
            self.color_combo.setCurrentIndex(index if index >= 0 else 0)
            self.comment_edit.setPlainText(entry.get("comment", ""))
            self.clear_button.setEnabled(bool(entry))
        finally:
            self._loading = False

    def _scope_changed(self, *_args) -> None:
        layers = self.scope_kind() == "layers"
        self.layer_box.setVisible(layers)
        if self._loading:
            return
        if layers:
            entry = self._layer_entry()
        else:
            entry = self._records.get(self.scope_kind())
        self._load_flag(entry)

    def _layer_entry(self) -> dict | None:
        wanted = set(self.layer_names())
        for group in self._records.get("layers", []):
            if set(group.get("layers", ())) == wanted:
                members = group.get("layers", ())
                self.linked_check.setChecked(len(members) > 1)
                self._set_detach_available(len(members) > 1)
                return group.get("flag")
        self._set_detach_available(False)
        return None

    def _set_detach_available(self, available: bool) -> None:
        """Record whether the detach option applies as a plain attribute, as
        well as showing/hiding the checkbox: detach_selected() is read after
        exec() returns, when isVisible() on a child is always False."""
        self._detach_available = available
        self.detach_check.setVisible(available)

    def _layers_changed(self, *_args) -> None:
        if not self._loading and self.scope_kind() == "layers":
            self._load_flag(self._layer_entry())

    def _accept_if_valid(self) -> None:
        if self.scope_kind() == "layers" and not self.layer_names():
            self.layer_box.setTitle("Layers — select at least one")
            return
        self.accept()

    def _on_clear(self) -> None:
        self.cleared = True
        self.accept()

    def scope_kind(self) -> str:
        return self.scope_combo.currentData()

    def layer_names(self) -> list[str]:
        return [self.layer_list.item(i).data(Qt.UserRole)
                for i in range(self.layer_list.count())
                if self.layer_list.item(i).data(Qt.UserRole)
                and self.layer_list.item(i).checkState() == Qt.Checked]

    def target(self, chain_key: str) -> flags.FlagTarget:
        kind = self.scope_kind()
        if kind == "everywhere":
            return flags.FlagTarget.everywhere()
        if kind == "recipe":
            return flags.FlagTarget.recipe_chain(chain_key)
        return flags.FlagTarget.layer_group(self.layer_names(), linked=self.linked_check.isChecked())

    def color_name(self) -> str | None:
        return self.color_combo.currentData()

    def comment_text(self) -> str:
        return self.comment_edit.toPlainText().strip()

    def detach_selected(self) -> bool:
        return self._detach_available and self.detach_check.isChecked()
