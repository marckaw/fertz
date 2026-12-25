"""The checkable layer list the flag dialog and the Notes tab share."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QGroupBox, QListWidget, QListWidgetItem, QVBoxLayout,
)


class LayerPicker(QGroupBox):
    """Layers under "Active chain" / "Other layers" / "Solved layers"
    headings, with the "Keep selected layers linked" box below the list."""

    def __init__(self, parent=None) -> None:
        super().__init__("Layers", parent)
        layout = QVBoxLayout(self)
        self.layer_list = QListWidget(self)
        layout.addWidget(self.layer_list)
        self.linked_check = QCheckBox("Keep selected layers linked", self)
        self.linked_check.setChecked(True)
        layout.addWidget(self.linked_check)

    def set_layers(self, chain, regular: list[str], solved: list[str]) -> None:
        """Refill the list, everything unchecked; `chain` layers come first
        and are not repeated under the other headings."""
        self.layer_list.clear()
        active = list(dict.fromkeys(chain))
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

    def layer_names(self) -> list[str]:
        """The checked layers, in list order."""
        items = (self.layer_list.item(i) for i in range(self.layer_list.count()))
        return [item.data(Qt.UserRole) for item in items
                if item.data(Qt.UserRole) and item.checkState() == Qt.Checked]

    def select_layers(self, names) -> None:
        """Check exactly `names`."""
        selected = set(names)
        for index in range(self.layer_list.count()):
            item = self.layer_list.item(index)
            if item.data(Qt.UserRole):
                item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in selected
                                   else Qt.Unchecked)
