"""
Undoable parameter and ingredient-field edits.

Six `QUndoCommand`s, all thin wrappers around `Session`'s own mutation
methods -- the command classes exist only to give the undo stack something
to replay in each direction; they hold no edit logic of their own.
`Session.push_edit`/`push_clear_edit` (parameters) and
`push_product_field_edit`/`push_clear_product_field_edit` (ingredient
spec fields -- purity, push, bounce, minimize, composition, ...) are what
callers (a cell's delegate commit, a panel's right-click menu, the
ingredient editor dialog) actually call; this module is not imported
directly outside `session.py`. `ApplyResultCommand` (M7.2) is pushed
straight by `Session.apply_result_as_edits`, not via a `push_*` wrapper --
see that method's docstring for why it swaps the whole edits dict in one
command rather than looping the others.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QUndoCommand


class EditParameterCommand(QUndoCommand):
    """Set one parameter to `new`; undo restores `old`. `old`/`new` are
    whatever value the parameter held/will hold -- session.edit_parameter
    handles deciding whether that's a "real" edit or a round trip back to
    baseline (which clears the entry rather than storing a no-op edit)."""

    def __init__(self, session, name: str, old: Any, new: Any) -> None:
        super().__init__(f"edit {name}")
        self.session = session
        self.name = name
        self.old = old
        self.new = new

    def redo(self) -> None:
        self.session.edit_parameter(self.name, self.new)

    def undo(self) -> None:
        self.session.edit_parameter(self.name, self.old)


class ClearEditCommand(QUndoCommand):
    """Remove one pending edit outright -- "restore derivation" for an
    overridden derived parameter, or a plain "revert this cell" for any
    other. Deliberately not routed through edit_parameter's baseline
    comparison: a derived parameter's *baseline* snapshot value (captured
    once at chain load) can go stale if some other edit it depends on
    changes later, so restoring "back to that old number" would be wrong --
    the correct restore is deleting the override so the chain re-derives it
    fresh under whatever the current state actually is."""

    def __init__(self, session, name: str, old_edit_value: Any) -> None:
        super().__init__(f"restore {name}")
        self.session = session
        self.name = name
        self.old_edit_value = old_edit_value

    def redo(self) -> None:
        self.session.clear_edit(self.name)

    def undo(self) -> None:
        self.session.edit_parameter(self.name, self.old_edit_value)


class EditProductFieldCommand(QUndoCommand):
    """Set one product's spec field (purity, push, bounce, minimize,
    composition, ...) to `new`; undo restores `old`. Same shape as
    EditParameterCommand, keyed by (product name, field) instead of a
    parameter name -- see Session.edit_product_field for the "round trip
    back to the on-disk value clears the entry" logic this relies on."""

    def __init__(self, session, product: str, field: str, old: Any,
                 new: Any) -> None:
        super().__init__(f"edit {product}.{field}")
        self.session = session
        self.product = product
        self.field = field
        self.old = old
        self.new = new

    def redo(self) -> None:
        self.session.edit_product_field(self.product, self.field, self.new)

    def undo(self) -> None:
        self.session.edit_product_field(self.product, self.field, self.old)


class EditProductFieldsCommand(QUndoCommand):
    """Set related product fields in one rebuild and one undo step.

    Rate mode and composition ranges each have a pair that must change
    atomically. A QUndoStack macro groups history but still runs every child
    command immediately, which used to rebuild the session twice while the
    temporary half-state was observable by refresh handlers.
    """

    def __init__(self, session, product: str, old: dict[str, Any],
                 new: dict[str, Any], label: str) -> None:
        super().__init__(label)
        self.session = session
        self.product = product
        self.old = dict(old)
        self.new = dict(new)

    def redo(self) -> None:
        self.session.edit_product_fields(self.product, self.new)

    def undo(self) -> None:
        self.session.edit_product_fields(self.product, self.old)


class ClearProductFieldEditCommand(QUndoCommand):
    """Remove one pending product-field edit outright -- "revert this
    cell" for an ingredient's own spec field. See ClearEditCommand's
    docstring for why this doesn't reuse edit_product_field's baseline
    comparison."""

    def __init__(self, session, product: str, field: str,
                 old_edit_value: Any) -> None:
        super().__init__(f"restore {product}.{field}")
        self.session = session
        self.product = product
        self.field = field
        self.old_edit_value = old_edit_value

    def redo(self) -> None:
        self.session.clear_product_field_edit(self.product, self.field)

    def undo(self) -> None:
        self.session.edit_product_field(
            self.product, self.field, self.old_edit_value)


class ApplyResultCommand(QUndoCommand):
    """Reconcile a Console-triggered solve's winning vector into
    session.edits in one step (M7.2) -- redo/undo swap the *whole* edits
    dict rather than looping EditParameterCommand per changed product, so a
    run touching dozens of free products costs one
    Session._rebuild_with_edits() in each direction instead of one per
    parameter. `old_edits`/`new_edits` are full snapshots of session.edits,
    not deltas -- there is nothing per-key to merge on undo/redo, only a
    dict to swap in."""

    def __init__(self, session, old_edits: dict[str, Any],
                 new_edits: dict[str, Any], label: str) -> None:
        super().__init__(label)
        self.session = session
        self.old_edits = dict(old_edits)
        self.new_edits = dict(new_edits)

    def redo(self) -> None:
        self.session.edits = dict(self.new_edits)
        self.session._rebuild_with_edits()

    def undo(self) -> None:
        self.session.edits = dict(self.old_edits)
        self.session._rebuild_with_edits()
