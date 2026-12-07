"""
Declarative table columns.

A column is a `ColumnSpec` -- a getter, a format, a tone, and some optional
hints -- registered against a panel key. `SpecTableModel` renders whatever it
finds in the registry, so adding a column to any grid is one `register_column`
call and no widget code at all. That is the whole point: this project expects
to be reconfigured a lot, and hand-wired table columns are exactly the thing
that makes reconfiguration expensive.

Nothing here imports Qt. Specs are pure data so they can be inspected, listed
in tests, and reordered without a running application.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

# A "row" is whatever adapter the panel supplies (see rows.py). Columns are
# duck-typed against it deliberately -- a panel is free to invent a new row
# type without touching this module.
Getter = Callable[[Any], Any]
Setter = Callable[[Any, Any], None]


@dataclass(frozen=True)
class ColumnSpec:
    """One column of one grid."""

    key: str
    """Stable identifier. Persisted view state (width, visibility, order) is
    keyed on this, so renaming a key resets a user's layout for that column
    while leaving every other column's layout intact. Titles may change
    freely; keys should not."""

    title: str
    get: Getter

    set: Setter | None = None
    """None means read-only, full stop -- `flags()` will not offer an editor.
    M2 registers no setters; M4/M5 add them without touching the model."""

    editable: Callable[[Any], bool] | None = None
    """row -> whether *this* cell of an otherwise-settable column may be
    edited right now. Only consulted when `set` is not None; ignored (cell
    stays read-only) when `set` is None. Exists because editability is
    sometimes a row property rather than a column-wide constant -- the
    parameters panel's one "value" column is editable for a plain stored
    parameter but not for a derived one, where the only sanctioned way in is
    the explicit right-click "override with a literal" action (M4.3), never
    a plain double-click. `None` means "editable whenever `set` is not
    None," the M2/early-M4 default."""

    dirty: Callable[[Any], bool] | None = None
    """row -> whether this cell holds an unsaved edit. Rendered as bold text
    with a leading dot rather than a colour (`SpecTableModel._display`/
    `FontRole`), so it composes with any of the four tones below -- an
    amber "overridden" cell can be saved or unsaved, and dirty-vs-disk is a
    different axis than input-vs-output-vs-overridden."""

    kind: str = "number"
    """number | percent | text | bool | choice. Drives alignment and editor
    selection. Percent values are stored as fractions but edited as familiar
    percentage points (2 means 2%, stored as 0.02)."""

    fmt: str | Callable[[Any], str] = "{:.4f}"
    """Either a fixed format string or a `row -> format string` callable --
    same static-or-callable shape as `tone`/`editable` below, added (M9.5)
    for columns where precision is a property of the row rather than the
    column: one shared "Min"/"Low"/"Avg"/... column on the Nutrients panel
    carries a different nutrient (and a different natural precision, per a
    live read of the sheet's own per-nutrient number formats) on every row."""

    tone: str | Callable[[Any], str] = "output"
    """input | toggle | output | benchmark | section | plain.

    Either a fixed tone or a `row -> tone` callable, because whether a cell
    is an input or an output is often a property of the row rather than the
    column: a derived parameter reads as output while the one beside it is
    an editable input. The same hook is what will render M4's "overridden"
    amber, so it is worth having before there is anything to override."""

    group: str = ""
    """Header band this column belongs to, e.g. "Switches" or "Error/%".
    Purely visual grouping; the sheet does the same thing with its row-1
    spanning headers."""

    live: bool = False
    """Repaint this column on every streamed Result (M3). Marking only the
    computed columns keeps a live tick to a handful of cells and stops an
    editable cell flickering under the cursor mid-edit."""

    heat: Callable[[Any], float] | None = None
    """row -> 0..1, standing in for the sheet's conditional formatting."""

    tooltip: Callable[[Any], str] | None = None
    choices: Callable[[Any], list] | None = None
    width: int | None = None
    """Explicit pixel width, overriding the one-time default display fit.
    Leave unset for the normal case: the view measures headers and rendered
    text once, then retains that width across ordinary refreshes. Set this
    only as an escape hatch for a genuine display-width edge case."""
    stretch: bool = True
    """Whether automatic surplus-width distribution may grow this column.
    False leaves the column at its content-fit or user-saved width while the
    other visible columns fill any remaining viewport space. It does not
    disable the normal interactive header resize or width persistence."""
    visible: bool = True
    """Default visibility. A user's saved preference wins; an unknown key
    falls back to this, which is what makes adding a column later
    non-disruptive to an existing layout."""

    sort_key: Getter | None = None

    get_edit: Getter | None = None
    """row -> the raw-typed value for `Qt.EditRole`/round-tripping, when it
    differs from `get`'s value. `None` (the default) means `get` already
    returns the raw value, which is true for every column but one: the
    parameters panel's mixed-type "Value" column must return a *formatted
    string* from `get` (so `Qt.DisplayRole` renders "TRUE"/"FALSE" rather
    than a numeric-looking "True"/"False") while the editor delegate's
    runtime type-detection (`delegates.EditorDelegate.createEditor`) needs
    the real bool/float to pick the right widget -- issue #118. Set this
    only when `get`'s value is a display-only stand-in for something with a
    different underlying type."""


# panel key -> ordered {column key: spec}. An OrderedDict rather than a list
# so a later registration can deliberately replace an earlier one by key --
# useful when a panel wants to specialise a shared column.
_REGISTRY: dict[str, "OrderedDict[str, ColumnSpec]"] = {}


def register_column(panel: str, spec: ColumnSpec) -> ColumnSpec:
    """Add (or replace, by key) one column on one panel."""
    _REGISTRY.setdefault(panel, OrderedDict())[spec.key] = spec
    return spec


def register_columns(panel: str, specs: list[ColumnSpec]) -> None:
    for spec in specs:
        register_column(panel, spec)


def columns_for(panel: str) -> list[ColumnSpec]:
    """Every column registered against a panel, in registration order."""
    return list(_REGISTRY.get(panel, {}).values())


def clear(panel: str | None = None) -> None:
    """Drop registrations -- for tests, which need a clean registry."""
    if panel is None:
        _REGISTRY.clear()
    else:
        _REGISTRY.pop(panel, None)
