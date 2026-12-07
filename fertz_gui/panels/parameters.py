"""
Every resolved parameter, grouped by mechanism -- or, toggled on, grouped
by nutrient instead (issue #109).

These used to be scattered across several separate control panels (Minimize,
Bounce, Discourage, batch/mix, Acid, Limits blocks) and a score dashboard.
This panel is the single place all of them are visible, in bands that follow
data/defaults.json's own reading order.

`GROUPS` bands by mechanism ("Nutrient limits and weights", "Rates", ...),
while `NUTRIENT_GROUPS` bands nutrient controls by nutrient. The checked-by-
default toggle (`by_nutrient`) switches to that view and dynamically adds one
section per ingredient, titled with its common name (or chemical/product name
when no common name exists), so P_*, On_*, Static_*, Min_*, Push_*, Bounce_*,
and any other ingredient-specific parameters stay together. Unchecking it
restores the mechanism view's separate Ingredient proportions and Ingredient
controls bands.

The non-ingredient shared bands use the same named predicates in both views
so their definitions cannot drift. Re-grouping later means editing the
relevant table, shared predicate, or ingredient-name association and nothing
else -- which is the point, because the right grouping is exactly the sort
of thing that gets revised once it is in use.
"""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QInputDialog, QMenu, QVBoxLayout, QWidget,
)

from ..columns import ColumnSpec, columns_for, register_columns
from ..nutrient_columns import NUTRIENTS
from ..registry import panel
from ..rows import ParameterRow, SectionRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import add_flag_actions, make_grid

PANEL = "parameters"

# These bands aren't nutrient-scoped, so both GROUPS (mechanism view) and
# NUTRIENT_GROUPS (by-nutrient view, issue #109) use them unchanged -- named
# functions rather than copied lambdas so their definitions cannot drift.
def _is_solver_state(n: str) -> bool:
    return n.startswith(("Minimize_", "Limits_", "Bounce_W", "Bounce_Mode",
                          "Bounce_Max")) or n in {
        "Total_Count", "Data_Last_Step", "Discourage_On", "ErrorValueFactor"}


def _is_scores(n: str) -> bool:
    return n.startswith(("Quality", "Model", "Slope")) or n in {
        "Score", "ScoreAbs", "ErrorValue", "SigFigs", "TRACE_FLOOR"}


def _is_batch(n: str) -> bool:
    return n in {"Gallons", "Gallons_Total", "Quarts", "Drain",
                 "Reservoir_Report",   # issue #182: HYDRO's dump-point report
                 "Min_ml", "Min_mg", "Min_qt", "Min_ml_Trace",
                 "Min_mg_Trace", "Water_Weight_Sum"}


def _is_acid(n: str) -> bool:
    # HCO3_Capacity/Ideal/pKa were the HCO3-shaped stragglers in Other in
    # the mechanism view. The remaining HCO3_* controls are ordinary
    # nutrient limits/totals/rates and stay with HCO3 in the nutrient view.
    return (n.startswith("Acid_")
            or n in {"Buffer_Include_Supplementary_Water", "On_Buffers",
                     "P_Buffer_Total", "pH", "HCO3_Capacity",
                     "HCO3_Dose_Reference", "HCO3_Ideal", "HCO3_pKa",
                     "HCO3_NH4_Acidity", "HCO3_Base_Demand",
                     "CO2_Exchange_Fraction", "CO2_Exchange_Fraction_Low",
                     "CO2_Exchange_Fraction_High"})


def _is_chelation(n: str) -> bool:
    # Issue #134: display-only EDTA chelation settings (Ratios tab block).
    return n in {"Na4EDTA_Molar_Mass", "EDTA_Chelated_Target", "Root_Zone_pH"}


def _is_ec(n: str) -> bool:
    # Issue #169: predicted-EC band (EC_Min, EC_Max) and its weight.
    return n in {"EC_Min", "EC_Max", "EC_W"}


def _is_ratio_band(n: str) -> bool:
    return "Ratio" in n


def _is_proportion(n: str) -> bool:
    return n.startswith("P_")


def _is_ingredient_control(n: str) -> bool:
    return (bool(re.match(
        r"^(On|Static|Stock|Push|Bounce|Min|Rate)_"
        r"(?!ml$|mg$|qt$|ml_Trace$|mg_Trace$)", n))
        or n in {"FeNa_EDDHA_W", "RO_H2O_Max", "RO_H2O_Max_W"})


def _is_unit_constant(n: str) -> bool:
    return n.endswith(("_to_ppm", "_to_L", "_to_P", "_to_K"))


# Ordered mechanism bands. Ingredient parameters are classified first by
# _ingredient_groups(), before this table is consulted, so e.g. Min_NaCl
# cannot be mistaken for a nutrient minimum.
GROUPS: list[tuple[str, callable]] = [
    ("Solver state", _is_solver_state),
    ("Scores and thresholds", _is_scores),
    ("Batch and dispensing", _is_batch),
    ("pH, acid, and buffer balance", _is_acid),
    ("EDTA chelation (display only)", _is_chelation),
    ("Predicted EC band", _is_ec),
    ("Ratio bands", _is_ratio_band),
    ("Ingredient proportions", _is_proportion),
    ("Ingredient controls", _is_ingredient_control),
    ("Rates", lambda n: n.endswith("_Rate")),
    ("Nutrient limits and weights", lambda n: (
        n.startswith(("N_Abs", "Unalloc_N")) or bool(re.match(
            r"^[A-Z][A-Za-z0-9]*_(Min|Max|W|Min_W|Min_Norm|Toxic|Toxic_W|"
            r"Min_Error_W|Ideal|Ideal_Norm|Ideal_Band_Min|"
            r"Ideal_Band_Pos|Ideal_Hold|Ideal_Rise|Band_Span)$", n)))),
    ("Nutrient totals and diagnostics", lambda n: (
        n == "Fe_Meh_Percent" or bool(re.match(
            r"^[A-Z][A-Za-z0-9]*_(Total|Min_L)$", n)))),
    ("Unit constants", _is_unit_constant),
]
FALLBACK = "Other"

# By-nutrient view (issue #109): the same 436-odd names, banded so all of
# one nutrient's parameters (its limit, weight, total, rate, ...) sit under
# one heading instead of scattered across the mechanism bands above.
#
# Ratio classification deliberately precedes every nutrient predicate: N/P/K
# ratio parameters belong in Ratio bands just like cross-nutrient ratios.
# Ingredient classification happens before this table too, which makes a
# plain P_ nutrient predicate safe: real P_<ingredient> names have already
# been claimed by their ingredient.
NUTRIENT_GROUPS: list[tuple[str, callable]] = [
    ("Solver state", _is_solver_state),
    ("Scores and thresholds", _is_scores),
    ("Batch and dispensing", _is_batch),
    ("pH, acid, and buffer balance", _is_acid),
    ("EDTA chelation (display only)", _is_chelation),
    ("Predicted EC band", _is_ec),
    ("Ratio bands", _is_ratio_band),
    ("Unit constants", _is_unit_constant),
] + [
    (nutrient, (lambda n, _p=f"{nutrient}_", _nutrient=nutrient:
                n.startswith(_p) or (_nutrient == "N" and
                                      n.startswith("Unalloc_N_"))))
    for nutrient in NUTRIENTS
]

# Display order for the by-nutrient view: every nutrient heading together
# (canonical data/nutrients.json order), *then* the non-nutrient bands --
# kept separate from NUTRIENT_GROUPS' own (classification-critical, see
# above) order so a name's section assignment and where that section is
# drawn on screen are two independent concerns.
_NUTRIENT_DISPLAY_ORDER = list(NUTRIENTS) + [
    "Solver state", "Scores and thresholds", "Batch and dispensing",
    "pH, acid, and buffer balance", "EDTA chelation (display only)",
    "Predicted EC band", "Ratio bands", "Unit constants",
]

# Special controls that don't share the mnemonic of their product's
# P_*/On_*/Static_* parameters. Keep those exceptional associations explicit;
# the normal path below derives every current/future sibling from the
# product's own declared parameter names.
_EXTRA_INGREDIENT_PARAMETERS: dict[str, set[str]] = {
    "FeNa-EDDHA": {"FeNa_EDDHA_W"},
    "RO H2O": {"RO_H2O_Max", "RO_H2O_Max_W"},
}
_INGREDIENT_PREFIXES = ("On", "P", "Static", "Stock", "Push", "Bounce", "Min",
                        "Rate")


def _ingredient_groups(session: Session) -> tuple[dict[str, str], list[str]]:
    """Return parameter -> ingredient-heading and headings in product order.

    Exact p/on/static names come from product data. Their mnemonic also
    discovers sibling controls such as Push_FloraGro or Min_RO_H2O without
    maintaining a second product-name table. A short explicit table above
    handles the handful of historical aliases whose mnemonics genuinely do
    not match. Duplicate common names are disambiguated with the chemical
    name rather than silently merging two ingredients into one section.
    """
    if session.snapshot is None or session.formulation is None:
        return {}, []

    products = session.formulation.spec.get("products", [])
    available = set(session.snapshot.parameters)
    claims: list[tuple[dict, set[str]]] = []
    all_claimed: set[str] = set()
    for raw in products:
        chemical = raw.get("name") or "Ingredient"
        names: set[str] = set()
        suffixes: set[str] = set()
        for field in ("p_name", "on_name", "static_name",
                      "extra_p_name", "extra_on_name"):
            parameter = raw.get(field)
            if not parameter:
                continue
            names.add(parameter)
            if "_" in parameter:
                suffixes.add(parameter.split("_", 1)[1])
        for suffix in suffixes:
            names.update(f"{prefix}_{suffix}"
                         for prefix in _INGREDIENT_PREFIXES)
        names.update(_EXTRA_INGREDIENT_PARAMETERS.get(chemical, set()))

        claimed = names & available
        if not claimed:
            continue
        claims.append((raw, claimed))
        all_claimed.update(claimed)

    # Only headings that will actually render need reserving. This matters
    # for Urea: all Urea_* parameters are ratios today, so the nutrient
    # heading is empty and the ingredient can correctly remain plain
    # "Urea", not the redundant "Urea (Urea)".
    reserved = {
        _group_for(name, NUTRIENT_GROUPS)
        for name in available - all_claimed
    } | {FALLBACK}
    bases = [(raw.get("common_name") or raw.get("name") or "Ingredient")
             for raw, _ in claims]
    counts = {title: bases.count(title) for title in set(bases)}
    used: set[str] = set()
    mapping: dict[str, str] = {}
    order: list[str] = []

    for (raw, claimed), base in zip(claims, bases):
        chemical = raw.get("name") or "Ingredient"
        title = base
        if counts[base] > 1 or title in reserved or title in used:
            title = f"{base} ({chemical})"
        used.add(title)
        order.append(title)
        for parameter in claimed:
            # A collision would make "all properties for each ingredient"
            # impossible, so fail loudly rather than whichever product was
            # visited last stealing the parameter silently.
            previous = mapping.get(parameter)
            if previous is not None and previous != title:
                raise ValueError(
                    f"parameter {parameter!r} belongs to both {previous!r} "
                    f"and {title!r}")
            mapping[parameter] = title
    return mapping, order


def _group_for(name: str, groups: list[tuple[str, callable]] = GROUPS) -> str:
    for title, predicate in groups:
        try:
            if predicate(name):
                return title
        except Exception:
            continue
    return FALLBACK


# The one static (non-conditional) fill the sheet applies to specific named
# cells rather than to a whole column: C89/D89 (Model_Ideal/_Limits) and
# C91/D91 (Quality_Ideal/_Limits) all carry BENCHMARK's #A9D08E, confirmed
# by a live read of TEST -- the benchmark set by the last completed solve
# (fertz/solver.py's Driver, see its "Quality_Ideal and Model_Ideal are set
# once, at the end of the" comment), not a per-run computed output. M9.1.
_BENCHMARK_NAMES = {"Quality_Ideal", "Quality_Ideal_Limits",
                     "Model_Ideal", "Model_Ideal_Limits"}


def _tone(row: ParameterRow) -> str:
    """Edited (session.edits, M4.2) reads amber -- the sheet's "deliberately
    overridden" colour -- ahead of the derived/stored split; a plain stored
    value still reads as input and a formula output as output. Benchmark
    checked after edited, so a deliberate override of one of these still
    reads as amber rather than hiding the edit behind the static green."""
    if row.session.is_edited(row.name):
        return "overridden"
    if row.name in _BENCHMARK_NAMES:
        return "benchmark"
    return "output" if row.is_derived else "input"


def _set_value(row: ParameterRow, value) -> None:
    """The delegate hands back a Python bool/float already matching
    row.value's own type (see delegates.EditorDelegate), so no parsing is
    needed here -- just route it through the undoable entry point (M4.3)."""
    row.session.push_edit(row.name, value)


register_columns(PANEL, [
    ColumnSpec(key="name", title="Parameter", kind="text", tone="plain",
               get=lambda r: r.name,
               tooltip=lambda r: r.session.describe_parameter(r.name)),
    ColumnSpec(key="value", title="Value", kind="text", fmt="{}", live=True, tone=_tone, get=lambda r: r.display,
               get_edit=lambda r: r.value,
               set=_set_value,
               # A derived cell is never edited by a plain double-click --
               # M4.3 adds the explicit right-click "override with a
               # literal" action, the only sanctioned way in for one of
               # these (see ColumnSpec.editable's own docstring for why).
               editable=lambda r: not r.is_derived,
               dirty=lambda r: r.session.is_edited(r.name),
               tooltip=lambda r: r.session.describe_parameter(r.name)),
    ColumnSpec(key="derived", title="Derived?", kind="bool", tone="plain",
               stretch=False,
               get=lambda r: r.is_derived,
               tooltip=lambda r: ("a formula output -- overriding it with a "
                                  "literal takes it out of the chain")),
    ColumnSpec(key="source", title="From", kind="text", tone="plain",
               get=lambda r: r.origin,
               tooltip=lambda r: "the last applied layer that set this"),
])


def build_rows(session: Session, by_nutrient: bool = False) -> list:
    if session.snapshot is None:
        return []

    groups = NUTRIENT_GROUPS if by_nutrient else GROUPS
    ingredient_for, ingredient_order = (
        _ingredient_groups(session) if by_nutrient else ({}, []))
    banded: dict[str, list[str]] = {}
    noningredient_titles: set[str] = set()
    for name in session.snapshot.parameters:
        ingredient_title = ingredient_for.get(name)
        title = ingredient_title or _group_for(name, groups)
        if ingredient_title is None:
            noningredient_titles.add(title)
        banded.setdefault(title, []).append(name)

    if by_nutrient:
        # Ingredient sections follow Ratio bands and precede Unit constants.
        # Keep classification order independent from display order: the
        # former protects P_<ingredient> from P nutrient matching, while the
        # latter is purely for a readable grid.
        order = []
        for title in _NUTRIENT_DISPLAY_ORDER:
            if title == "Unit constants":
                order.extend(ingredient_order)
            # A currently-empty nutrient can share its name with an
            # ingredient (Urea today). Do not emit the ingredient's band at
            # that empty nutrient's position as well as its intended product-
            # order position.
            if title in noningredient_titles:
                order.append(title)
        order.append(FALLBACK)
    else:
        order = [title for title, _ in GROUPS] + [FALLBACK]
    rows: list = []
    for title in order:
        names = banded.get(title)
        if not names:
            continue
        rows.append(SectionRow(f"{title}  ({len(names)})"))
        rows.extend(ParameterRow(session=session, name=name, group=title)
                    for name in sorted(names))
    return rows


def _override_with_literal(view, session: Session, row: ParameterRow) -> None:
    """The only sanctioned way to edit a derived parameter (M4.3) -- a
    plain double-click stays refused (ColumnSpec.editable on the Value
    column), since silently dropping a derivation via an ordinary edit
    would produce a wrong number with no visible cause."""
    if row.is_bool:
        choice, ok = QInputDialog.getItem(
            view, "Override with a literal", f"{row.name} =",
            ["FALSE", "TRUE"], 1 if row.value else 0, editable=False)
        if not ok:
            return
        session.push_edit(row.name, choice == "TRUE")
        return
    value, ok = QInputDialog.getDouble(
        view, "Override with a literal", f"{row.name} =",
        row.numeric, -1_000_000_000.0, 1_000_000_000.0, 6)
    if not ok:
        return
    session.push_edit(row.name, value)


def _flag_scope(session: Session, row: ParameterRow) -> tuple:
    """Parameters keep their established row-wide annotation identity."""
    return ("parameters", row.name, None)


def _show_context_menu(view, model: SpecTableModel, session: Session, point) -> None:
    index = view.indexAt(point)
    if not index.isValid():
        return
    row = model.row_at(index.row())
    scope = model.flag_scope_at(index.row(), index.column())
    if row is None or scope is None:
        return

    menu = QMenu(view)
    override_action = menu.addAction("Override with a literal...")
    override_action.setEnabled(row.is_derived)
    restore_action = menu.addAction("Restore derivation")
    restore_action.setEnabled(row.is_derived and session.is_edited(row.name))

    menu.addSeparator()
    add_flag_actions(menu, view, session, scope)

    chosen = menu.exec(view.viewport().mapToGlobal(point))

    if chosen is override_action:
        _override_with_literal(view, session, row)
    elif chosen is restore_action:
        session.push_clear_edit(row.name)


@panel(key=PANEL, title="Parameters", order=40)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    # Issue #109: the checked-by-default view groups both nutrient and
    # ingredient parameters; the mechanism grouping remains one click away.
    toolbar = QHBoxLayout()
    toolbar.setContentsMargins(0, 0, 0, 4)
    by_nutrient_check = QCheckBox("Group by nutrient && ingredient")
    by_nutrient_check.setToolTip(
        "Band parameters by nutrient (Ca, Mg, Fe, ...) and ingredient "
        "instead of by mechanism (limits, totals, rates, ingredient "
        "proportions/controls, ...). Ratio bands and general controls keep "
        "their own sections either way.")
    by_nutrient_check.setChecked(True)
    toolbar.addWidget(by_nutrient_check)
    toolbar.addStretch(1)
    layout.addLayout(toolbar)

    model = SpecTableModel(
        lambda: build_rows(session, by_nutrient=by_nutrient_check.isChecked()),
        lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: _flag_scope(session, row))
    view = make_grid(model, panel_key=PANEL)
    view.setContextMenuPolicy(Qt.CustomContextMenu)
    view.customContextMenuRequested.connect(
        lambda point: _show_context_menu(view, model, session, point))
    layout.addWidget(view)

    def _signature(rows: list) -> tuple:
        return tuple(
            ("section", row.title) if isinstance(row, SectionRow)
            else ("parameter", row.name, row.group)
            for row in rows)

    state = {
        "signature": _signature(model._rows),
        "parameters": (dict(session.snapshot.parameters)
                       if session.snapshot is not None else {}),
        "edits": dict(session.edits),
        "chain": tuple(session.chain),
    }

    def _remember(rows: list) -> None:
        state["signature"] = _signature(rows)
        state["parameters"] = (dict(session.snapshot.parameters)
                               if session.snapshot is not None else {})
        state["edits"] = dict(session.edits)
        state["chain"] = tuple(session.chain)

    def _emit_changed_rows(rows: list, names: set[str]) -> None:
        changed = [index for index, row in enumerate(rows)
                   if isinstance(row, ParameterRow) and row.name in names]
        if not changed or not model.columnCount():
            return
        start = end = changed[0]
        for row in changed[1:]:
            if row == end + 1:
                end = row
                continue
            model.dataChanged.emit(model.index(start, 0),
                                   model.index(end, model.columnCount() - 1))
            start = end = row
        model.dataChanged.emit(model.index(start, 0),
                               model.index(end, model.columnCount() - 1))

    def _sync_rows() -> None:
        """Refresh stable ParameterRow coordinates without a model reset.

        A new formulation can add/remove resolved names, so the signature is
        still authoritative. The ordinary committed edit merely changes a
        value (and possibly the edited/origin presentation) on stable names;
        keeping that path in place avoids a full reset and width pass.
        """
        rows = build_rows(session, by_nutrient=by_nutrient_check.isChecked())
        signature = _signature(rows)
        if signature != state["signature"]:
            model.rebuild()
            _remember(model._rows)
            return

        current = (dict(session.snapshot.parameters)
                   if session.snapshot is not None else {})
        if tuple(session.chain) != state["chain"]:
            changed = {row.name for row in rows if isinstance(row, ParameterRow)}
        else:
            names = set(current) | set(state["parameters"]) | set(session.edits) \
                    | set(state["edits"])
            changed = {
                name for name in names
                if (current.get(name) != state["parameters"].get(name)
                    or session.edits.get(name) != state["edits"].get(name))
            }
        model.replace_rows(rows)
        _emit_changed_rows(rows, changed)
        _remember(rows)

    def _regroup() -> None:
        model.rebuild()
        _remember(model._rows)

    by_nutrient_check.toggled.connect(_regroup)
    bind_tab_refresh(widget, session, rebuild=_sync_rows,
                     settled=_sync_rows, live=model.refresh_live,
                     annotations=model.refresh_all)   # M10
    return widget
