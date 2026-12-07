"""
The toxicity-check block (issue #90).

Each nutrient's concentrate-basis worst case ("Conc") is checked against a
cap, weighted, and the result folded into the Nudges total. Before this
panel the GUI's only trace of it was two hidden columns on the Nutrients
grid (`toxic`/`toxic_w`, cap and weight only -- no actual value, no percent,
no cost).

One nutrient per row, same as nutrients.py -- and deliberately the same
row type (`NutrientRow`), not a second one: `toxic_actual`/`toxic_nudge`
are properties on that class precisely so this tab and the Nutrients
grid's hidden columns read the identical numbers, routed through
`Formulation._toxic_actual` (the exact method `_nudges` itself calls, not
a second implementation of it -- see that property's docstring).

A "concentrate cap" (issue #183): the Cap is checked on the high-water
concentrate, before supplementary water, which protects the first
concentrated watering. The Cap and Actual tooltips say so.

HCO3's row will show weight 0 / nudge 0 here, same as everywhere else --
its check is dormant (issue #3, unsourced 180ppm cap), not fixed by this
tab existing.
"""

from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..columns import ColumnSpec, columns_for, register_columns
from ..registry import panel
from ..rows import NutrientRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, make_grid
from .nutrients import nutrient_fmt

PANEL = "toxic"

# Issue #183/#182: the caps are checked on the high-water concentrate.
CONCENTRATE_CAP = (
    "Concentrate cap: checked on the high-water concentrate before "
    "supplementary water (_toxic_actual), protecting the first "
    "concentrated watering.")


def _row_fmt(row: NutrientRow) -> str:
    return nutrient_fmt(row.nutrient)


def _cap_heat(row: NutrientRow) -> float:
    """Warm as the concentrate climbs past its toxicity cap. Gated on
    toxic_weight, the same way nutrients._ceiling_heat gates on the band
    weight -- a dormant check (weight 0, every nutrient today, issue #3)
    never highlights, which is the honest current state."""
    percent = row.percent_of_toxic
    if not row.toxic_weight or percent is None:
        return 0.0
    return min(max(percent - 1.0, 0.0), 1.0)


def _target_set(key: str):
    return lambda row, value: row.session.push_edit(row.target_name(key), value)


def _target_editable(key: str):
    """Only a target with a backing parameter name is editable -- a row for
    which the nutrient's target is inapplicable has none, and an edit would
    otherwise be pushed under the key None."""
    return lambda row: bool(row.target_name(key))


def _target_dirty(key: str):
    return lambda row: bool(row.target_name(key) and row.session.is_edited(row.target_name(key)))


register_columns(PANEL, [
    ColumnSpec(key="nutrient", title="Nutrient", kind="text", tone="plain",
               get=lambda r: r.nutrient),

    ColumnSpec(key="cap", title="Cap", fmt=_row_fmt, tone="input",
               get=lambda r: r.toxic, set=_target_set("toxic"), editable=_target_editable("toxic"), dirty=_target_dirty("toxic"),
               tooltip=lambda r: ("No cap when blank; explicit zero uses "
                                  f"TRACE_FLOOR ({r.trace_floor:g} ppm). "
                                  + CONCENTRATE_CAP)),
    ColumnSpec(key="actual", title="Actual", fmt=_row_fmt, live=True,
               get=lambda r: r.toxic_actual,
               tooltip=lambda r: (
                   "row 94 (\"Conc\") -- concentrate basis, hard-water "
                   "end, dilution undone; HCO3 is the residual (post-acid) "
                   "figure instead -- see Formulation._toxic_actual. "
                   + CONCENTRATE_CAP)),
    ColumnSpec(key="pct_cap", title="% of Cap", kind="percent",
               fmt="{:.0%}", live=True, heat=_cap_heat,
               get=lambda r: r.percent_of_toxic,
               tooltip=lambda r: ("Actual / effective cap; blank means no cap, "
                                  "zero uses TRACE_FLOOR. Over 100% breaches it. "
                                  + CONCENTRATE_CAP)),
    ColumnSpec(key="weight", title="Weight", fmt="{:.2f}", tone="input",
               get=lambda r: r.toxic_weight, set=_target_set("toxic_weight"), editable=_target_editable("toxic_weight"), dirty=_target_dirty("toxic_weight"),
               tooltip=lambda r: (r.session.describe_parameter(
                   (r.formulation.targets.get(r.nutrient, {})
                    .get("toxic_weight") or {}).get("name"))
                   or "row 96 -- a zero weight means this check is dormant")),
    ColumnSpec(key="nudge", title="Nudge", fmt="{:.4f}", live=True,
               get=lambda r: r.toxic_nudge,
               tooltip=lambda r: ("this nutrient's own nudge.toxic.* "
                                  "contribution to Result.nudges (see the "
                                  "Score panel for the same figure "
                                  "in context)")),
])


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []
    return [NutrientRow(session=session, nutrient=nutrient)
            for nutrient in session.snapshot.formulation.nutrients]


@panel(key=PANEL, title="Toxic Levels", order=23)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("nutrients", row.nutrient, spec.key))
    view = make_grid(model, panel_key=PANEL)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view)

    bind_tab_refresh(widget, session, rebuild=model.rebuild,
                     settled=model.refresh_all, live=model.refresh_live,
                     annotations=model.refresh_all)
    return widget
