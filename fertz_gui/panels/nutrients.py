"""
The nutrient target block -- TEST AT75:BP103.

The sheet lays this out with nutrients across the columns and Min / Norm'd /
Total_A / Total_L / Total_H / V_Max / % Min / % Max / Weight down the rows.
Twenty-two columns of that does not fit a window, so it is transposed here:
one nutrient per row, one of the sheet's rows per column. The label vocabulary
is kept verbatim so the mapping stays obvious.
"""

from __future__ import annotations

import math

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from fertz import impurities

from ..columns import ColumnSpec, columns_for, register_columns
from ..formatting import clamp_heat
from ..registry import panel
from ..rows import NutrientRow, TraceRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, make_grid

PANEL = "nutrients"
TRACE_PANEL = "trace_contaminants"       # #216: the grid below the nutrient grid
# #218: Co is no longer a target; its row is the Trace section's. It stays in
# the model's nutrient list (chelation, ions and EC read its totals).
HIDDEN_NUTRIENTS = ("Co",)

# M9.5's sig-fig audit found the sheet deliberately varies ppm precision by
# nutrient scale rather than using one flat decimal count, confirmed by a
# live read of every nutrient's _Min/_Max/_Total number format on TEST.
# This table originally also backed Contributions' per-nutrient ppm
# columns (contributions.py, M18), but the sheet's own Contribution block
# (AU:BN) didn't cleanly key off nutrient identity the way the target-band
# columns above it do -- e.g. a chelate row showed S/Na at three decimals
# despite both reading '0' (bulk tier) in the target columns -- so issue
# #91's 2026-09-14 revision gave Contributions its own dedicated table
# (nutrient_columns.PPM_DECIMALS, shared with Ingredients' own water-
# composition column) instead. This function's own two remaining callers
# are this panel's target-band columns and Ingredients' `rate` column
# (ingredients.py's `_rate_fmt`), both individually verified against real
# TEST cell formats. Issue #91's 2026-09-13 close is the user's own call on the
# tiers below, not a sheet-match: merge the old two-tier bulk('0')/Si('0.0')
# split into one coarser tier so every macronutrient-scale reading, bulk or
# Si, shows one decimal; only the trace tier below is still a sheet read.
#
# NH4/NO3/Urea (N's own sub-components -- confirmed sharing N's actual
# ceiling cell, not merely assumed similar: the Nutrients grid shows the
# identical V_Max for all four) inherit N's tier; P2O5/P/K2O/K have no
# defined-name cell of their own to read directly (the sheet scores them
# through N/P/K-ratio machinery rather than an independent per-nutrient
# band), so they're placed in this tier by chemical category alongside
# every other macronutrient, not by a confirmed cell read. Every trace
# element still reads '0.000' (three decimals): B, Co, Cu, Fe, Mn, Mo, Zn --
# that tier is unchanged and still a live sheet read.
_COARSE_NUTRIENTS = {"N", "NH4", "NO3", "Urea", "P2O5", "P", "K2O", "K",
                      "Ca", "Mg", "S", "Na", "Cl", "HCO3", "Si"}


def nutrient_fmt(nutrient: str) -> str:
    """This panel's own ppm precision for one nutrient -- also used by
    Ingredients' `rate` column (ingredients.py's `_rate_fmt`), which needs
    the identical table rather than a second hand-copied one. Bulk
    macronutrients and Si share one coarse tier (see _COARSE_NUTRIENTS'
    comment); everything else is the trace-element default. Not used by
    Contributions (nutrient_columns.PPM_DECIMALS instead, issue #91's
    2026-09-14 revision)."""
    if nutrient in _COARSE_NUTRIENTS:
        return "{:.1f}"
    return "{:.3f}"                                    # trace-element default


def _row_fmt(row: NutrientRow) -> str:
    return nutrient_fmt(row.nutrient)


def _floor_heat(row: NutrientRow) -> float:
    """Warm as the soft-water end drops below its floor."""
    if not row.weight or not row.floor:
        return 0.0
    return clamp_heat(1.0 - row.percent_of_floor)


def _over_heat(weight: float | None, percent: float | None) -> float:
    """Heat for a value over its limit, `percent` being value / limit. A
    zero weight (limit not scored) or no limit never highlights."""
    if not weight or percent is None:
        return 0.0
    return clamp_heat(percent - 1.0)


def _ceiling_heat(row: NutrientRow) -> float:
    """Warm as the hard-water end climbs past its ceiling."""
    return _over_heat(row.weight, row.percent_of_ceiling)


def _target_set(key: str):
    return lambda row, value: row.session.push_edit(row.target_name(key), value)


def _target_editable(key: str):
    """Only a target with a backing parameter name is editable -- a row for
    which the nutrient's target is inapplicable has none, and an edit would
    otherwise be pushed under the key None."""
    return lambda row: bool(row.target_name(key))


def _target_dirty(key: str):
    return lambda row: bool(row.target_name(key) and row.session.is_edited(row.target_name(key)))


# No explicit widths: the initial display-width fit reads Qt.DisplayRole
# once per row, including the per-row `_row_fmt` tier. The ppm columns
# therefore start wide enough for the longest displayed trace value without
# paying that scan on every refresh. Qt still has one width per column, not
# per cell, so a bulk row's shorter text simply doesn't use all of it.
register_columns(PANEL, [
    ColumnSpec(key="nutrient", title="Nutrient", kind="text", tone="plain",
               get=lambda r: r.nutrient),

    ColumnSpec(key="min", title="Min", group="Floor", fmt=_row_fmt, tone="input", get=lambda r: r.target("min"), set=_target_set("min"), editable=_target_editable("min"), dirty=_target_dirty("min"),
               tooltip=lambda r: "row 75 -- the absolute floor, before scaling"),
    ColumnSpec(key="scaled", title="Norm'd", group="Floor", fmt=_row_fmt,
               visible=False, get=lambda r: r.scaled_floor,
               tooltip=lambda r: ("row 76 -- floor times the shared "
                                  "feed-strength scale (N_Abs / N_Min)")),
    ColumnSpec(key="floor", title="<V_Max", group="Floor", fmt=_row_fmt,
               live=True, get=lambda r: r.floor,
               tooltip=lambda r: (f"row 77 -- the normalized minimum actually "
                                  f"scored against (form: {r.floor_form})")),

    ColumnSpec(key="low", title="Low", group="Delivered ppm", fmt=_row_fmt,
               live=True, heat=_floor_heat,
               get=lambda r: r.ppm_low,
               tooltip=lambda r: "row 80 -- soft-water end (Total_L)"),
    ColumnSpec(key="avg", title="Avg", group="Delivered ppm", fmt=_row_fmt,
               live=True, get=lambda r: r.ppm,
               tooltip=lambda r: "row 79 -- average water (Total_A)"),
    ColumnSpec(key="high", title="High", group="Delivered ppm", fmt=_row_fmt,
               live=True, heat=_ceiling_heat,
               get=lambda r: r.ppm_high,
               tooltip=lambda r: "row 81 -- hard-water end (Total_H)"),

    # HCO3-only: the ordinary Delivered ppm columns above now carry the
    # residual quantity used by scoring. Keep pre-adjustment delivery visible
    # here as a diagnostic, without making it a second scoring basis.
    ColumnSpec(key="raw_low", title="Low", group="Raw HCO3 ppm",
               fmt="{:.0f}", live=True, get=lambda r: r.raw_low,
               tooltip=lambda r: "HCO3 only -- delivered before pH adjustment"),
    ColumnSpec(key="raw_avg", title="Avg", group="Raw HCO3 ppm",
               fmt="{:.0f}", live=True, get=lambda r: r.raw,
               tooltip=lambda r: "HCO3 only -- delivered before pH adjustment"),
    ColumnSpec(key="raw_high", title="High", group="Raw HCO3 ppm",
               fmt="{:.0f}", live=True, get=lambda r: r.raw_high,
               tooltip=lambda r: "HCO3 only -- delivered before pH adjustment"),

    ColumnSpec(key="ceiling", title="V_Max", group="Ceiling", fmt=_row_fmt,
               tone="input", live=True, get=lambda r: r.target("v_max"), set=_target_set("v_max"), editable=_target_editable("v_max"), dirty=_target_dirty("v_max"),
               tooltip=lambda r: ("No maximum when blank; explicit zero uses "
                                  f"TRACE_FLOOR ({r.trace_floor:g} ppm). "
                                  "Drain scales Na/Cl maxima.")),
    ColumnSpec(key="pct_min", title="% Min", group="Ceiling", kind="percent",
               fmt="{:.0%}", live=True, heat=_floor_heat,
               get=lambda r: r.percent_of_floor,
               tooltip=lambda r: "row 83 -- under 100% misses the floor"),
    ColumnSpec(key="pct_max", title="% Max", group="Ceiling", kind="percent",
               fmt="{:.0%}", live=True, heat=_ceiling_heat,
               get=lambda r: r.percent_of_ceiling,
               tooltip=lambda r: ("Over 100% breaches the effective ceiling; "
                                  "blank means no maximum, zero uses TRACE_FLOOR.")),

    ColumnSpec(key="weight", title="Weight", group="Scoring", fmt="{:.2f}",
               tone="input", get=lambda r: r.weight, set=_target_set("weight"), editable=_target_editable("weight"), dirty=_target_dirty("weight"),
               tooltip=lambda r: (r.session.describe_parameter(
                   (r.formulation.targets.get(r.nutrient, {})
                    .get("weight") or {}).get("name"))
                   or "row 85 -- a zero weight means this nutrient is not scored")),
    ColumnSpec(key="toxic", title="Toxic", group="Scoring", fmt="{:.2f}",
               visible=False, get=lambda r: r.toxic, set=_target_set("toxic"), editable=_target_editable("toxic"), dirty=_target_dirty("toxic"),
               tooltip=lambda r: "row 93 -- the toxicity ceiling"),
    ColumnSpec(key="toxic_w", title="Toxic W", group="Scoring", fmt="{:.2f}",
               tone="input", visible=False,
               get=lambda r: r.toxic_weight, set=_target_set("toxic_weight"), editable=_target_editable("toxic_weight"), dirty=_target_dirty("toxic_weight"),
               tooltip=lambda r: "row 96"),
    ColumnSpec(key="form", title="Floor form", group="Scoring", kind="text",
               tone="plain", visible=False,
               get=lambda r: r.floor_form,
               tooltip=lambda r: ("how row 77 is derived: clamp_scaled | "
                                  "drain | raw | scaled")),
])


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []
    return [NutrientRow(session=session, nutrient=nutrient)
            for nutrient in session.snapshot.formulation.nutrients
            if nutrient not in HIDDEN_NUTRIENTS]


# #216: delivered trace metals (#218: Co totals every source, against display
# caps). No target or score column. The High cell takes the app's amber
# ("overridden") tone at trace_caps.json's amber_fraction of its cap; an
# analog-fed High end is marked in its own column instead, so the two signals
# stay apart.
def _pct_fmt(row) -> str:
    """Two significant figures, so a small share does not read '0%'."""
    fraction = row.cap_percent
    if not fraction or fraction >= 0.1:
        return "{:.0%}"
    return "{:.%d%%}" % min(4, 1 - math.floor(math.log10(fraction * 100)))


register_columns(TRACE_PANEL, [
    ColumnSpec(key="metal", title="Metal", kind="text", tone="plain",
               get=lambda r: r.metal),
    ColumnSpec(key="low", title="Low (ug/L)", fmt="{:.3g}",
               get=lambda r: r.low,
               tooltip=lambda r: ("Low end: a '<' reporting limit counts "
                                  "0. Products only, except Co (also "
                                  "labelled product and water Co).")),
    ColumnSpec(key="high", title="High (ug/L)", fmt="{:.3g}",
               tone=lambda r: "overridden" if r.amber else "output",
               get=lambda r: r.high, tooltip=lambda r: r.high_tooltip),
    ColumnSpec(key="cap", title="Cap (ug/L)", fmt="{:.3g}",
               get=lambda r: r.cap, tooltip=lambda r: r.cap_tooltip),
    ColumnSpec(key="pct_cap", title="% Cap", kind="percent", fmt=_pct_fmt,
               get=lambda r: r.cap_percent,
               tooltip=lambda r: r.cap_tooltip),
    ColumnSpec(key="analog", title="Analog", kind="text", tone="plain",
               get=lambda r: "analog" if r.analog else "",
               tooltip=lambda r: ("An analog (brand-unknown) product feeds "
                                  "the High end.")),
    ColumnSpec(key="gaps", title="Gaps", fmt="{:d}",
               get=lambda r: r.gap_count, tooltip=lambda r: r.high_tooltip),
])


def trace_rows(session: Session) -> list:
    if session.snapshot is None:
        return []
    return [TraceRow(session=session, metal=metal) for metal in impurities.PANEL]


@panel(key=PANEL, title="Nutrients", order=20)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("nutrients", row.nutrient, spec.key))
    view = make_grid(model, panel_key=PANEL)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view, 1)

    trace_model = SpecTableModel(
        lambda: trace_rows(session), lambda: columns_for(TRACE_PANEL), session)
    trace_view = make_grid(trace_model, panel_key=TRACE_PANEL)
    trace_view.setMaximumHeight(20 * (len(impurities.PANEL) + 2) + 8)
    heading = QLabel("Trace contaminants (ug/L)")
    heading.setToolTip("Delivered impurity metals from the dosed products "
                       "(WSDA registrant values). Waters are excluded, "
                       "except Co, which also totals labelled product and "
                       "water Co. Amber = High end at the amber fraction of "
                       "its cap (each cap's tooltip names it). No target or "
                       "score.")
    layout.addWidget(heading)
    layout.addWidget(trace_view)
    widget.trace_model = trace_model

    def rebuild():
        model.rebuild()
        trace_model.rebuild()

    def settled():
        model.refresh_all()
        trace_model.refresh_all()

    # Trace metals refresh on settled and rebuild only, never on a live tick.
    bind_tab_refresh(widget, session, rebuild=rebuild,
                     settled=settled, live=model.refresh_live,
                     annotations=model.refresh_all)   # M10
    return widget
