"""
The ingredient grid, modeled after the legacy workbook's ingredient table.

Column order follows the sheet (Purity, Rate, ref dose, %, On?, Static?, Qty,
unit, Min?, Push, Bounce?) so a two-year-old scanning habit still works, and
the sheet's blank-row section bands are reproduced as heading rows.

M5.1: On?/Static? edit through Session.push_edit -- they're resolved,
per-recipe parameters (On_*/Static_*), the same pipeline M4 built for the
Parameters panel. Push/Bounce/Min? edit through
Session.push_product_field_edit instead -- plain fields on the product's own
data/products/<slug>.json with no per-recipe concept at all. See
session.py's "ingredient-spec edits" section for why these two channels are
genuinely different, not just two call sites for one thing.

M15.2: % (Share) also edits through push_edit -- like On?/Static? it writes
a resolved P_<name> parameter, not a product-spec field. For a plain
product that parameter IS the displayed share (Formulation._proportions
leaves it as its own raw value), so typing a number there is already
WYSIWYG. For a buffer/acid/base-water member the displayed value is that
raw weight *after* group normalization -- editing solves backward for the
raw weight instead (Formulation.solve_share), so the cell is WYSIWYG there
too: type 25%, the group's other member(s) held as they are, and the cell
reads 25%. When the group's current structure can't reach the typed value
(e.g. this is the sole enabled member on its side of the group, or another
static already claims more than the target), the edit is rejected instead
of silently writing a number that wouldn't produce it -- see _share_set/
_share_tooltip.

A buffer member's group target is P_Buffer_Total, unlike the acid/base-
water groups' fixed 1.0 -- it defaults to 0 (data/defaults.json) and is
normally an emergent solve output (fertz/recipes.py saves it into a
recipe's overrides afterward), not something this grid dials directly. A
rejected buffer edit's message names it and points at the one place it's
already editable today (Parameters panel, "Ingredient proportions"
section -- Formulation._buffer_total_hint), since raising it is the actual
fix whenever a buffer's % is stuck at 0% (a fresh/unsolved session) or too
small to fit the requested share.

M15.1: Purity is no longer edited from this grid at all (default-hidden,
was the only Analysis-group cell using push_product_field_edit). It's still
a plain product-spec field like Push/Bounce/Min?, just edited exclusively
through "Edit ingredient..." (ingredient_editor.py) now, which already
carries Push/Bounce/Min? alongside it -- one edit surface for this whole
field family instead of two.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QMenu, QPushButton, QVBoxLayout, QWidget,
)

from ..columns import ColumnSpec, columns_for, register_columns
from ..nutrient_columns import NUTRIENTS, nutrient_column, ppm_fmt
from ..registry import panel
from ..rows import (
    CompositionRangeRow, ProductRow, SectionRow, _is_furniture,
    has_composition_range,
)
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from .nutrients import nutrient_fmt
from ..views import add_flag_actions, install_row_expansion, make_grid

PANEL = "ingredients"
SUPPLEMENTARY_WATER_ACID_PARAMETER = "Acid_Include_Supplementary_Water"
SUPPLEMENTARY_WATER_BUFFER_PARAMETER = "Buffer_Include_Supplementary_Water"

# Ingredient sections are presentation metadata, keyed by product identity
# rather than inherited worksheet position. Anything not listed here falls
# into "Custom ingredients" automatically.
SECTIONS: dict[str, str] = {
    "NaHCO3": "Buffers", "KHCO3": "Buffers",
    "Si Tech": "Silicon", "Agsil 16H": "Silicon",
    "(NH4)6Mo7O24.4H2O": "Micronutrients",
    "MnSO4.H2O.Na4EDTA": "Micronutrients",
    "Na2B4O7.10H2O": "Micronutrients",
    "CuSO4.5H2O.Na4EDTA": "Micronutrients",
    "ZnSO4.7H2O.Na4EDTA": "Micronutrients",
    "FeNa-EDDHA": "Micronutrients",
    "FeSO4.7H2O.Na4EDTA": "Micronutrients",
    "FloraNova Grow": "Branded blends", "FloraNova Bloom": "Branded blends",
    "BioThrive Grow": "Branded blends", "BioThrive Bloom": "Branded blends",
    "FloraGro": "Branded blends", "Foliage Pro": "Branded blends",
    "Resinator": "Branded blends", "MaxiBloom": "Branded blends",
    "Orchid Food": "Branded blends", "Expert Plant Food": "Branded blends",
    "NH4NO3": "Nitrogen / phosphorus / potassium salts",
    "Urea": "Nitrogen / phosphorus / potassium salts",
    "(NH4)2HPO4": "Nitrogen / phosphorus / potassium salts",
    "NH4H2PO4": "Nitrogen / phosphorus / potassium salts",
    "KH2PO4": "Nitrogen / phosphorus / potassium salts",
    "K2SO4": "Nitrogen / phosphorus / potassium salts",
    "(NH4)2S2O3": "Nitrogen / phosphorus / potassium salts",
    "C6H11KO7": "Nitrogen / phosphorus / potassium salts",
    "KNO3": "Nitrogen / phosphorus / potassium salts",
    "K2SO4.2MgSO4": "Potassium specialties", "K2S2O3": "Potassium specialties",
    "KOH": "Potassium specialties",
    "(NH4)2SO4": "Calcium / magnesium / sulfur",
    "Mg Prills": "Calcium / magnesium / sulfur",
    "Mg(C2H4NO2)2": "Calcium / magnesium / sulfur",
    "MgSO4.7H2O": "Calcium / magnesium / sulfur",
    "CaSO4.2H2O": "Calcium / magnesium / sulfur",
    "Cal Mag": "Calcium / magnesium / sulfur",
    "Ca Prills": "Calcium / magnesium / sulfur",
    "NaCl": "Chlorides", "CaCl2.2H2O": "Chlorides",
    "ph Down": "Acids", "HCl": "Acids", "H2SO4 (60.3%)": "Acids",
    "H3PO4": "Acids", "H2SO4 (93.2%)": "Acids",
}

SECTION_ORDER = (
    "Buffers",
    "Silicon",
    "Micronutrients",
    "Branded blends",
    "Nitrogen / phosphorus / potassium salts",
    "Potassium specialties",
    "Calcium / magnesium / sulfur",
    "Chlorides",
    "Base water",
    "Acids",
    "Supplementary water",
    "Custom ingredients",
)
_SECTION_RANK = {section: index for index, section in enumerate(SECTION_ORDER)}


def _section_for(product) -> str:
    """Which display band a product's heading row belongs to. Base/
    supplementary water are flag-driven (product.is_base_water/
    is_supplemental_water, issue #85), checked before the name table --
    replaces what used to be a handful of literal water names in SECTIONS
    itself. Anything else not in the table above -- whether created through
    the New Ingredient dialog or hand-added straight to data/products/ --
    defaults to "Custom ingredients" by simply not matching."""
    if product.is_base_water:
        return "Base water"
    if product.is_supplemental_water:
        return "Supplementary water"
    return SECTIONS.get(product.name, "Custom ingredients")


def _products_in_display_order(products) -> list:
    """Group real products by section, preserving canonical order inside it.

    Formulation construction order comes from products/_order.json, with a
    dual-role water's supplemental instance constructed beside its source.
    Python product data carries no worksheet position, so this stable sort
    adds only the presentation section rank and retains that canonical order
    for every product within a section.
    """
    indexed = [
        (index, product) for index, product in enumerate(products)
        if not _is_furniture(product)
    ]
    indexed.sort(key=lambda item: (
        _SECTION_RANK[_section_for(item[1])], item[0]))
    return [product for _index, product in indexed]


def _on_tone(row: ProductRow) -> str:
    return ("overridden" if row.session.is_edited(row.product.enable_parameter)
            else "toggle")


def _on_dirty(row: ProductRow) -> bool:
    return row.session.is_edited(row.product.enable_parameter)


def _on_set(row: ProductRow, value: bool) -> None:
    row.session.push_edit(row.product.enable_parameter, value)


def _static_tone(row: ProductRow) -> str:
    name = row.product.static_parameter
    return "overridden" if name and row.session.is_edited(name) else "input"


def _static_dirty(row: ProductRow) -> bool:
    name = row.product.static_parameter
    return bool(name and row.session.is_edited(name))


def _static_editable(row: ProductRow) -> bool:
    """Rows with no Static_* parameter at all -- Rain, and any water's
    supplemental instance (Extra RO H2O today; issue #48's documented
    fallback case, extended by issue #85) -- stay read-only; every other
    row's static-ness is a real per-recipe input."""
    return row.product.static_parameter is not None


def _static_set(row: ProductRow, value: bool) -> None:
    row.session.push_edit(row.product.static_parameter, value)


def _field_tone(field: str):
    def tone(row: ProductRow) -> str:
        return ("overridden"
                if row.session.is_product_field_edited(row.product.name, field)
                else "input")
    return tone


def _field_dirty(field: str):
    def dirty(row: ProductRow) -> bool:
        return row.session.is_product_field_edited(row.product.name, field)
    return dirty


def _field_set(field: str):
    def set_(row: ProductRow, value) -> None:
        row.session.push_product_field_edit(row.product.name, field, value)
    return set_


def _minimize_tone(row: ProductRow) -> str:
    """Products with a named Min_* cell (issue #132) resolve like Static_*
    -- an edit lands on the parameter, in the override chain, same as
    _static_tone. The ~40 products with no named cell fall back to
    _field_tone's raw-field editing, unchanged from before this issue."""
    name = row.product.minimize_parameter
    if name:
        return "overridden" if row.session.is_edited(name) else "input"
    return _field_tone("minimize")(row)


def _minimize_dirty(row: ProductRow) -> bool:
    name = row.product.minimize_parameter
    return (row.session.is_edited(name) if name
            else _field_dirty("minimize")(row))


def _minimize_editable(row: ProductRow) -> bool:
    """A product with a named Min_* cell edits that parameter. Otherwise the
    edit lands on the product's own spec file -- which a virtual row (the
    "Extra RO H2O" supplemental-water instance has no data/products file of
    its own) can never save, so it stays read-only."""
    return bool(row.product.minimize_parameter
                or row.session.product_spec(row.product.name))


def _minimize_set(row: ProductRow, value: bool) -> None:
    """Mirrors _static_set for the 10 products with a named Min_* cell --
    editing there would be silently ignored past _build_product's fallback
    once a name exists, exactly like Static_*. Every other product still
    edits its raw (global) minimize field, same as before this issue."""
    name = row.product.minimize_parameter
    if name:
        row.session.push_edit(name, value)
    else:
        row.session.push_product_field_edit(row.product.name, "minimize",
                                            value)


def _parameter_tone(field: str):
    def tone(row: ProductRow) -> str:
        name = getattr(row.product, f"{field}_parameter")
        return "overridden" if name and row.session.is_edited(name) else "input"
    return tone


def _parameter_dirty(field: str):
    return lambda row: bool(getattr(row.product, f"{field}_parameter")
                            and row.session.is_edited(getattr(row.product, f"{field}_parameter")))


def _parameter_editable(field: str):
    """Rows with no named Push_*/Bounce_* parameter (the supplemental-water
    instance, Rain) have nothing to edit through push_edit."""
    return lambda row: bool(getattr(row.product, f"{field}_parameter"))


def _parameter_set(field: str):
    return lambda row, value: row.session.push_edit(
        getattr(row.product, f"{field}_parameter"), value)


def _dose_heat(row: ProductRow) -> float:
    """Warm a dose that cannot actually be measured out -- the straddling
    state the LIMITS ladder exists to clear (0 < dose < dispensing floor)."""
    return 1.0 if row.straddles else 0.0


def _anchor_nutrient(product) -> str | None:
    """The nutrient Rate is a target ppm *for* (Product.anchor), so its
    display precision can key off nutrient identity via nutrients.py's
    shared nutrient_fmt() rather than a magnitude guess (issue #91): Agsil
    16H and Si Tech both anchor on Si and both use the same one-decimal Si
    tier regardless of their very different rate values, which a magnitude
    rule can't explain but nutrient identity does cleanly.

    conditional anchors (NaCl, (NH4)2S2O3) carry a list of cases rather than
    one nutrient; both real conditional products happen to have every case
    land in the same nutrient_fmt tier, so the first case is enough to pick
    the right *format* here even though it isn't which case is active. The
    four water/no-anchor rows fall through to None -- nutrient_fmt(None)
    lands on the trace-element default, harmless since Rate is always 0
    there in practice.
    """
    anchor = product.anchor or {}
    kind = anchor.get("kind")
    if kind == "fixed":
        return anchor.get("nutrient")
    if kind == "conditional":
        cases = anchor.get("cases") or []
        return cases[0]["nutrient"] if cases else None
    return None


def _rate_fmt(row: ProductRow) -> str:
    return nutrient_fmt(_anchor_nutrient(row.product))


def _dose_fmt(row: ProductRow) -> str:
    """Whole units once a row's dispensing
    floor is the mg minimum (Settings.minimum_mg), one decimal for every
    finer floor (mL/quarts/trace). Keyed off each product's real
    unit/is_trace rather than an eyeballed magnitude cutoff (issue #91). The
    old workbook split some trace rows further, into a third ('0.00') tier
    -- e.g. Mo/Cu chelates vs Mn/B/Zn/Fe, all sharing the identical
    minimum_mg_trace floor -- but nothing structural (floor, nutrient, unit)
    explains that split, so it reads as accumulated manual formatting drift
    rather than a rule worth reproducing."""
    return ("{:.0f}" if row.floor == row.formulation.settings.minimum_mg
            else "{:.1f}")


def _share_tone(row: ProductRow) -> str:
    return ("overridden" if row.session.is_edited(row.product.parameter)
            else "input")


def _share_dirty(row: ProductRow) -> bool:
    return row.session.is_edited(row.product.parameter)


def _share_set(row: ProductRow, value: float) -> None:
    """Writes the raw P_<name> parameter, the same dial On?/Static? already
    edit through -- but the WYSIWYG target is the *displayed* percentage
    (row.proportion), not necessarily this raw value itself. For a plain
    product those are the same thing (proportion IS the raw parameter, per
    Formulation._proportions), so `value` is already the raw weight to
    write. For a buffer/acid/base-water member they aren't: the displayed
    share is that raw weight *after* group normalization, so
    Formulation.solve_share is asked for whichever raw weight makes the
    group land `product` on `value` given its sibling(s)' current state,
    and that solved weight -- not `value` itself -- is what gets pushed.
    solve_share no-ops (returns `{parameter: value}`) for a plain product,
    so it's always safe to call; a lone buffer member's in-between share
    comes back with P_Buffer_Total too, pushed together as one undo step.

    A requested share the group's current structure can't reach (e.g. this
    is the sole enabled member on its side of the group, or another static
    member already claims more than the target) raises ValueError; that's
    surfaced via edit_rejected rather than pushed, so the cell stays
    exactly as it was instead of turning orange over a number that
    wouldn't actually produce the requested display."""
    try:
        edits = row.formulation.solve_share(row.product, value, row.parameters)
    except ValueError as exc:
        row.session.edit_rejected.emit(str(exc))
        return
    # Usually one dial; a lone buffer member's in-between share also moves
    # P_Buffer_Total, which must land as one undo step (issue #185).
    row.session.push_edits(edits, f"edit {row.product.name} share")


def _share_tooltip(row: ProductRow) -> str:
    """Two different things share the sheet's one "%" column (AD), and both
    matter for reading it correctly. For buffers/acids/base water it is a
    true group share -- Formulation._proportions normalizes each group to
    sum to 1, so 100% across NaHCO3+KHCO3 means "all buffer"; editing it is
    WYSIWYG (Formulation.solve_share picks whatever raw weight lands the
    group on the typed number, given the sibling member(s)' current state),
    though the group's current structure can make a particular value
    unreachable -- e.g. it's the sole enabled member on its side of the
    group -- in which case the edit is rejected with a status-bar message
    rather than silently written. For every other product (including
    supplemental water, which shares this column but not the base-water
    group's normalization) it is the solver's own dial against that
    product's reference dose (bounds() allows 0..2), so 150% means "half
    again the reference dose" -- it says nothing about the rest of the mix,
    and is already 1:1 WYSIWYG on its own."""
    if row.product.kind in ("buffer", "acid") or row.product.is_base_water:
        return "Share of its group (sums to 100%); editing solves for it"
    return ("Dial against the reference dose "
           f"(100% means {row.product.parameter}=1); not a share of the batch")


# This table intentionally uses one consistent format per nutrient, matching
# the normal workbook format instead of carrying workbook-row-specific
# presentation metadata into Product. The raw-water-analysis tier lives
# alongside Contributions' matching ppm table, nutrient_columns.PPM_DECIMALS.
_PERCENT_COMPOSITION_DECIMALS = {
    **dict.fromkeys(
        ("NH4", "NO3", "Urea", "N", "P2O5", "P", "K2O", "K",
         "Ca", "Mg", "S", "Na", "HCO3", "Cl"),
        1,
    ),
    **dict.fromkeys(("B", "Cu", "Mn", "Zn", "Si"), 2),
    **dict.fromkeys(("Co", "Fe"), 3),
    "Mo": 4,
}


def _composition_fmt(row: ProductRow | CompositionRangeRow,
                     nutrient: str) -> str:
    """The workbook's per-nutrient composition precision for this row.

    A water-kind product's composition dict is raw ppm, not a mass fraction
    (Product.composition's own docstring), so it needs both a different unit
    and a different precision table -- nutrient_columns.ppm_fmt(), the same
    table Contributions' own per-nutrient ppm column uses (issue #91's
    close, 2026-09-14 revision: the two used to diverge). Unknown future
    nutrients retain the old grid default for every other (non-water)
    product: four percentage decimals.
    """
    if row.product.is_water:
        return ppm_fmt(nutrient)
    decimals = _PERCENT_COMPOSITION_DECIMALS.get(nutrient, 4)
    return "{:." + str(decimals) + "%}"


def _display_composition(value: float) -> float | None:
    """Keep true zero composition values visually quiet without changing data."""
    return value if value else None


def _composition_column(nutrient: str) -> ColumnSpec:
    return nutrient_column(
        nutrient, get=lambda r, _n=nutrient: _display_composition(
            r.product.composition.get(_n, 0.0)),
        group="Composition",
        fmt=lambda r, _n=nutrient: _composition_fmt(r, _n),
        tone=lambda r, _n=nutrient: (
            "output" if r.product.composition.get(_n, 0.0) else "plain"),
        tooltip=lambda r, _n=nutrient: (
            f"{r.product.name}'s declared composition (% of mass) -- shown "
            f"as raw ppm for water ingredients" if r.product.is_water else
            f"{r.product.name}'s declared composition, % of mass"))


def _name_tooltip(row: ProductRow) -> str:
    base = row.common_name or row.product.name
    if row.range_expandable:
        return f"{base}\nClick to show or hide the measured low/high analysis."
    return base


# No explicit widths: the grid's initial display-width fit uses each
# column's real header and rendered content -- including a text column's
# longest name/common_name in a loaded recipe -- then retains the result
# through ordinary resets.
# Issue #96: on/static/min/bounce get stretch=False -- a checkbox's natural
# content-fit width never needs to grow, so without this they'd each keep
# soaking up a share of any future window-resize surplus proportional to
# their *current* width, same as every other column. Group band labels
# ("Switches"/"Solver"/...) get their own width floor independent of any
# one column's stretch setting -- see views.py's _ensure_group_widths().
register_columns(PANEL, [
    ColumnSpec(key="name", title="Ingredient", kind="text", tone="plain",
               get=lambda r: r.display_name, tooltip=_name_tooltip),
    ColumnSpec(key="common", title="Common name", kind="text", tone="plain",
               visible=False, get=lambda r: r.common_name),
    ColumnSpec(key="kind", title="Kind", group="Analysis", kind="text",
               tone="plain", visible=False,
               get=lambda r: r.product.kind),

    ColumnSpec(key="purity", title="Purity", group="Analysis",
               kind="percent", fmt="{:.1%}",
               visible=False, get=lambda r: r.purity,
               tooltip=lambda r: ("Declared assay fraction. Edited via "
                                  "\"Edit ingredient...\", not this grid "
                                  "(M15.1).")),
    ColumnSpec(key="density", title="Density (g/mL)", group="Analysis",
               fmt="{:.3f}",
               visible=False, get=lambda r: r.density,
               tooltip=lambda r: ("Documented liquid density, used to "
                                  "correct nutrient/titration math away "
                                  "from the 1 g/mL default. Blank means no "
                                  "sourced figure. Edited via \"Edit "
                                  "ingredient...\", not this grid. "
                                  "Issue #153.")),
    ColumnSpec(key="rate", title="Rate", group="Analysis", fmt=_rate_fmt,
               live=True, get=lambda r: r.rate,
               tooltip=lambda r: "Target ppm for this ingredient's anchor nutrient"),

    ColumnSpec(key="share", title="%", group="Share", kind="percent",
               fmt="{:.1%}", live=True, get=lambda r: r.proportion,
               set=_share_set, dirty=_share_dirty, tone=_share_tone,
               tooltip=_share_tooltip),

    ColumnSpec(key="on", title="On", group="Switches", kind="bool",
               tone=_on_tone, live=True, stretch=False,
               get=lambda r: r.enabled, set=_on_set, dirty=_on_dirty,
               tooltip=lambda r: r.origin_tooltip(r.product.enable_parameter)),
    ColumnSpec(key="static", title="Static", group="Switches", kind="bool",
               tone=_static_tone, get=lambda r: r.static, stretch=False,
               set=_static_set, editable=_static_editable,
               dirty=_static_dirty,
               tooltip=lambda r: (r.origin_tooltip(r.product.static_parameter)
                                  if r.product.static_parameter else
                                  "Pinned; the solver leaves it alone")),

    ColumnSpec(key="qty", title="Qty", group="Dose", fmt=_dose_fmt, live=True,
               heat=_dose_heat, get=lambda r: r.dose,
               tooltip=lambda r: ("Physical quantity dispensed"
                                  + (" -- BELOW the dispensing minimum "
                                     f"({r.floor:g} {r.product.unit})"
                                     if r.straddles else ""))),
    ColumnSpec(key="unit", title="Unit", group="Dose", kind="text",
               tone="plain", get=lambda r: r.product.unit or ""),
    ColumnSpec(key="floor", title="Min", group="Dose", fmt="{:.3f}",
               visible=False, get=lambda r: r.floor,
               tooltip=lambda r: "Dispensing minimum for this unit"),

    ColumnSpec(key="min", title="Min", group="Solver", kind="bool",
               tone=_minimize_tone, get=lambda r: r.minimized,
               set=_minimize_set, editable=_minimize_editable, dirty=_minimize_dirty,
               stretch=False,
               tooltip=lambda r: (r.origin_tooltip(r.product.minimize_parameter)
                                  if r.product.minimize_parameter else
                                  "Included in the minimize pressure")),
    ColumnSpec(key="push", title="Push", group="Solver", fmt="{:.3f}",
               tone=_parameter_tone("push"), get=lambda r: r.formulation.push_value(r.product, r.parameters),
               set=_parameter_set("push"), editable=_parameter_editable("push"), dirty=_parameter_dirty("push"),
               tooltip=lambda r: "Per-ingredient discourage weight"),
    ColumnSpec(key="bounce", title="Bounce", group="Solver", kind="bool",
               tone=_parameter_tone("bounce"), get=lambda r: r.formulation.is_bouncing(r.product, r.parameters),
               set=_parameter_set("bounce"), editable=_parameter_editable("bounce"), dirty=_parameter_dirty("bounce"),
               stretch=False,
               tooltip=lambda r: "Eligible for bounce handling"),
    ColumnSpec(key="trace", title="Trace?", group="Solver", kind="bool",
               tone="plain", visible=False,
               get=lambda r: r.product.is_trace,
               tooltip=lambda r: "Dosed against the trace minimums"),

    *[_composition_column(nutrient) for nutrient in NUTRIENTS],
])


def _product_rows(session: Session, products, panel: str,
                  expanded: set[str] | None,
                  section_row: Callable[[str], SectionRow]) -> list:
    """`products`, already in display order, as grid rows: a heading row
    opening each band, then each product and, when it is expanded, its two
    composition-range rows."""
    if expanded is None:
        expanded = set()
    rows: list = []
    current = None
    for product in products:
        section = _section_for(product)
        if section != current:
            rows.append(section_row(section))
            current = section
        expandable = has_composition_range(product)
        is_expanded = expandable and product.name in expanded
        rows.append(ProductRow(
            session=session, product=product,
            range_expandable=expandable, range_expanded=is_expanded))
        if is_expanded:
            rows.extend(CompositionRangeRow(
                session=session, product=product, endpoint=endpoint,
                panel=panel)
                for endpoint in ("low", "high"))
    return rows


def _composition_section_row(section: str) -> SectionRow:
    # Put every section's composition unit immediately above the nutrient
    # values. Water is stored as raw ppm; all other kinds store composition
    # as a mass fraction.
    unit = "ppm" if section in {"Base water", "Supplementary water"} else "%"
    return SectionRow(section, {"Composition": unit})


def build_rows(session: Session, expanded: set[str] | None = None) -> list:
    """Products in display order, with a heading row opening each band."""
    if session.snapshot is None:
        return []
    return _product_rows(
        session,
        _products_in_display_order(session.snapshot.formulation.products),
        PANEL, expanded, _composition_section_row)


def _flag_scope(row, spec: ColumnSpec) -> tuple:
    key = (row.annotation_key(spec.key)
           if isinstance(row, CompositionRangeRow) else spec.key)
    return "products", row.product.name, key


def _show_context_menu(view, model: SpecTableModel, session: Session, point,
                       edit_requested, new_requested) -> None:
    """"Edit ingredient..." (M5.2, the full-record editor for composition
    and the other fields that don't fit an inline cell -- an embedded tab
    as of issue #98, was a modal dialog) and "New ingredient..." (M5.3)
    share one menu. Same view.customContextMenuRequested pattern the
    Parameters panel already uses. Edit is only enabled over an actual
    product row (a SectionRow, or empty space below the last row, has
    nothing to edit); New is always available -- it doesn't need a row
    clicked on at all.

    `edit_requested` is `IngredientsPanel.edit_ingredient_requested.emit` --
    switching to that tab is app.py's job (it owns the QTabWidget), so this
    only signals the request, same division of labor as
    `save_button`/`export_button` elsewhere in this panel family."""
    index = view.indexAt(point)
    row = model.row_at(index.row()) if index.isValid() else None
    is_product = isinstance(row, ProductRow)
    is_flaggable = isinstance(row, (ProductRow, CompositionRangeRow))

    menu = QMenu(view)
    if isinstance(row, CompositionRangeRow):
        scope = model.flag_scope_at(index.row(), index.column())
        if scope is not None:
            add_flag_actions(menu, view, session, scope)
            menu.exec(view.viewport().mapToGlobal(point))
        return

    edit_action = menu.addAction("Edit ingredient...")
    edit_action.setEnabled(is_product)
    menu.addSeparator()
    new_action = menu.addAction("New ingredient...")

    if is_flaggable:
        scope = model.flag_scope_at(index.row(), index.column())
        if scope is not None:
            menu.addSeparator()
            add_flag_actions(menu, view, session, scope)

    chosen = menu.exec(view.viewport().mapToGlobal(point))

    if chosen is edit_action:
        edit_requested(row.product.name)
    elif chosen is new_action:
        new_requested()


class IngredientsPanel(QWidget):
    """Issue #98: `build()`'s returned widget needs to carry a real signal
    so app.py can wire the grid's right-click "Edit ingredient..." to the
    (now embedded, not modal) editor tab -- a one-line subclass rather than
    a bare QWidget, otherwise identical."""

    edit_ingredient_requested = Signal(str)
    new_ingredient_requested = Signal()


@panel(key=PANEL, title="Ingredients", order=10)
def build(session: Session) -> QWidget:
    widget = IngredientsPanel()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    # M12.4: "Save ingredient changes..." used to live on the rail, with no
    # visual connection to the grid it saves -- moved here, a small toolbar
    # row above the grid, next to where the right-click menu already lives
    # conceptually. The button's own logic (Session.save_product_edits,
    # QMessageBox feedback, the status bar) stays MainWindow's job -- this
    # panel only builds(session), it has no statusBar() -- so the button is
    # exposed as widget.save_button for app.py's panel loop to wire up and
    # enable/disable, the same way _build_rail() used to.
    toolbar = QHBoxLayout()
    toolbar.setContentsMargins(0, 0, 0, 4)
    save_button = QPushButton("Save ingredient changes...")
    save_button.setEnabled(False)
    save_button.setToolTip(
        "Write pending purity/push/bounce/minimize edits to "
        "products/<slug>.json in the data folder.")
    toolbar.addWidget(save_button)
    toolbar.addStretch(1)
    supplementary_water_acid_check = QCheckBox(
        "Include supplementary water in acid calculation")
    supplementary_water_acid_check.setObjectName("supplementaryWaterAcidCheck")
    supplementary_water_acid_check.setEnabled(False)
    supplementary_water_acid_check.setChecked(False)
    supplementary_water_acid_check.setToolTip(
        "Controls acid and pH dosing only. Supplementary-water nutrients "
        "and final-volume dilution remain included in formulation totals "
        "in either setting.")
    toolbar.addWidget(supplementary_water_acid_check)
    # Issue #108: a second, independent opt-in sibling -- gates the
    # buffer/nutrient-band side of the math instead of acid/pH dosing.
    supplementary_water_buffer_check = QCheckBox(
        "Include supplementary water in buffer calculation")
    supplementary_water_buffer_check.setObjectName("supplementaryWaterBufferCheck")
    supplementary_water_buffer_check.setEnabled(False)
    supplementary_water_buffer_check.setChecked(False)
    supplementary_water_buffer_check.setToolTip(
        "Controls the HCO3 band, toxicity check, and buffer dosing basis "
        "only. Every other nutrient, and this water's own dilution "
        "contribution, remain included in formulation totals in either "
        "setting.")
    toolbar.addWidget(supplementary_water_buffer_check)
    layout.addLayout(toolbar)
    widget.save_button = save_button
    widget.supplementary_water_acid_check = supplementary_water_acid_check
    widget.supplementary_water_buffer_check = supplementary_water_buffer_check

    def sync_supplementary_water_acid_check() -> None:
        """Reflect session state without manufacturing undo commands."""
        snapshot = session.snapshot
        enabled = snapshot is not None
        checked = bool(snapshot.parameters.get(
            SUPPLEMENTARY_WATER_ACID_PARAMETER, False)) if snapshot else False
        with QSignalBlocker(supplementary_water_acid_check):
            supplementary_water_acid_check.setEnabled(enabled)
            supplementary_water_acid_check.setChecked(checked)

    def sync_supplementary_water_buffer_check() -> None:
        """Reflect session state without manufacturing undo commands."""
        snapshot = session.snapshot
        enabled = snapshot is not None
        checked = bool(snapshot.parameters.get(
            SUPPLEMENTARY_WATER_BUFFER_PARAMETER, False)) if snapshot else False
        with QSignalBlocker(supplementary_water_buffer_check):
            supplementary_water_buffer_check.setEnabled(enabled)
            supplementary_water_buffer_check.setChecked(checked)

    supplementary_water_acid_check.toggled.connect(
        lambda checked: session.push_edit(
            SUPPLEMENTARY_WATER_ACID_PARAMETER, bool(checked)))
    supplementary_water_buffer_check.toggled.connect(
        lambda checked: session.push_edit(
            SUPPLEMENTARY_WATER_BUFFER_PARAMETER, bool(checked)))

    expanded: set[str] = set()
    model = SpecTableModel(
        lambda: build_rows(session, expanded), lambda: columns_for(PANEL), session,
        flag_scope=_flag_scope)
    view = make_grid(model, panel_key=PANEL)
    install_row_expansion(view, model, expanded)
    view.setContextMenuPolicy(Qt.CustomContextMenu)
    view.customContextMenuRequested.connect(
        lambda point: _show_context_menu(
            view, model, session, point,
            widget.edit_ingredient_requested.emit,
            widget.new_ingredient_requested.emit))
    layout.addWidget(view)

    # A new chain can change the row *set*, so rebuild; a new snapshot only
    # moves values, and rows read through the session, so a repaint is
    # enough -- and it keeps scroll position and selection where they were.
    def _rebuild() -> None:
        model.rebuild()
        sync_supplementary_water_acid_check()
        sync_supplementary_water_buffer_check()

    def _refresh() -> None:
        model.refresh_all()
        sync_supplementary_water_acid_check()
        sync_supplementary_water_buffer_check()

    bind_tab_refresh(widget, session, rebuild=_rebuild, settled=_refresh,
                     live=model.refresh_live, annotations=model.refresh_all)  # M10
    sync_supplementary_water_acid_check()
    sync_supplementary_water_buffer_check()
    return widget
