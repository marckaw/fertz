"""
Ingredient x nutrient ppm contribution grid (M6, closes the gap M8.0's
`ProductRow.ppm()` fix deliberately deferred -- see that method's own
docstring). One row per product, one column per nutrient, average-water
basis (the same basis `NutrientRow`'s "Avg" column and `Result.ppm` use).

Reuses the ingredient grid's own section bands and display-order helper
(`fertz_gui.panels.ingredients`) rather than declaring a second copy of the
same presentation metadata.

Every cell reads through `ProductRow.contribution()`, which prefers the
real per-product figure the model actually accumulated
(`Result.contributions`, populated whenever the snapshot came from an
evaluate(breakdown=True) call -- every plain evaluate) and falls back to
`ProductRow.ppm()`'s reconstruction -- its two documented residuals
(acid-borne P2O5/S under-attribution; a zeroed sub-floor dose) included --
only for a Result with none, which today means only a streamed mid-solve
tick (Progress.result, built from the solver's own per-generation
evaluate(breakdown=False) calls). The "Basis" column says which one a given
row is currently showing, so that's visible rather than silently assumed.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QVBoxLayout, QWidget,
)

from ..columns import ColumnSpec, columns_for, register_columns
from ..nutrient_columns import NUTRIENTS, nutrient_column, ppm_fmt
from ..registry import panel
from ..rows import (
    CompositionRangeRow, ProductRow, SectionRow, has_composition_range,
)
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, install_row_expansion, make_grid
from .ingredients import _products_in_display_order, _section_for

PANEL = "contributions"


def _basis(row: ProductRow) -> str:
    return ("breakdown" if row.snapshot.result.contributions is not None
            else "reconstructed")


def _display_contribution(ppm: float) -> float | None:
    """Keep true zero contributions visually quiet without changing data."""
    return ppm if ppm else None


def _product_tooltip(row: ProductRow) -> str:
    if row.range_expandable:
        return "Click to show or hide this water source's low/high contribution."
    return row.product.name


def _nutrient_column(nutrient: str) -> ColumnSpec:
    # M9.3: "avg water" dropped from the band label -- it's the module's
    # own documented default basis (docstring above) and already restated
    # per-cell in the tooltip below, so the band doesn't need to carry it
    # too. M9.5's per-nutrient fmt (nutrient_columns.ppm_fmt(), issue #91's
    # 2026-09-14 revision -- shared with Ingredients' own water-composition
    # column rather than nutrients.py's separate nutrient_fmt()) is enough
    # on its own -- the grid's initial display-width fit uses whatever that
    # fmt actually renders, no separate width table needed (M9.4).
    #
    # tone: light green only when this product actually contributes to
    # this nutrient -- a bare "output" tone (the ColumnSpec default) used
    # to paint every cell in every nutrient column regardless of value.
    return nutrient_column(
        nutrient, get=lambda r, _n=nutrient: _display_contribution(
            r.contribution(_n)),
        group="Contribution (ppm)", fmt=ppm_fmt(nutrient),
        tone=lambda r, _n=nutrient: "output" if r.contribution(_n) else "plain",
        live=True,
        tooltip=lambda r, _n=nutrient: (
            f"{r.product.name}'s own contribution to {_n}, average water"))


register_columns(PANEL, [
    ColumnSpec(key="product", title="Ingredient", kind="text", tone="plain",
               get=lambda r: r.display_name, tooltip=_product_tooltip),
    ColumnSpec(key="pct", title="%", kind="percent", fmt="{:.2%}", live=True,
               get=lambda r: r.snapshot.result.proportions.get(
                   r.product.name, 0.0),
               tooltip=lambda r: (
                   "post-normalization proportion (Result.proportions): the "
                   "group-normalized share for buffers, acids and base "
                   "water, the product's own proportion otherwise -- not a "
                   "mass or volume fraction of the batch")),
    ColumnSpec(key="dose", title="Dose", fmt="{:.3f}", live=True,
               get=lambda r: r.dose,
               tooltip=lambda r: "physical quantity dispensed (Result.doses)"),
    ColumnSpec(key="basis", title="Basis", kind="text", tone="plain",
               live=True, get=_basis,
               tooltip=lambda r: (
                   "breakdown: the model's own recorded per-product figure. "
                   "reconstructed: ppm()'s inversion of the dose -- happens "
                   "only mid-solve, and undercounts acid-borne nutrients "
                   "(P2O5, S) plus any product currently zeroed by a "
                   "sub-floor minimum -- see ProductRow.ppm()'s docstring")),
    *[_nutrient_column(nutrient) for nutrient in NUTRIENTS],
])


def build_rows(session: Session, *, only_nonzero: bool = False,
               expanded: set[str] | None = None) -> list:
    """Products in display order, with a heading row opening each band --
    identical grouping to the Ingredients panel's own build_rows, minus the
    editing-specific columns that don't belong on a read-only grid.

    `only_nonzero`: skip any product currently at zero share of the batch
    (the "pct" column below, Result.proportions) -- a section whose every
    product gets filtered out this way still gets its heading row; that
    costs nothing and keeps the reader oriented."""
    if session.snapshot is None:
        return []

    if expanded is None:
        expanded = set()
    rows: list = []
    current = None
    for product in _products_in_display_order(
            session.snapshot.formulation.products):
        if (only_nonzero and
                session.snapshot.result.proportions.get(product.name, 0.0) == 0.0):
            continue
        section = _section_for(product)
        if section != current:
            rows.append(SectionRow(section))
            current = section
        expandable = has_composition_range(product)
        is_expanded = expandable and product.name in expanded
        rows.append(ProductRow(
            session=session, product=product,
            range_expandable=expandable, range_expanded=is_expanded))
        if is_expanded:
            rows.extend(CompositionRangeRow(
                session=session, product=product, endpoint=endpoint,
                panel=PANEL)
                for endpoint in ("low", "high"))
    return rows


def _flag_scope(row, spec: ColumnSpec) -> tuple:
    key = (row.annotation_key(spec.key)
           if isinstance(row, CompositionRangeRow) else spec.key)
    return "contributions", row.product.name, key


@panel(key=PANEL, title="Contributions", order=35)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    toolbar = QHBoxLayout()
    toolbar.setContentsMargins(0, 0, 0, 4)
    only_nonzero_check = QCheckBox("Show only non-zero % rows")
    only_nonzero_check.setToolTip(
        "Hide products currently at zero share of the batch "
        "(Result.proportions).")
    toolbar.addWidget(only_nonzero_check)
    toolbar.addStretch(1)
    layout.addLayout(toolbar)

    expanded: set[str] = set()
    model = SpecTableModel(
        lambda: build_rows(
            session, only_nonzero=only_nonzero_check.isChecked(),
            expanded=expanded),
        lambda: columns_for(PANEL), session, flag_scope=_flag_scope)
    view = make_grid(model, panel_key=PANEL)
    install_row_expansion(view, model, expanded)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view)

    def _on_snapshot_changed() -> None:
        # Ordinarily a new snapshot only moves values in place (rows read
        # through the session, so refresh_all is enough) -- but with the
        # filter active, a new snapshot can also change *which* products
        # are at zero share, so the row set itself needs to follow.
        if only_nonzero_check.isChecked():
            model.rebuild()
        else:
            model.refresh_all()

    only_nonzero_check.toggled.connect(model.rebuild)
    bind_tab_refresh(widget, session, rebuild=model.rebuild,
                     settled=_on_snapshot_changed, live=model.refresh_live,
                     annotations=model.refresh_all)
    return widget
