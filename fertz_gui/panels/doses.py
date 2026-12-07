"""
The at-a-glance dose list -- what's actually in the bucket, and nothing else.

The Ingredients tab shows every row, on or off, with the full control strip;
this one keeps the original GUI's narrower promise -- only what's dispensed,
sorted, with its product/common names, quantity, unit and share -- for the
quick glance the user described wanting from the ingredient list.
"""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from fertz import impurities

from ..columns import ColumnSpec, columns_for, register_columns
from ..mixing_sheet import mixing_category, mixing_sort_key
from ..registry import panel
from ..rows import ProductRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, make_grid

PANEL = "doses"

# mixing_category()'s 8 buckets, in the order they mix (see that function's
# own docstring for the reasoning behind each one).
_CATEGORY_LABELS = {
    0: "Water", 1: "Buffer", 2: "Silicon", 3: "Acid",
    4: "Trace", 5: "Liquid", 6: "Solid", 7: "Water (extra)",
}

_BAND_TIPS = {
    "worst": ("Acid dose band, worst case (issue #198): every proton-source "
              "range at its adverse end at once, over the stock-strength "
              "range. Raw dose before the dispensing minimum. Details and "
              "staged dosing are on the pH model tab."),
    "rss": ("Acid dose band, root-sum-square (issue #198): one-at-a-time "
            "dose deltas combined per side, ranges treated as independent. "
            "Raw dose before the dispensing minimum."),
}


def _acid_band(row, key: str) -> float | None:
    band = row.snapshot.result.acid_dose_band.get(row.product.name)
    return None if band is None else band[key]


# No explicit pixel widths -- the grid's initial display-width fit uses the
# real rendered data. Unit alone opts out of surplus growth so it stays at
# that content-fit width by default; users can still drag-resize it.
register_columns(PANEL, [
    # M16.1: reuses mixing_sheet.py's mixing_category/mixing_sort_key
    # verbatim -- the same ordering app.py's EXPORT handler sorts the
    # mixing sheet by, so "sort by mixing order" here and "what EXPORT
    # produces" can never drift apart into two hand-maintained copies.
    ColumnSpec(key="order", title="Order", kind="text", tone="plain",
               get=lambda r: _CATEGORY_LABELS[mixing_category(r.product)],
               sort_key=lambda r: mixing_sort_key(r.product, r.dose),
               tooltip=lambda r: "Physical mixing order (matches the EXPORT mixing sheet)"),
    ColumnSpec(key="name", title="Product", kind="text", tone="plain",
               get=lambda r: r.product.name,
               tooltip=lambda r: impurities.describe(r.product) or ""),
    ColumnSpec(key="common", title="Common name", kind="text", tone="plain",
               get=lambda r: r.common_name),
    ColumnSpec(key="qty", title="Qty", fmt="{:.3f}", live=True, get=lambda r: r.dose),
    ColumnSpec(key="unit", title="Unit", kind="text", tone="plain",
               stretch=False, get=lambda r: r.product.unit or ""),
    ColumnSpec(key="density", title="Density (g/mL)", fmt="{:.3f}",
               visible=False, get=lambda r: r.density,
               tooltip=lambda r: ("Documented liquid density used to "
                                  "correct nutrient/titration math away "
                                  "from the 1 g/mL default. Issue #153.")),
    # Issue #198: an acid's dose band (blank for every other product).
    ColumnSpec(key="worst_low", title="Worst low", fmt="{:.3f}",
               get=lambda r: _acid_band(r, "worst_low"),
               tooltip=lambda r: _BAND_TIPS["worst"]),
    ColumnSpec(key="worst_high", title="Worst high", fmt="{:.3f}",
               get=lambda r: _acid_band(r, "worst_high"),
               tooltip=lambda r: _BAND_TIPS["worst"]),
    ColumnSpec(key="rss_low", title="RSS low", fmt="{:.3f}",
               get=lambda r: _acid_band(r, "rss_low"),
               tooltip=lambda r: _BAND_TIPS["rss"]),
    ColumnSpec(key="rss_high", title="RSS high", fmt="{:.3f}",
               get=lambda r: _acid_band(r, "rss_high"),
               tooltip=lambda r: _BAND_TIPS["rss"]),
    ColumnSpec(key="share", title="%", kind="percent", fmt="{:.2%}",
               live=True, get=lambda r: r.proportion,
               tooltip=lambda r: (
                   "post-normalization proportion (Result.proportions): the "
                   "group-normalized share for buffers, acids and base "
                   "water, the product's own proportion otherwise -- not a "
                   "mass or volume fraction of the batch")),
])


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []
    rows = [ProductRow(session=session, product=product)
            for product in session.snapshot.formulation.products]
    active = [row for row in rows if row.dose]
    # Default order matches the "order" column's own sort_key (M16.1), so
    # the grid opens already in EXPORT's mixing order; any header click
    # overrides this until the next rebuild re-applies it (views.make_grid).
    active.sort(key=lambda row: mixing_sort_key(row.product, row.dose))
    return active


@panel(key=PANEL, title="Doses", order=15)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("doses", row.product.name, spec.key))
    view = make_grid(model, panel_key=PANEL, sortable=True)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view)

    export_button = QPushButton("Export mixing sheet")
    export_button.setEnabled(False)
    export_button.setToolTip(
        "Send the mixing sheet (checkbox + Qty per active ingredient, one "
        "multiplier) and a full parameter/result snapshot for the currently "
        "displayed formulation to plantz's Fertilizer tab.")
    export_button.setProperty("enabled_tooltip", export_button.toolTip())
    widget.post_available = True  # MainWindow clears it while plantz posting is off
    layout.addWidget(export_button)
    # MainWindow owns the actual export operation because it posts to
    # plantz and reports errors/status. Expose the panel-owned button
    # for that one connection when the registry builds the workspace.
    widget.export_button = export_button

    # Which products are active can change between evaluations, so this one
    # rebuilds on every new snapshot rather than just repainting.
    def _rebuild() -> None:
        model.rebuild()
        export_button.setEnabled(
            session.snapshot is not None and widget.post_available)

    bind_tab_refresh(widget, session, rebuild=_rebuild, settled=_rebuild,
                     live=model.refresh_live, annotations=model.refresh_all)
    return widget
