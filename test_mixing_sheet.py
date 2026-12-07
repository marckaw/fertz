"""
M14.2: mixing_category/mixing_sort_key -- the physical mixing order for the
EXPORT mixing sheet (see docs/gui-plan.md's M14.2
and app.py's _mixing_rows). No live solve here (CLAUDE.md's
concurrent-solves rule doesn't apply -- Formulation.load() alone runs no
_search), just Formulation.load() against real data/, matching the pattern
test_gui_reconstructions.py already uses.

Every check below is identity/composition-based on purpose (never worksheet
coordinates -- those drift as the sheet/data tree change) -- see the plan's
own reasoning for why Product.is_base_water/is_supplemental_water (issue
#85's data-driven flags) and the "Si" composition-key check were chosen
over row ranges or a hand-maintained name list.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

# This module builds the Doses widget to cover its export control; run it
# headlessly just like the GUI smoke checks documented in views.py.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from fertz.paths import data_dir
from fertz import Formulation
from fertz.recipes import resolve_chain
from fertz_gui.app import MainWindow
from fertz_gui.columns import ColumnSpec, columns_for
from fertz_gui.mixing_sheet import (
    mixing_category, mixing_sort_key, render_mixing_html,
)
from fertz_gui.panels.doses import PANEL as DOSES_PANEL
from fertz_gui.panels.doses import build as build_doses_panel
from fertz_gui.panels.doses import build_rows as build_dose_rows
from fertz_gui.session import Session
from fertz_gui.views import _redistribute_surplus


def _products_by_name(chain: tuple[str, ...]) -> dict:
    formulation = Formulation.load(data_dir(), overrides=chain)
    return {p.name: p for p in formulation.products}


def test_base_water_sorts_before_supplementary_water() -> None:
    """Checks the real is_base_water/is_supplemental_water flags directly
    (not a hardcoded expected-name list here), so this test can't drift
    from the same source the code itself now reads."""
    products = _products_by_name(resolve_chain(data_dir(), "LEAFY-100-ACID"))
    base = [p for p in products.values() if p.is_base_water]
    supplemental = [p for p in products.values() if p.is_supplemental_water]
    assert base, "expected at least one base-water product in the formulation"
    assert supplemental, "expected at least one supplemental-water product"
    for product in base:
        assert mixing_category(product) == 0, product.name
    for product in supplemental:
        assert mixing_category(product) == 7, product.name


def test_silicon_products_classify_by_composition_not_name() -> None:
    products = _products_by_name(resolve_chain(data_dir(), "LEAFY-100-ACID"))
    for name in ("Agsil 16H", "Si Tech"):
        assert name in products, f"expected product {name!r} in the formulation"
        assert "Si" in products[name].composition
        assert mixing_category(products[name]) == 2, name


def test_category_order_matches_buffer_before_acid_before_solid() -> None:
    chain = resolve_chain(data_dir(), "LEAFY-100-ACID")
    products = _products_by_name(chain)
    buffer = next(p for p in products.values() if p.kind == "buffer")
    acid = next(p for p in products.values() if p.kind == "acid")
    solid = next(p for p in products.values()
                 if p.kind == "product" and not p.is_liquid and not p.is_trace
                 and p.composition.get("Si", 0) <= 0)
    assert mixing_sort_key(buffer, 1.0) < mixing_sort_key(acid, 1.0)
    assert mixing_sort_key(acid, 1.0) < mixing_sort_key(solid, 1.0)


def test_calcium_bearing_solids_sort_last_among_solids() -> None:
    chain = resolve_chain(data_dir(), "LEAFY-100-ACID")
    products = _products_by_name(chain)
    is_plain_solid = lambda p: (p.kind == "product" and not p.is_liquid
                                 and not p.is_trace and p.composition.get("Si", 0) <= 0)
    calcium_solid = next(p for p in products.values()
                          if is_plain_solid(p) and p.composition.get("Ca", 0) > 0)
    non_calcium_solid = next(p for p in products.values()
                              if is_plain_solid(p) and p.composition.get("Ca", 0) <= 0)
    # Same (large) dose for both, so only the Ca-bearing tiebreak decides order.
    assert mixing_sort_key(non_calcium_solid, 10.0) < mixing_sort_key(calcium_solid, 10.0)


def test_dose_descending_within_a_category() -> None:
    chain = resolve_chain(data_dir(), "LEAFY-100-ACID")
    products = _products_by_name(chain)
    buffer = next(p for p in products.values() if p.kind == "buffer")
    assert mixing_sort_key(buffer, 5.0) < mixing_sort_key(buffer, 1.0)


def test_doses_show_product_and_common_name_with_compact_unit() -> None:
    session = Session()
    session.load(list(resolve_chain(data_dir(), "LEAFY-100-ACID")))
    columns = columns_for(DOSES_PANEL)
    assert [column.title for column in columns] == [
        "Order", "Product", "Common name", "Qty", "Unit",
        "Density (g/mL)", "Worst low", "Worst high", "RSS low", "RSS high",
        "%",
    ]

    common = next(column for column in columns if column.key == "common")
    unit = next(column for column in columns if column.key == "unit")
    density = next(column for column in columns if column.key == "density")
    rows = {row.product.name: row for row in build_dose_rows(session)}
    assert common.get(rows["KNO3"]) == "Saltpeter"
    assert common.get(rows["Agsil 16H"]) == ""
    assert unit.stretch is False
    assert density.visible is False
    assert all(column.stretch for column in columns if column.key != "unit")


def test_doses_export_button_tracks_snapshot() -> None:
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_doses_panel(session)
    button = panel.export_button

    assert button.text() == "Export mixing sheet"
    assert not button.isEnabled()

    session.load(list(resolve_chain(data_dir(), "LEAFY-100-ACID")))
    app.processEvents()
    assert button.isEnabled()


def test_mixing_rows_keep_canonical_and_common_names_in_doses_order() -> None:
    session = Session()
    session.load(list(resolve_chain(data_dir(), "LEAFY-100-ACID")))
    rows = MainWindow._mixing_rows(SimpleNamespace(session=session))
    by_name = {row["name"]: row for row in rows}

    assert by_name["KNO3"]["common_name"] == "Saltpeter"
    assert by_name["Agsil 16H"]["common_name"] == ""
    assert [row["name"] for row in rows] == [
        row.product.name for row in build_dose_rows(session)
    ]


def test_mixing_rows_carry_acid_band_and_stages() -> None:
    """Issue #198: the acid row carries its dose band; the export passes the
    staged additions; both rescale with the multiplier client-side."""
    session = Session()
    session.load(list(resolve_chain(data_dir(), "SUCCZ-60")))
    result = session.snapshot.result
    rows = MainWindow._mixing_rows(SimpleNamespace(session=session))
    by_name = {row["name"]: row for row in rows}
    band = result.acid_dose_band["H2SO4 (60.3%)"]
    assert by_name["H2SO4 (60.3%)"]["band"] == {
        key: band[key] for key in ("worst_low", "worst_high", "rss_low",
                                   "rss_high")}
    assert all("band" not in row for name, row in by_name.items()
               if name != "H2SO4 (60.3%)")

    stages = result.acid_dose_stages
    rendered = render_mixing_html(rows, title="t", stages=stages)
    assert "<h2>Acid staging</h2>" in rendered
    assert ("<th>pH now</th><th>pH rested</th><th>pH air</th>") in rendered
    assert "after 90% of the CO2 exchange" in rendered
    unresolved = [{**stages[0], "predicted_pH_fresh": None}]
    assert '<td class="ph fresh">?</td>' in render_mixing_html(
        rows, title="t", stages=unresolved)
    assert rendered.count('<tr class="stage">') == len(stages)
    for stage in stages:
        assert f'>{stage["label"]}</td>' in rendered
        # Issue #203: fresh, rested and air pH, in that column order.
        assert (f'<td class="ph fresh">{stage["predicted_pH_fresh"]:.2f}</td>'
                f'<td class="ph rested">{stage["predicted_pH"]:.2f}</td>'
                f'<td class="ph air">{stage["predicted_pH_air"]:.2f}</td>'
                ) in rendered
        for qty in stage["add"].values():
            assert f'data-qty="{float(qty)}"' in rendered
    assert f'<span data-qty="{float(band["worst_high"])}"></span>' in rendered
    # Stage ticks continue after the ingredient rows' keys.
    assert f'data-key="{len(rows)}"' in rendered
    assert "Acid staging" not in render_mixing_html(rows, title="t")


def test_mixing_html_renders_and_escapes_both_name_columns() -> None:
    rendered = render_mixing_html([
        {
            "name": "A&B <product>",
            "common_name": 'Friendly "name" & more',
            "qty": 1.25,
            "unit": "mL",
        },
        {"name": "No alias", "qty": 2, "unit": "mg"},
    ])

    assert "<th>Product</th><th>Common name</th>" in rendered
    assert '<td class="name">A&amp;B &lt;product&gt;</td>' in rendered
    assert ('<td class="common-name">Friendly &quot;name&quot; &amp; more</td>'
            in rendered)
    assert '<td class="common-name"></td>' in rendered
    assert '<tr data-qty="1.25">' in rendered
    assert '<td class="unit">mL</td>' in rendered
    assert "A&B <product>" not in rendered
    assert 'Friendly "name" & more' not in rendered


def test_mixing_html_shows_predicted_ec() -> None:
    """Issue #169: the EC line sits under the title, outside the rescaled
    quantities; without an EC the page is unchanged."""
    rows = [{"name": "KNO3", "qty": 1.0, "unit": "g"}]
    ec = {"low": 0.98, "avg": 1.05, "high": 1.12}
    rendered = render_mixing_html(rows, title="t", ec=ec)
    assert ('<p class="note ec">EC (77 \u00b0F): 1.05 mS/cm (low water 0.98, '
            'high water 1.12)</p>') in rendered
    assert rendered.index('class="note ec"') < rendered.index('id="mult"')
    assert "note ec" not in render_mixing_html(rows, title="t")


def test_non_stretch_column_keeps_content_or_manual_width() -> None:
    class FakeViewport:
        def __init__(self, width):
            self._width = width

        def width(self):
            return self._width

    class FakeView:
        def __init__(self, widths, viewport_width):
            self.widths = dict(enumerate(widths))
            self._viewport = FakeViewport(viewport_width)

        def isColumnHidden(self, column):
            return False

        def columnWidth(self, column):
            return self.widths[column]

        def setColumnWidth(self, column, width):
            self.widths[column] = width

        def viewport(self):
            return self._viewport

        def horizontalHeader(self):
            # _redistribute_surplus now checks whether the view uses the
            # grouped-header implementation before applying its group-label
            # width floor.  This small layout double has no header/groups.
            return None

    class FakeModel:
        def __init__(self, columns):
            self.columns = columns

        def columnCount(self):
            return len(self.columns)

        def column_at(self, column):
            return self.columns[column]

    model = FakeModel([
        ColumnSpec("product", "Product", get=lambda row: row),
        ColumnSpec("unit", "Unit", get=lambda row: row, stretch=False),
        ColumnSpec("qty", "Qty", get=lambda row: row),
    ])
    state = {"redistributing": False}

    content_fit = FakeView([100, 40, 60], 400)
    _redistribute_surplus(content_fit, model, state)
    assert content_fit.widths[1] == 40
    assert sum(content_fit.widths.values()) == 400

    manually_widened = FakeView([100, 90, 60], 450)
    _redistribute_surplus(manually_widened, model, state)
    assert manually_widened.widths[1] == 90
    assert sum(manually_widened.widths.values()) == 450


if __name__ == "__main__":
    test_base_water_sorts_before_supplementary_water()
    test_silicon_products_classify_by_composition_not_name()
    test_category_order_matches_buffer_before_acid_before_solid()
    test_calcium_bearing_solids_sort_last_among_solids()
    test_dose_descending_within_a_category()
    test_doses_show_product_and_common_name_with_compact_unit()
    test_doses_export_button_tracks_snapshot()
    test_mixing_rows_keep_canonical_and_common_names_in_doses_order()
    test_mixing_rows_carry_acid_band_and_stages()
    test_mixing_html_renders_and_escapes_both_name_columns()
    test_mixing_html_shows_predicted_ec()
    test_non_stretch_column_keeps_content_or_manual_width()
    print("all mixing_sheet tests passed")
