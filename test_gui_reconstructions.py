"""
Checks for fertz_gui's own display-layer arithmetic -- values the GUI derives
that the model itself never returns, so model-layer tests that compare directly
against Formulation/Result would never catch a wrong reconstruction.

Kept separate from test_paths.py rather than folded into it: this file's
subject is fertz_gui/, not fertz/, and the two evolve independently.

    python test_gui_reconstructions.py
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, QRect, Qt, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtGui import QFontMetrics, QImage  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox,
    QLabel, QListWidget, QPlainTextEdit, QPushButton, QStyle, QStyleOptionViewItem,
    QTableView,
)

from fertz.paths import data_dir
from fertz import Formulation
from fertz.model import CarbonateStressCase
from fertz.parameters import ParameterSet
from fertz.recipes import (ProportionLeakError, SOLVED_BENCHMARK_NAMES,
                           chains as recipe_chains, resolve_chain,
                           solved_result_overrides, solved_snapshot_path,
                           solved_snapshot_payload, write_override_layer,
                           write_solved_snapshot)
from fertz_gui.app import MainWindow, _layer_save_payload, _percent_of_ideal
from fertz_gui.columns import ColumnSpec, columns_for
from fertz_gui import flags as gui_flags
from fertz_gui.flag_dialog import FlagDialog
from fertz_gui.panels.contributions import (
    _display_contribution,
    _flag_scope as contribution_flag_scope,
    build as build_contribution_panel,
    build_rows as build_contribution_rows,
)
from fertz_gui.panels.ingredient_editor import (
    IngredientEditorPanel, RateExpressionEditor,
    build as build_ingredient_editor_panel,
)
from fertz_gui.panels.ingredients import (
    SECTION_ORDER,
    _composition_fmt,
    _display_composition,
    _flag_scope as ingredient_flag_scope,
    _section_for,
    build as build_ingredients_panel,
    build_rows as build_ingredient_rows,
)
from fertz_gui.panels.edit_ratio import EditRatioDialog
from fertz_gui.panels.notes import build as build_notes_panel
from fertz_gui.panels import nutrients as nutrients_panel
from fertz_gui.save_layer_dialog import SaveLayerDialog
from fertz_gui.panels.parameters import build as build_parameters_panel
from fertz_gui.panels.parameters import build_rows as build_parameter_rows
from fertz_gui.panels.parameters import PANEL as PARAMETERS_PANEL
from fertz_gui.panels.parameters import FALLBACK
from fertz.solver import Driver, SLOPE_DISPLAY_SCALE, SolveLog
from fertz_gui.panels.ratios import (
    build as build_ratio_panel,
    build_rows as build_ratio_rows,
    npk_summary,
    edta_summary,
)
from fertz_gui.panels.doses import build as build_doses_panel
from fertz_gui.panels.ph_model import build as build_ph_panel
from fertz_gui.evidence_view import evidence_blocks, has_evidence, render_html
from fertz_gui.panels.ph_model import build_rows as build_ph_rows
from fertz_gui.panels import score as score_panel
from fertz_gui.panels.score import build as build_score_panel
from fertz_gui.panels.toxic import build_rows as build_toxic_rows
from fertz_gui.progress_chart import (
    _AXIS_LEFT, _MARGIN, _RateCanvas, _axis_left_margin, _format_elapsed,
    _y_axis_ticks,
)
from fertz_gui.rows import (
    PHRow, ParameterRow, ProductRow, RatioRow, SectionRow,
    CompositionRangeRow, _is_furniture, has_composition_range,
)
from fertz_gui.session import Session
from fertz_gui.snapshot import ProgressSample, Snapshot
from fertz_gui.delegates import EditorDelegate
from fertz_gui.tablemodel import SpecTableModel
from fertz_gui.tab_refresh import TabRefreshGate
from fertz_gui.views import install_row_expansion, make_grid
from fertz_gui.widgets import ComboBox, _is_wslg, configure_qt_platform, wslg_fill_rect

# The five saved recipes and their real chains, derived rather than spelled
# out -- a hand-written copy of this dict here (and in test_paths.py, and in
# test_evaluate_batch.py) silently went stale the moment issue #47 gave
# LEAFY-100 and SUCCZ-60-ACID-XTRAZ residual layers they hadn't had before,
# and a chain missing its residual now loads every dose at zero.
CHAINS = recipe_chains(data_dir())

TIGHT_TOLERANCE = 0.005


def run(name: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'ok  ' if condition else 'FAIL'} {name}"
          + (f"   {detail}" if detail else ""))
    return condition


def check_wslg_combo_popup_workaround() -> bool:
    """Issue #64: select the XWayland workaround only for real WSLg, and
    exercise its resize-before-hide path independently of the offscreen QPA.

    Offscreen faithfully covers the combo box's internal selection state but
    has no compositor surface to ghost.  The forced subclass below makes the
    resize sequence inspectable without pretending offscreen is WSLg; the
    final visual assertion remains the manual WSLg smoke test.
    """
    print("WSLg combo popup workaround (issue #64)")
    ok = True

    wslg = {
        "WSL_DISTRO_NAME": "Ubuntu-24.04",
        "DISPLAY": ":0",
        "WAYLAND_DISPLAY": "wayland-0",
    }
    ok &= run("WSLg detection accepts WSL + both displays",
              _is_wslg(wslg, system="Linux", release="6.18.33-microsoft"))
    ok &= run("plain Linux is not WSLg",
              not _is_wslg({"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"},
                           system="Linux", release="6.18.33-generic"))
    ok &= run("native Windows is not WSLg",
              not _is_wslg(wslg, system="Windows", release="11"))
    ok &= run("headless WSL is not WSLg",
              not _is_wslg({"WSL_DISTRO_NAME": "Ubuntu-24.04"},
                           system="Linux", release="6.18.33-microsoft"))

    selected = dict(wslg)
    configure_qt_platform(selected)
    ok &= run("WSLg defaults to XWayland", selected.get("QT_QPA_PLATFORM") == "xcb")
    for backend in ("wayland", "xcb", "offscreen", ""):
        selected = dict(wslg, QT_QPA_PLATFORM=backend)
        configure_qt_platform(selected)
        ok &= run(f"explicit {backend or 'empty'} backend is preserved",
                  selected["QT_QPA_PLATFORM"] == backend)

    # Issue #224: the maximize stand-in fills the Windows work area, scaled
    # onto Qt's screen geometry, or the whole screen without one.
    screen = QRect(0, 0, 1920, 1080)
    ok &= run("WSLg fill = Windows work area",
              wslg_fill_rect(screen, (1920, 1080, 0, 0, 1920, 1032)) == QRect(0, 0, 1920, 1032))
    ok &= run("WSLg fill scales a 150% Windows work area",
              wslg_fill_rect(screen, (2880, 1620, 0, 0, 2880, 1548)) == QRect(0, 0, 1920, 1032))
    ok &= run("WSLg fill without a work area = screen",
              wslg_fill_rect(screen, ()) == screen)

    class ForcedWslgComboBox(ComboBox):
        def _shrink_popup_for_wslg(self) -> bool:
            return True

        def _prepare_popup_for_hide(self) -> None:
            super()._prepare_popup_for_hide()
            popup = self.view().window()
            self.pre_hide_size = (popup.size().width(), popup.size().height())

    app = QApplication.instance() or QApplication([])
    ordinary = ComboBox()
    ordinary.addItems(["first", "second"])
    ordinary.show()
    app.processEvents()
    ordinary.showPopup()
    app.processEvents()
    ordinary_view = ordinary.view()
    QTest.keyClick(ordinary_view, Qt.Key_Down)
    QTest.keyClick(ordinary_view, Qt.Key_Return)
    app.processEvents()
    ok &= run("inactive workaround keeps normal selection behavior",
              ordinary.currentText() == "second" and not ordinary_view.isVisible())

    forced = ForcedWslgComboBox()
    forced.addItems(["first", "second"])
    forced.show()
    app.processEvents()
    forced.showPopup()
    app.processEvents()
    popup = forced.view().window()
    forced.hidePopup()
    app.processEvents()
    ok &= run("WSLg path shrinks before hide",
              max(forced.pre_hide_size) <= 2,
              f"effective Qt minimum size: {forced.pre_hide_size}")
    forced.showPopup()
    app.processEvents()
    ok &= run("shrunken popup reopens at normal geometry",
              forced.view().isVisible()
              and popup.size().width() > 1 and popup.size().height() > 1)
    forced.hidePopup()
    ordinary.deleteLater()
    forced.deleteLater()
    return ok


def check_rate_chart_axes() -> bool:
    """Issue #173: wide rate labels keep their gutter and x remains run time."""
    print("Rate-chart axis layout (issue #173)")
    app = QApplication.instance() or QApplication([])
    metrics = QFontMetrics(app.font())

    ordinary = _axis_left_margin(metrics, ["0", "100"])
    wide_ticks = _y_axis_ticks(0.0, 1_000_000.0, 500_000.0)
    wide_labels = [label for _value, label in wide_ticks]
    wide = _axis_left_margin(metrics, wide_labels)
    widest = max(metrics.horizontalAdvance(label) for label in wide_labels)
    ok = run("ordinary Y labels retain the minimum gutter",
             ordinary == _AXIS_LEFT, f"margin={ordinary}")
    ok &= run("six-digit Y labels expand the gutter",
              wide > _AXIS_LEFT and wide - 6 - widest >= _MARGIN,
              f"margin={wide}, widest={widest}")

    ok &= run("short elapsed time uses seconds",
              _format_elapsed(30.0, 60.0) == "30s")
    ok &= run("rolling window uses actual minute timestamps",
              [_format_elapsed(elapsed, 780.0) for elapsed in (750.0, 765.0, 780.0)]
              == ["12:30", "12:45", "13:00"])
    ok &= run("hour-scale timestamps are consistent",
              [_format_elapsed(elapsed, 3_680.0) for elapsed in (3_600.0, 3_660.0)]
              == ["1:00:00", "1:01:00"])

    session = Session()
    rate = 1_000_000.0 / SLOPE_DISPLAY_SCALE
    session.progress_history.extend([
        ProgressSample(750.0, "", rate, rate, True),
        ProgressSample(765.0, "", rate * 1.1, rate * 1.1, True),
        ProgressSample(780.0, "", rate * 1.2, rate * 1.2, True),
    ])
    canvas = _RateCanvas(session, lambda: 30.0)
    canvas.resize(400, 140)
    image = QImage(canvas.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    canvas.render(image)
    ok &= run("wide-label rolling window renders offscreen",
              not image.isNull())

    session.progress_history.clear()
    session.progress_history.append(ProgressSample(3_600.0, "", 0.0, 0.0, True))
    canvas.render(image)
    ok &= run("single-sample whole-run view renders offscreen",
              not image.isNull())
    canvas.deleteLater()
    return ok


def check_ppm_reconciliation() -> bool:
    print("ProductRow.ppm() reconciles against physical delivery")
    ok = True
    for recipe, chain in CHAINS.items():
        session = Session()
        session.load(list(chain))
        snapshot = session.snapshot
        formulation = snapshot.formulation
        rows = [ProductRow(session=session, product=p)
                for p in formulation.products]

        mismatched = []
        for nutrient in formulation.nutrients:
            total = sum(row.ppm(nutrient) for row in rows)
            # HCO3 ingredient rows are physical delivery; Result.ppm is the
            # target-pH residual used for scoring.  The raw diagnostic is the
            # corresponding conservation check.
            reference = (snapshot.result.hco3_raw["avg"]
                         if nutrient == "HCO3"
                         else snapshot.result.ppm.get(nutrient, 0.0))
            if reference:
                relative = abs(total - reference) / reference
            else:
                relative = 0.0 if abs(total) < 1e-9 else 1.0

            if relative >= TIGHT_TOLERANCE:
                mismatched.append((nutrient, total, reference, relative))

        ok &= run(f"{recipe}: every nutrient within "
                  f"{TIGHT_TOLERANCE:.1%}",
                  not mismatched,
                  "; ".join(f"{n} recon={t:.4f} ref={r:.4f} "
                            f"rel={rel:.2%}"
                            for n, t, r, rel in mismatched))
    return ok


def check_ratio_panel_agrees_with_scorer() -> bool:
    """Every unified RatioRow must not merely be *close* to the score --
    they must sum to it exactly. Both call the scorer's own shared
    staticmethod (_block_value / _composite_value, as of M17.2) rather than
    re-deriving the arithmetic, so any drift here would mean a genuine bug;
    this is still the check standing between the panel's hand-assembled
    parameter lookups (which band/weight goes with which check, N:P2O5's
    ideal_kind="target" vs K2O:N's "banded") and quietly drifting from the
    real score.

    Accumulation order matters for exact equality (float addition isn't
    associative): both scorer methods add each block's ideal term before
    its range/worst term, so the checks below do too -- computing
    `worst_error + ideal_error` as one expression before adding to a running
    total was tried first and landed one ULP off on one of these five
    recipes, which is the failure mode this ordering avoids. (A row whose
    ideal_error or worst_error is exactly 0.0 -- true for every composite
    row on at least one of the two -- doesn't disturb this: x + 0.0 == x
    bit-exact in IEEE 754, so interleaving those no-op additions in row
    order still reproduces the scorer's own nonzero-term order exactly.)
    """
    print("Ratio panel sums agree with the scorer exactly")
    ok = True
    for recipe, chain in CHAINS.items():
        session = Session()
        session.load(list(chain))
        formulation = session.snapshot.formulation
        rows = build_ratio_rows(session)

        block_total = 0.0
        for row in rows:
            if isinstance(row, RatioRow):
                block_total += row.ideal_error
                block_total += row.worst_error

        expected_block = formulation._ratio_block_errors(
            session.snapshot.result.ppm, session.snapshot.result.ppm_low,
            session.snapshot.result.ppm_high, session.snapshot.parameters)
        ok &= run(f"{recipe}: unified ratio rows == _ratio_block_errors()",
                  block_total == expected_block,
                  f"{block_total!r} vs {expected_block!r}")
    return ok


# M6: how tight "sum equals the accumulator" can be asserted for a nested
# fold vs. a flat one. _nudges/_shapers_internal/_shapers_external build
# their `total` as a flat sequence of `total += value` statements, so
# summing their bucket's breakdown terms reproduces that total bit-exactly
# (confirmed, all five recipes). _quality instead delegates to
# _ratio_block_errors/_composite_ratio_errors/_fe_chelate_error, each of
# which returns an already-folded subtotal added to `total` in one step --
# mathematically identical to summing every individual term flat, but a
# different association of the same floating additions, which IEEE 754
# does not guarantee bit-identical. Confirmed live at ~1e-16 relative on
# every recipe -- BUCKET_REL_TOL has generous margin over that, not room to
# hide a real bug.
BUCKET_REL_TOL = 1e-9

# The same reasoning, one level down: P2O5/K2O are `element_total / factor`
# at the totals level (one division of an aggregate) but
# `sum(element_i / factor for each product)` when reconstructed from
# per-product contributions -- division doesn't distribute over a
# floating-point sum, so these two can differ by the same kind of ULP.
# Confirmed live at ~1e-14 relative.
CONTRIBUTION_DERIVED_OXIDES = {"P2O5", "K2O"}
CONTRIBUTION_REL_TOL = 1e-9


def check_breakdown_sums_agree_with_scorer() -> bool:
    """Result.breakdown, split into its four bucket-prefixed runs, must sum
    to quality/nudges/shapers_internal/shapers_external -- exactly for the
    three flat buckets, within BUCKET_REL_TOL for quality's nested one (see
    the module comment above)."""
    print("Result.breakdown bucket sums agree with the scorer")
    ok = True
    for recipe, chain in CHAINS.items():
        formulation = Formulation.load(data_dir(), overrides=tuple(chain))
        result = formulation.evaluate(formulation.initial_vector(),
                                      breakdown=True)

        sums: dict[str, float] = {}
        for key, value in result.breakdown:
            bucket = key.split(".", 1)[0]
            sums[bucket] = sums.get(bucket, 0.0) + value

        for bucket, attr in (("nudge", "nudges"),
                             ("shaper_internal", "shapers_internal"),
                             ("shaper_external", "shapers_external")):
            expected = getattr(result, attr)
            ok &= run(f"{recipe}: {bucket} sum == result.{attr}",
                      sums.get(bucket, 0.0) == expected,
                      f"{sums.get(bucket, 0.0)!r} vs {expected!r}")

        ok &= run(f"{recipe}: quality sum ~= result.quality (nested fold, ULP)",
                  math.isclose(sums.get("quality", 0.0), result.quality,
                              rel_tol=BUCKET_REL_TOL),
                  f"{sums.get('quality', 0.0)!r} vs {result.quality!r}")
    return ok


def check_toxic_panel_agrees_with_scorer() -> bool:
    """Toxic Levels tab rows (issue #90) must not merely resemble the
    score's own toxicity nudges -- each row's toxic_nudge must equal its
    corresponding nudge.toxic.<nutrient> breakdown entry exactly, and the
    whole column must sum to that bucket's share of result.nudges bit-exact.
    NutrientRow.toxic_nudge and Formulation._nudges both iterate
    self.nutrients in the same order and both call errors.cap_error on the
    identical actual/cap/weight triple via the shared _toxic_actual (issue
    #90's extraction), so summing in row order reproduces the scorer's own
    accumulation bit-for-bit -- the same reasoning
    check_breakdown_sums_agree_with_scorer already relies on for the flat
    nudge bucket as a whole."""
    print("Toxic Levels rows agree with the scorer exactly")
    ok = True
    for recipe, chain in CHAINS.items():
        session = Session()
        session.load(list(chain))
        result = session.snapshot.result
        rows = build_toxic_rows(session)

        breakdown_by_key = dict(result.breakdown)
        row_total = 0.0
        for row in rows:
            key = f"nudge.toxic.{row.nutrient}"
            expected = breakdown_by_key.get(key, 0.0)
            ok &= run(f"{recipe}: {row.nutrient} toxic_nudge == {key}",
                      row.toxic_nudge == expected,
                      f"{row.toxic_nudge!r} vs {expected!r}")
            row_total += row.toxic_nudge

        expected_total = sum(value for key, value in result.breakdown
                             if key.startswith("nudge.toxic."))
        ok &= run(f"{recipe}: toxic column sum == breakdown's own toxic sum",
                  row_total == expected_total,
                  f"{row_total!r} vs {expected_total!r}")
    return ok


def check_breakdown_flag_is_pure_bookkeeping() -> bool:
    """evaluate(vector, breakdown=True) must compute the exact same numbers
    as evaluate(vector, breakdown=False) -- recording a term must never
    perturb it."""
    print("breakdown=True changes nothing evaluate(breakdown=False) computes")
    ok = True
    for recipe, chain in CHAINS.items():
        formulation = Formulation.load(data_dir(), overrides=tuple(chain))
        vector = formulation.initial_vector()
        plain = formulation.evaluate(vector)
        annotated = formulation.evaluate(vector, breakdown=True)
        ok &= run(f"{recipe}: quality/nudges/shapers_internal/shapers_external "
                  f"unaffected",
                  plain.quality == annotated.quality
                  and plain.nudges == annotated.nudges
                  and plain.shapers_internal == annotated.shapers_internal
                  and plain.shapers_external == annotated.shapers_external)
        ok &= run(f"{recipe}: doses/proportions/ppm unaffected",
                  plain.doses == annotated.doses
                  and plain.proportions == annotated.proportions
                  and plain.ppm == annotated.ppm)
    return ok


def check_contribution_grid_reconciles_exactly() -> bool:
    """ProductRow.contribution() -- the real Result.contributions path, not
    ppm()'s fallback reconstruction (Session.load's Snapshot always carries
    a breakdown, per Snapshot.evaluate's docstring) -- must reconcile
    against Result.ppm exactly for every directly-accumulated nutrient (and
    against raw delivered HCO3 for carbonate), and
    within CONTRIBUTION_REL_TOL for P2O5/K2O specifically (see the module
    comment above). This closes the acid-borne P2O5 gap
    check_ppm_reconciliation documents as a permanent ppm()-fallback
    residual -- the real breakdown path has no such gap."""
    print("Contribution grid reconciles against Result delivery "
          "(P2O5/K2O: within tolerance, HCO3 uses raw delivery)")
    ok = True
    for recipe, chain in CHAINS.items():
        session = Session()
        session.load(list(chain))
        result = session.snapshot.result
        ok &= run(f"{recipe}: a plain load's snapshot carries a real breakdown",
                  result.contributions is not None)
        rows = [ProductRow(session=session, product=p)
                for p in session.snapshot.formulation.products]
        for nutrient in session.snapshot.formulation.nutrients:
            # A manual left-fold, deliberately not the builtin sum(): CPython
            # 3.12 made sum() use compensated (Neumaier) summation for
            # floats, which is more accurate but not bit-identical to the
            # model's own plain `totals[nutrient] += contribution` loop --
            # confirmed live (this is what every "off by one ULP" failure
            # traced back to on first writing this check).
            total = 0.0
            for row in rows:
                total += row.contribution(nutrient)
            reference = (result.hco3_raw["avg"] if nutrient == "HCO3"
                         else result.ppm.get(nutrient, 0.0))
            if nutrient in CONTRIBUTION_DERIVED_OXIDES:
                ok &= run(f"{recipe}: {nutrient} ~= Result.ppm (derived, ULP)",
                          math.isclose(total, reference,
                                      rel_tol=CONTRIBUTION_REL_TOL, abs_tol=1e-9),
                          f"{total!r} vs {reference!r}")
            else:
                basis = "Result.hco3_raw" if nutrient == "HCO3" else "Result.ppm"
                ok &= run(f"{recipe}: {nutrient} == {basis}",
                          total == reference, f"{total!r} vs {reference!r}")
    return ok


def check_zero_contribution_cells_are_blank() -> bool:
    """The Contributions grid hides only true zero ppm, not small values
    which happen to round to zero at a nutrient's display precision."""
    print("Zero contribution cells render blank")
    return (
        run("0.0 ppm -> blank", _display_contribution(0.0) is None)
        and run("-0.0 ppm -> blank", _display_contribution(-0.0) is None)
        and run("nonzero ppm remains numeric",
                _display_contribution(0.0004) == 0.0004)
    )


def check_zero_composition_cells_are_blank() -> bool:
    """The Ingredients grid hides true zero percent/ppm values while
    retaining small nonzero composition values."""
    print("Zero composition cells render blank")
    return (
        run("0.0 composition -> blank", _display_composition(0.0) is None)
        and run("-0.0 composition -> blank",
                _display_composition(-0.0) is None)
        and run("nonzero composition remains numeric",
                _display_composition(0.0004) == 0.0004)
    )


def check_ingredient_composition_precision() -> bool:
    """Ingredients follows TEST!B:W's per-nutrient percent/ppm precision."""
    print("Ingredient composition uses Excel's per-nutrient precision")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    products = session.snapshot.formulation.products
    ordinary = ProductRow(
        session=session,
        product=next(p for p in products if p.name == "(NH4)6Mo7O24.4H2O"),
    )
    water_product = next(p for p in products if p.name == "RO H2O")
    water = ProductRow(session=session, product=water_product)
    water_high = CompositionRangeRow(
        session=session, product=water_product, endpoint="high")

    percent_decimals = {
        **dict.fromkeys(
            ("NH4", "NO3", "Urea", "N", "P2O5", "P", "K2O", "K",
             "Ca", "Mg", "S", "Na", "HCO3", "Cl"),
            1,
        ),
        **dict.fromkeys(("B", "Cu", "Mn", "Zn", "Si"), 2),
        **dict.fromkeys(("Co", "Fe"), 3),
        "Mo": 4,
    }
    water_decimals = {
        **dict.fromkeys(("Ca", "Mg", "S", "Si", "Na", "HCO3", "Cl"), 0),
        **dict.fromkeys(("Urea", "K2O", "K"), 1),
        **dict.fromkeys(("NH4", "NO3", "N", "P2O5", "P"), 2),
        **dict.fromkeys(("B", "Fe", "Mn", "Zn"), 3),
        **dict.fromkeys(("Co", "Cu", "Mo"), 4),
    }
    specs = {spec.key: spec for spec in columns_for("ingredients")}
    ok = True
    for nutrient in session.snapshot.formulation.nutrients:
        spec = specs[f"n_{nutrient}"]
        expected_percent = "{:." + str(percent_decimals[nutrient]) + "%}"
        expected_water = "{:." + str(water_decimals[nutrient]) + "f}"
        ok &= run(
            f"{nutrient}: percent and water precision",
            callable(spec.fmt)
            and spec.fmt(ordinary) == expected_percent
            and spec.fmt(water) == expected_water
            and spec.fmt(water_high) == expected_water,
        )

    # Exercise Qt.DisplayRole as well as the formatter table itself. These
    # cells cover each percentage tier and each populated water tier, plus a
    # Low/High detail row (which bypasses the parent ColumnSpec getter).
    si_tech = ProductRow(
        session=session,
        product=next(p for p in products if p.name == "Si Tech"),
    )
    rows = [ordinary, si_tech, water, water_high]
    model = SpecTableModel(
        lambda: rows, lambda: columns_for("ingredients"), session)
    row_by_name = {
        "ordinary": 0, "si_tech": 1, "water": 2, "water_high": 3,
    }
    col_by_nutrient = {
        nutrient: next(i for i in range(model.columnCount())
                       if model.column_at(i).key == f"n_{nutrient}")
        for nutrient in session.snapshot.formulation.nutrients
    }

    def displayed(row_name: str, nutrient: str) -> str:
        return model.data(
            model.index(row_by_name[row_name], col_by_nutrient[nutrient]),
            Qt.DisplayRole,
        )

    ok &= run("ordinary one-decimal percentage renders through the model",
              displayed("ordinary", "NH4") == "6.8%")
    ok &= run("ordinary two-decimal percentage renders through the model",
              displayed("si_tech", "B") == "0.47%")
    ok &= run("ordinary four-decimal percentage renders through the model",
              displayed("ordinary", "Mo") == "54.0000%")
    ok &= run("water one-decimal ppm renders through the model",
              displayed("water", "K") == "0.1")
    ok &= run("water four-decimal ppm renders through the model",
              displayed("water", "Cu") == "0.0011")
    ok &= run("water detail rows use the same nutrient precision",
              displayed("water_high", "Ca") == "5")
    ok &= run("unknown nutrients retain the old fallback precision",
              _composition_fmt(ordinary, "future") == "{:.4%}"
              and _composition_fmt(water, "future") == "{:.3f}"
              and _composition_fmt(water_high, "future") == "{:.3f}")
    return ok


def check_precision_column_decisions() -> bool:
    """Issue #91: the user's per-column sig-fig calls, both the ones that match
    the sheet (purity, qty's floor-binary rule) and the ones that
    deliberately don't (share, pct_min/pct_max, the weight-family flat
    {:.2f}, and nutrient_fmt's merged bulk/Si tier)."""
    print("Issue #91's precision decisions land in every affected column")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    products = session.snapshot.formulation.products
    bulk_mg = ProductRow(  # K-anchored, mg unit, ordinary (non-trace) floor
        session=session, product=next(p for p in products if p.name == "K2SO4"))
    si_ml = ProductRow(  # Si-anchored, mL unit, ordinary floor
        session=session, product=next(p for p in products if p.name == "Si Tech"))
    trace_mg = ProductRow(  # Mo-anchored, mg unit, trace floor
        session=session,
        product=next(p for p in products if p.name == "(NH4)6Mo7O24.4H2O"))
    water = ProductRow(  # no anchor at all
        session=session, product=next(p for p in products if p.name == "RO H2O"))

    ingredient_specs = {spec.key: spec for spec in columns_for("ingredients")}
    ok = True

    ok &= run("purity is a percent column at one decimal",
              ingredient_specs["purity"].kind == "percent"
              and ingredient_specs["purity"].fmt == "{:.1%}")
    ok &= run("share is one decimal, matching neither the sheet nor the "
              "GUI's old two decimals",
              ingredient_specs["share"].fmt == "{:.1%}")

    rate_fmt = ingredient_specs["rate"].fmt
    ok &= run("rate keys off anchor nutrient: bulk/Si share one coarse tier",
              callable(rate_fmt)
              and rate_fmt(bulk_mg) == "{:.1f}" and rate_fmt(si_ml) == "{:.1f}")
    ok &= run("rate: a trace-anchored row still gets three decimals",
              rate_fmt(trace_mg) == "{:.3f}")
    ok &= run("rate: a no-anchor water row falls back harmlessly",
              rate_fmt(water) == "{:.3f}")

    dose_fmt = ingredient_specs["qty"].fmt
    ok &= run("qty: mg-floor row reads whole units",
              callable(dose_fmt) and dose_fmt(bulk_mg) == "{:.0f}")
    ok &= run("qty: a finer (non-mg) floor gets one decimal",
              dose_fmt(si_ml) == "{:.1f}" and dose_fmt(trace_mg) == "{:.1f}")

    nutrient_specs = {spec.key: spec for spec in columns_for("nutrients")}
    ok &= run("pct_min/pct_max match the sheet's flat zero decimals",
              nutrient_specs["pct_min"].fmt == "{:.0%}"
              and nutrient_specs["pct_max"].fmt == "{:.0%}")
    ok &= run("nutrients.py's scoring-weight columns are all a flat {:.2f}",
              nutrient_specs["weight"].fmt == "{:.2f}"
              and nutrient_specs["toxic"].fmt == "{:.2f}"
              and nutrient_specs["toxic_w"].fmt == "{:.2f}")

    ratio_specs = {spec.key: spec for spec in columns_for("ratios")}
    ok &= run("ratios.py's weight columns are also a flat {:.2f}",
              ratio_specs["range_weight"].fmt == "{:.2f}"
              and ratio_specs["ideal_weight"].fmt == "{:.2f}")
    return ok


def check_ingredients_contributions_ppm_precision() -> bool:
    """Issue #91's 2026-09-14 revision: Ingredients' water-composition ppm
    column and Contributions' per-nutrient ppm column now share one table
    (nutrient_columns.PPM_DECIMALS) instead of two disagreeing ones -- Mo
    used to read four decimals on Ingredients and three on Contributions."""
    print("Ingredients' and Contributions' ppm columns agree per nutrient")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    products = session.snapshot.formulation.products
    water = ProductRow(  # a water-kind row, so _composition_fmt's ppm branch fires
        session=session, product=next(p for p in products if p.name == "RO H2O"))

    ingredient_specs = {spec.key: spec for spec in columns_for("ingredients")}
    contribution_specs = {spec.key: spec for spec in columns_for("contributions")}
    ok = True
    for nutrient, expected in (("Mo", "{:.4f}"), ("Ca", "{:.0f}")):
        key = f"n_{nutrient}"
        ingredient_fmt = ingredient_specs[key].fmt(water)
        contribution_fmt = contribution_specs[key].fmt
        ok &= run(f"{nutrient}: Ingredients and Contributions agree ({expected})",
                  ingredient_fmt == expected and contribution_fmt == expected)
    return ok


def check_water_composition_unit_is_on_section_header() -> bool:
    """Water composition cells are raw numeric ppm; their section heading
    carries one unit label across their nutrient values, rather than every
    individual water ingredient cell."""
    print("Water composition unit is carried by its section heading")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    from fertz_gui.panels.ingredients import build_rows

    rows = build_rows(session)
    headings = {row.title: row for row in rows
                if getattr(row, "is_section", False)}
    water = next(row for row in rows
                 if isinstance(row, ProductRow) and row.product.is_water)
    return (
        run("base-water subheader labels composition as ppm",
            headings["Base water"].group_labels
            == {"Composition": "ppm"})
        and run("supplementary-water subheader labels composition as ppm",
                headings["Supplementary water"].group_labels
                == {"Composition": "ppm"})
        and run("non-water subheaders label composition as percent",
                headings["Buffers"].group_labels
                == {"Composition": "%"})
        and run("water cells no longer repeat ppm",
                "ppm" not in _composition_fmt(water, "HCO3"))
    )


def check_product_sections_follow_display_order() -> bool:
    """Product sections are unique and retain canonical order internally."""
    print("Product grids follow section order without worksheet rows")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    canonical = [
        product for product in session.snapshot.formulation.products
        if not _is_furniture(product)
    ]
    expected_headings = [
        section for section in SECTION_ORDER
        if any(_section_for(product) == section for product in canonical)
    ]

    ok = True
    for label, builder in (("Ingredients", build_ingredient_rows),
                           ("Contributions", build_contribution_rows)):
        rows = builder(session)
        headings = [row.title for row in rows
                    if isinstance(row, SectionRow)]
        supplementary = [i for i, row in enumerate(rows)
                         if isinstance(row, SectionRow)
                         and row.title == "Supplementary water"]
        one_header = len(supplementary) == 1
        ok &= run(f"{label}: one supplementary-water header", one_header)
        ok &= run(f"{label}: headings follow explicit section order",
                  headings == expected_headings)
        for section in expected_headings:
            displayed = [
                row.product.name for row in rows
                if isinstance(row, ProductRow)
                and _section_for(row.product) == section
            ]
            expected = [
                product.name for product in canonical
                if _section_for(product) == section
            ]
            ok &= run(f"{label}: {section} keeps canonical order",
                      displayed == expected)
        ok &= run(f"{label}: supplementary water follows acids",
                  "Acids" in headings
                  and "Supplementary water" in headings
                  and headings.index("Supplementary water")
                  == headings.index("Acids") + 1)

        if one_header:
            header = supplementary[0]
            names = [
                row.product.name
                for row in rows[header + 1:header + 4]
                if isinstance(row, ProductRow)
            ]
            together = names == ["Extra RO H2O", "Extra RO H2O (Inferred)",
                                 "Rain"]
        else:
            together = False
        ok &= run(f"{label}: RO supplemental-water variants and Rain are together",
                  together)
    return ok


def check_new_ingredient_has_no_worksheet_row() -> bool:
    """The GUI persists and reloads a new ingredient with no fake row ID."""
    print("New ingredients carry no worksheet row metadata")
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        session = Session(data_dir=str(temp_data))
        session.load(list(CHAINS["LEAFY-100"]))

        editor = IngredientEditorPanel(session)
        editor.begin_new_product()
        editor.name_edit.setText("Rowless Test Ingredient")
        editor.create_new_product()
        app.processEvents()

        product_path = temp_data / "products" / "rowless-test-ingredient.json"
        saved = json.loads(product_path.read_text())
        order = json.loads((temp_data / "products" / "_order.json").read_text())
        reloaded = Formulation.load(temp_data)
        ok = run("saved product omits row and extra_row",
                 "row" not in saved and "extra_row" not in saved)
        ok &= run("new product slug is appended to canonical order",
                  order[-1] == "rowless-test-ingredient")
        ok &= run("rowless product reloads into the formulation",
                  "Rowless Test Ingredient" in reloaded.by_name
                  and not hasattr(reloaded.by_name["Rowless Test Ingredient"],
                                  "row")
                  and _section_for(
                      reloaded.by_name["Rowless Test Ingredient"])
                  == "Custom ingredients")
        editor.deleteLater()
        return ok


def check_composition_range_rows() -> bool:
    """Ranged products expand to Low/High on both product-oriented grids.

    Average-only water stays a normal row. Endpoint contributions are also
    reconciled against Result.ppm_low/high, so this checks the GUI adapter's
    share/dilution and oxide handling against the model rather than merely
    repeating its formula in the assertion.
    """
    print("Ranged products expose low/high details")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    products = session.snapshot.formulation.products
    ranged = [p for p in products if has_composition_range(p)]
    average_only = [p for p in products if p.is_water and not has_composition_range(p)]
    ok = run("fixture has ranged products", bool(ranged))
    ok &= run("fixture has average-only water", bool(average_only))

    product = next(p for p in ranged if p.name == "Ca Prills")
    for label, builder in (("Ingredients", build_ingredient_rows),
                           ("Contributions", build_contribution_rows)):
        collapsed = builder(session)
        expanded = builder(session, expanded={product.name})
        parent_index = next(i for i, row in enumerate(expanded)
                            if isinstance(row, ProductRow)
                            and row.product.name == product.name)
        children = expanded[parent_index + 1:parent_index + 3]
        ok &= run(f"{label}: collapsed by default",
                  not any(isinstance(row, CompositionRangeRow) for row in collapsed))
        ok &= run(f"{label}: disclosure is open",
                  expanded[parent_index].display_name.startswith("▾ "))
        ok &= run(f"{label}: Low then High immediately follow",
                  [getattr(row, "endpoint", None) for row in children]
                  == ["low", "high"])

    all_expanded = {p.name for p in ranged}
    rows = build_ingredient_rows(session, expanded=all_expanded)
    ok &= run("average-only water has no detail rows",
              all(not isinstance(row, CompositionRangeRow)
                  or row.product not in average_only for row in rows))

    model = SpecTableModel(
        lambda: build_ingredient_rows(session, expanded={product.name}),
        lambda: columns_for("ingredients"), session,
        flag_scope=ingredient_flag_scope)
    detail_index = next(i for i in range(model.rowCount())
                        if isinstance(model.row_at(i), CompositionRangeRow))
    name_column = next(i for i in range(model.columnCount())
                       if model.column_at(i).key == "name")
    bool_column = next(i for i in range(model.columnCount())
                       if model.column_at(i).kind == "bool")
    ok &= run("detail rows are never editable",
              not (model.flags(model.index(detail_index, name_column))
                   & Qt.ItemIsEditable))
    ok &= run("detail control cells stay blank",
              model.data(model.index(detail_index, bool_column),
                         Qt.DisplayRole) == ""
              and model.data(model.index(detail_index, bool_column),
                             Qt.CheckStateRole) is None)
    # Exercise the per-nutrient average fallback with a synthetic partial
    # range so the behavior stays covered without depending on a production
    # water analysis having a missing endpoint.
    water_product = next(p for p in products if p.name == "Tap H2O")
    partial = replace(
        water_product,
        name="Synthetic partial-range water",
        composition_low={k: v for k, v in water_product.composition_low.items()
                         if k != "K"},
        composition_high={k: v for k, v in water_product.composition_high.items()
                          if k != "K"},
    )
    low_partial = CompositionRangeRow(
        session=session, product=partial, endpoint="low")
    high_partial = CompositionRangeRow(
        session=session, product=partial, endpoint="high")
    ok &= run("missing endpoint nutrient remains visually blank",
              low_partial.composition("K") is None
              and high_partial.composition("K") is None)

    result = session.snapshot.result
    for endpoint, reference in (("low", result.ppm_low),
                                ("high", result.ppm_high)):
        for nutrient in session.snapshot.formulation.nutrients:
            average_ranged = 0.0
            endpoint_ranged = 0.0
            for ranged_product in ranged:
                parent = ProductRow(session=session, product=ranged_product)
                detail = CompositionRangeRow(
                    session=session, product=ranged_product, endpoint=endpoint,
                    panel="contributions")
                average_ranged += parent.contribution(nutrient)
                endpoint_ranged += (detail.contribution(nutrient)
                                    if detail.contribution(nutrient) is not None
                                    else parent.contribution(nutrient))
            # Ingredient contributions retain physical delivery.  HCO3's
            # public nutrient total is instead the post-acid residual DIC
            # fraction, while Result.hco3_raw is its like-for-like delivery
            # diagnostic.
            if nutrient == "HCO3":
                expected_delta = (result.hco3_raw[endpoint]
                                  - result.hco3_raw["avg"])
            else:
                expected_delta = reference[nutrient] - result.ppm[nutrient]
            actual_delta = endpoint_ranged - average_ranged
            ok &= run(
                f"{endpoint} {nutrient}: contribution delta matches total",
                math.isclose(actual_delta, expected_delta,
                             rel_tol=CONTRIBUTION_REL_TOL, abs_tol=1e-9),
                f"{actual_delta!r} vs {expected_delta!r}")
    return ok


def check_water_expansion_spans() -> bool:
    """Every model reset replaces, rather than accumulates, section spans."""
    print("Water expansion rebuilds section spans from scratch")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    expanded: set[str] = set()
    model = SpecTableModel(
        lambda: build_ingredient_rows(session, expanded),
        lambda: columns_for("ingredients"), session)
    view = make_grid(model)
    install_row_expansion(view, model, expanded)

    def toggle(product_name: str) -> None:
        row = next(i for i in range(model.rowCount())
                   if isinstance(model.row_at(i), ProductRow)
                   and model.row_at(i).product.name == product_name)
        column = next(i for i in range(model.columnCount())
                      if model.column_at(i).key == "name")
        view.clicked.emit(model.index(row, column))
        app.processEvents()

    def bad_non_section_spans() -> list[tuple[int, int]]:
        return [
            (row, column)
            for row in range(model.rowCount())
            if not getattr(model.row_at(row), "is_section", False)
            for column in range(model.columnCount())
            if (view.rowSpan(row, column) != 1
                or view.columnSpan(row, column) != 1)
        ]

    ok = True
    for name in ("Tap H2O", "RO H2O", "Tap H2O",
                 "Tap H2O"):
        toggle(name)
        bad = bad_non_section_spans()
        ok &= run(f"after toggling {name}: non-section spans are 1x1",
                  not bad, repr(bad[:5]))

    section_rows = model.section_rows()
    ok &= run("section headings retain merged spans",
              bool(section_rows)
              and all(view.columnSpan(row, 0) > 1 for row in section_rows))
    view.deleteLater()
    return ok


def check_water_detail_flags() -> bool:
    """Average/Low/High and Ingredients/Contributions never share flags."""
    print("Water detail flags are endpoint- and panel-specific")
    session = Session()
    session.load(list(next(iter(CHAINS.values()))))
    app = QApplication.instance() or QApplication([])
    contribution_panel = build_contribution_panel(session)
    contribution_view = contribution_panel.findChild(QTableView)
    ok = run("Contributions installs a cell context menu",
             contribution_view is not None
             and contribution_view.contextMenuPolicy() == Qt.CustomContextMenu)
    contribution_panel.deleteLater()
    app.processEvents()

    product = next(p for p in session.snapshot.formulation.products
                   if p.name == "RO H2O")
    parent = ProductRow(session=session, product=product)
    low = CompositionRangeRow(session=session, product=product, endpoint="low")
    high = CompositionRangeRow(session=session, product=product, endpoint="high")
    specs = columns_for("ingredients")
    name_spec = next(spec for spec in specs if spec.key == "name")
    contribution_name_spec = next(
        spec for spec in columns_for("contributions")
        if spec.key == "product")
    bool_spec = next(spec for spec in specs if spec.kind == "bool")

    ingredient_scopes = {
        ingredient_flag_scope(row, name_spec) for row in (parent, low, high)
    }
    contribution_scopes = {
        contribution_flag_scope(row, contribution_name_spec)
        for row in (parent, low, high)
    }
    ok &= run("Average/Low/High ingredient scopes are distinct",
              len(ingredient_scopes) == 3)
    ok &= run("Average/Low/High contribution scopes are distinct",
              len(contribution_scopes) == 3)
    ok &= run("contribution flags use their own bucket",
              {scope[0] for scope in contribution_scopes}
              == {"contributions"}
              and ingredient_scopes.isdisjoint(contribution_scopes))

    rows = build_ingredient_rows(session, expanded={product.name})
    low_index = next(i for i, row in enumerate(rows)
                     if isinstance(row, CompositionRangeRow)
                     and row.product.name == product.name
                     and row.endpoint == "low")
    high_index = low_index + 1
    name_column = specs.index(name_spec)
    bool_column = specs.index(bool_spec)
    flags_by_scope = {
        ingredient_flag_scope(low, name_spec): {
            "color": "red", "comment": "low endpoint note",
        },
        ingredient_flag_scope(low, bool_spec): {
            "color": "purple", "comment": "blank-cell note",
        },
    }

    class FlagLookup:
        def get_flag(self, *scope):
            return flags_by_scope.get(scope)

    model = SpecTableModel(
        lambda: rows, lambda: specs, FlagLookup(),
        flag_scope=ingredient_flag_scope)
    low_name = model.index(low_index, name_column)
    low_bool = model.index(low_index, bool_column)
    ok &= run("Low flag does not leak to High",
              model.flag_at(low_index, name_column) is not None
              and model.flag_at(high_index, name_column) is None)
    ok &= run("detail flag color overrides its normal tone",
              model.data(low_name, Qt.BackgroundRole).color().name()
              == gui_flags.PALETTE["red"].lower())
    ok &= run("detail tooltip includes its flag comment",
              "low endpoint note" in model.data(low_name, Qt.ToolTipRole))
    ok &= run("blank detail cells can be flagged without gaining a value",
              model.data(low_bool, Qt.DisplayRole) == ""
              and model.data(low_bool, Qt.BackgroundRole).color().name()
              == gui_flags.PALETTE["purple"].lower()
              and "blank-cell note" in model.data(low_bool, Qt.ToolTipRole))
    ok &= run("flagged detail cells remain read-only",
              not (model.flags(low_bool) & Qt.ItemIsEditable))

    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / gui_flags.FILENAME
        path.write_text(json.dumps({
            "products": {"RO H2O": {"n_Ca": {"color": "yellow"}}},
        }))
        loaded = gui_flags.load_annotations(temp_dir)
        ok &= run("old annotation files normalize to a v2 everywhere flag",
                  loaded["version"] == gui_flags.VERSION
                  and loaded["contributions"] == {}
                  and loaded["products"]["RO H2O"]["n_Ca"]["everywhere"]
                  == {"color": "yellow"})
        gui_flags.set_flag(
            temp_dir, "contributions", "RO H2O", "low:n_Ca",
            color="red", comment="range")
        ok &= run("contribution flags save without disturbing old flags",
                  gui_flags.get_flag(
                      temp_dir, "contributions", "RO H2O", "low:n_Ca")
                  == {"color": "red", "comment": "range"}
                  and gui_flags.get_flag(
                      temp_dir, "products", "RO H2O", "n_Ca")
                  == {"color": "yellow"})
    return ok


def run_annotated(name: str, condition: bool, detail: str = "") -> bool:
    """`run` for a check that needs the author's flag notes (annotations.json),
    which the bundled seed data leaves out: skipped when the file is absent."""
    if not (Path(data_dir()) / gui_flags.FILENAME).is_file():
        print(f"  skip {name} (no {gui_flags.FILENAME} in the data folder)")
        return True
    return run(name, condition, detail)


def check_issue147_154_168_annotation_scope() -> bool:
    """New nutrient and pH assumptions stay where a user can inspect them."""
    print("Issues #147/#154/#168 annotation scope")
    annotations = gui_flags.load_annotations(data_dir())
    everywhere = gui_flags.FlagTarget.everywhere()

    def flag(bucket: str, key1: str, key2: str) -> dict | None:
        return gui_flags.exact_flag(
            annotations, gui_flags.CellKey(bucket, key1, key2), everywhere)

    required_ingredient_cells = [
        ("Expert Plant Food", "n_S"),
        ("Expert Plant Food", "n_Cl"),
        ("Cal Mag", "n_Cl"),
        ("Si Tech", "density"),
        ("BioThrive Bloom", "density"),
        ("ph Down", "n_N"),
        ("ph Down", "n_P2O5"),
        ("RO H2O", "n_Ca"),
        ("RO H2O", "low:n_Ca"),
        ("RO H2O (Inferred)", "high:n_Ca"),
        ("Ca Prills", "low:n_Ca"),
        ("Ca Prills", "high:n_Ca"),
        ("Orchid Food", "low:n_P2O5"),
        ("Orchid Food", "high:n_P2O5"),
        # Issue #198 phase 3: judgment-based evidence layers.
        ("Mg Prills", "low:n_Mg"),
        ("Agsil 16H", "low:n_Si"),
        ("Na2B4O7.10H2O", "high:n_B"),
        ("ZnSO4.7H2O.Na4EDTA", "high:n_Zn"),
        ("CuSO4.5H2O.Na4EDTA", "high:n_Cu"),
        ("(NH4)6Mo7O24.4H2O", "low:n_Mo"),
        ("FeNa-EDDHA", "high:n_Fe"),
        ("MaxiBloom", "low:n_S"),
        # Issue #201: inferred USP grade and unverified brand, bicarbonates.
        ("NaHCO3", "low:n_HCO3"),
        ("NaHCO3", "high:n_Na"),
        ("KHCO3", "low:n_HCO3"),
        ("KHCO3", "high:n_K"),
        ("KHCO3", "high:n_K2O"),
    ]
    ok_ranges = run("no range flag still claims the retired +/-15 % band",
                    not any("15%" in json.dumps(cell)
                            for cells in annotations["products"].values()
                            for key, cell in cells.items()
                            if key.startswith(("low:", "high:"))))
    ingredient_flags = [flag("products", product, field)
                        for product, field in required_ingredient_cells]
    ok = ok_ranges & run_annotated("all required ingredient assumptions are dark-amber flags",
             all(item and item.get("color") == "dark_amber"
                 and item.get("comment") for item in ingredient_flags))

    required_ph_rows = [
        "inferred_blends:Si Tech",
        "inferred_blends:BioThrive Grow",
        "inferred_blends:BioThrive Bloom",
        "inferred_blends:FloraGro",
        "inferred_blends:Cal Mag",
        "inferred_blends:Expert Plant Food",
        "inferred_blends:MaxiBloom",
        "acid_stocks:ph Down",
        "acid_stocks:H2SO4 (60.3%)",
        "inferred_blends:Orchid Food",
        "inferred_blends:Resinator",
        "bicarbonate:RO H2O (Inferred) source carbon",
        # Issue #198 phase 4: judgment rows of the pH/acid band.
        "acid_band:Demand: RSS low – high",
        "proton_sources:CO2 exchange",
        "proton_sources:H2SO4 (60.3%) strength",
        "proton_sources:Resinator phosphate content + bound protons",
        "proton_sources:RO H2O (Inferred) carbon",
        "proton_sources:Agsil 16H content",
        "proton_sources:ZnSO4.7H2O.Na4EDTA content",
        "proton_sources:NaHCO3 content",
        "proton_sources:KHCO3 content",
        "acid_stages:Initial (worst-case low)",
    ]
    ph_flags = [flag("ph_model", row, "value") for row in required_ph_rows]
    ok &= run_annotated("provisional pH-model values are dark-amber flags",
              all(item and item.get("color") == "dark_amber"
                  and item.get("comment") for item in ph_flags))
    buffer_flags = [flag("products", name, f"{end}:n_{nutrient}")
                    for name, nutrients in (("NaHCO3", ("HCO3", "Na")),
                                            ("KHCO3", ("HCO3", "K", "K2O")))
                    for nutrient in nutrients for end in ("low", "high")]
    ok &= run_annotated("every buffer range cell flags the inferred grade / unverified brand",
              all(item and item["color"] == "dark_amber"
                  and ("INFERRED" in item["comment"]
                       or "UNVERIFIED" in item["comment"])
                  for item in buffer_flags))
    ok &= run("new nutrient flags never populate Contributions",
              annotations["contributions"] == {})
    return ok


def check_issue198_band_rows() -> bool:
    """#198 phase 4: band sections on the pH tab, acid band columns on Doses,
    flagged judgment rows paint, and range tooltips name their source."""
    print("Issue #198 pH/acid band rows")
    from fertz_gui.panels.doses import build_rows as build_dose_rows
    session = Session()
    session.load(list(CHAINS["SUCCZ-60"]))
    result = session.snapshot.result
    rows = build_ph_rows(session)
    titles = [row.title for row in rows if isinstance(row, SectionRow)]
    ok = run("band, source and staging sections follow the proton balance",
             [t.split("  (")[0] for t in titles][1:5] == [
                 "Proton balance", "Acid demand and dose band",
                 "Proton-source band dimensions (Δ low / high)",
                 "Staged acid dosing"])
    by_key = {row.annotation_key: row for row in rows if isinstance(row, PHRow)}
    band = result.demand_band
    worst = by_key.get("acid_band:Demand: worst-case low – high")
    ok &= run("worst-case demand row shows the Result band in meq",
              worst is not None and worst.value
              == f"{band['worst_low'] * 1000:.5g} – {band['worst_high'] * 1000:.5g}")
    dims = [key for key in by_key if key.startswith("proton_sources:")]
    ok &= run("one source row per band dimension",
              len(dims) == len(result.proton_source_bands))
    stages = [key for key in by_key if key.startswith("acid_stages:")]
    ok &= run("one staging row per stage",
              len(stages) == len(result.acid_dose_stages) >= 2)
    expected_stage = result.acid_dose_stages[1]
    stage_row = by_key[stages[1]]
    ok &= run("a staging row states fresh, rested and air pH (issue #203)",
              all(text in stage_row.detail for text in (
                  "right after adding (no CO2 lost) "
                  f"{expected_stage['predicted_pH_fresh']:.3f}",
                  "rested (90% CO2 exchange) "
                  f"{expected_stage['predicted_pH']:.3f}",
                  "air equilibrium "
                  f"{expected_stage['predicted_pH_air']:.3f}")))
    model = SpecTableModel(lambda: rows, lambda: columns_for("ph_model"),
                           session, flag_scope=lambda row, spec: (
                               "ph_model", getattr(row, "annotation_key", ""),
                               spec.key))
    value_column = next(i for i, spec in enumerate(columns_for("ph_model"))
                        if spec.key == "value")
    flagged = [i for i, row in enumerate(rows)
               if getattr(row, "annotation_key", None) in (
                   "proton_sources:CO2 exchange",
                   "acid_stages:Initial (worst-case low)")]
    ok &= run_annotated("judgment rows paint dark amber",
              len(flagged) == 2 and all(
                  (model.flag_at(i, value_column) or {}).get("color")
                  == "dark_amber" for i in flagged))
    dose_rows = {row.product.name: row for row in build_dose_rows(session)}
    columns = {spec.key: spec for spec in columns_for("doses")}
    acid = dose_rows.get("H2SO4 (60.3%)")
    other = next(row for name, row in dose_rows.items() if name != "H2SO4 (60.3%)")
    acid_band = result.acid_dose_band.get("H2SO4 (60.3%)", {})
    ok &= run("Doses: acid band columns read Result.acid_dose_band",
              acid is not None and all(
                  columns[key].get(acid) == acid_band[key]
                  for key in ("worst_low", "worst_high", "rss_low", "rss_high")))
    ok &= run("Doses: band columns blank for a non-acid",
              all(columns[key].get(other) is None
                  for key in ("worst_low", "worst_high", "rss_low", "rss_high")))
    resinator = session.snapshot.formulation.by_name["Resinator"]
    detail = CompositionRangeRow(session=session, product=resinator,
                                 endpoint="low")
    tip = detail.tooltip_for_column("n_P2O5") or ""
    ok &= run("range tooltip names the evidence source (oxide via element)",
              "Source: " in tip and resinator.range_provenance["P"] in tip)
    return ok


def check_model_owned_flag_scopes() -> bool:
    """Every caller gets the same guarded scope used by flag painting."""
    print("Model-owned flag scopes")

    class FlagLookup:
        def get_flag(self, *scope):
            return {("test", "row", "value"): {"comment": "note"}}.get(scope)

    row = SimpleNamespace(name="row")
    section = SectionRow("Section")
    columns = [ColumnSpec(key="value", title="Value", get=lambda r: r.name)]
    model = SpecTableModel(
        lambda: [row, section], lambda: columns, FlagLookup(),
        flag_scope=lambda item, spec: ("test", item.name, spec.key))
    ok = run("valid cell returns its canonical flag scope",
             model.flag_scope_at(0, 0) == ("test", "row", "value")
             and model.flag_at(0, 0) == {"comment": "note"})
    ok &= run("sections and invalid coordinates are non-flaggable",
              model.flag_scope_at(1, 0) is None
              and model.flag_scope_at(-1, 0) is None
              and model.flag_scope_at(0, -1) is None)

    failing = SpecTableModel(
        lambda: [row], lambda: columns, FlagLookup(),
        flag_scope=lambda _item, _spec: (_ for _ in ()).throw(RuntimeError("bad")))
    ok &= run("scope callback failures are contained",
              failing.flag_scope_at(0, 0) is None
              and failing.flag_at(0, 0) is None)
    return ok


def check_scoped_cell_flags() -> bool:
    """Issue #93: v2 scopes resolve and mutate without cross-scope loss."""
    print("Scoped cell flags (issue #93)")
    cell = gui_flags.CellKey("doses", "CaNO3", "qty")
    recipe_key = "LEAFY+100"
    ok = True
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / gui_flags.FILENAME
        path.write_text(json.dumps({
            "products": {"CaNO3": {"qty": {"color": "yellow"}}},
            "recipes": {recipe_key: {"Ca_W": {"comment": "legacy recipe"}}},
        }))
        loaded = gui_flags.load_annotations(temp_dir)
        parameter = gui_flags.CellKey("parameters", "Ca_W")
        recipe_target = gui_flags.FlagTarget.recipe_chain(recipe_key)
        ok &= run("legacy global and recipe flags normalize without a write",
                  loaded["products"]["CaNO3"]["qty"]["everywhere"]
                  == {"color": "yellow"}
                  and gui_flags.exact_flag(loaded, parameter, recipe_target)
                  == {"comment": "legacy recipe"}
                  and json.loads(path.read_text()).get("version") is None)

        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.everywhere(), color="yellow")
        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.layer_group(["LEAFY", "100"]),
            color="red", comment="linked")
        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.layer_group(["ACID"], linked=False),
            color="blue")
        gui_flags.set_scoped_flag(temp_dir, cell, recipe_target, color="purple")
        data = gui_flags.load_annotations(temp_dir)
        resolve = lambda chain: gui_flags.resolve_cell(data, cell, chain).flag
        ok &= run("recipe wins over last matching layer and everywhere",
                  resolve(["LEAFY", "100"]) == {"color": "purple"})
        ok &= run("last matching linked layer wins over everywhere",
                  resolve(["LEAFY", "100", "XTRAZ"])
                  == {"color": "red", "comment": "linked"})
        ok &= run("independent inactive-layer flag resolves when active",
                  resolve(["ACID"]) == {"color": "blue"})
        ok &= run("everywhere is the empty-chain fallback",
                  resolve([]) == {"color": "yellow"})

        gui_flags.clear_scoped_flag(temp_dir, cell, recipe_target)
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("clearing recipe reveals layer fallback",
                  gui_flags.resolve_cell(data, cell, ["LEAFY", "100"]).flag
                  == {"color": "red", "comment": "linked"})
        gui_flags.clear_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.layer_group(["LEAFY"]),
            whole_group=False)
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("detaching one cleared member preserves linked remainder",
                  gui_flags.resolve_cell(data, cell, ["LEAFY"]).flag
                  == {"color": "yellow"}
                  and gui_flags.resolve_cell(data, cell, ["100"]).flag
                  == {"color": "red", "comment": "linked"})

        app = QApplication.instance() or QApplication([])
        dialog = FlagDialog(
            records={"resolved": None}, chain=["LEAFY", "100"],
            regular_layers=["LEAFY", "100", "ACID"],
            solved_layers=["LEAFY-100-SOLVED"], chain_label="LEAFY + 100")
        listed = [dialog.layer_list.item(i).data(Qt.UserRole)
                  for i in range(dialog.layer_list.count())
                  if dialog.layer_list.item(i).data(Qt.UserRole)]
        ok &= run("new dialog defaults to recipe and orders layers by scope",
                  dialog.scope_kind() == "recipe"
                  and listed == ["LEAFY", "100", "ACID", "LEAFY-100-SOLVED"])
        dialog.scope_combo.setCurrentIndex(dialog.scope_combo.findData("layers"))
        ok &= run("new multi-layer dialog defaults to linked mode",
                  dialog.linked_check.isChecked())
        dialog.deleteLater()
        app.processEvents()
    return ok


def check_notes_bucket_scoping() -> bool:
    """Issue #87: the Notes tab's "notes" bucket resolves and clears
    exactly like every other scoped-cell-flag bucket -- adding it to
    _BUCKETS needed no new resolution logic, so this just proves that."""
    print("Notes bucket scoping (issue #87)")
    ok = True
    cell = gui_flags.CellKey("notes", "recipe")
    with tempfile.TemporaryDirectory() as temp_dir:
        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.recipe_chain("LEAFY+100"),
            comment="recipe-scoped note")
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("recipe-scoped note round-trips",
                  gui_flags.resolve_cell(data, cell, ["LEAFY", "100"]).flag
                  == {"comment": "recipe-scoped note"})
        ok &= run("recipe-scoped note is invisible to a different chain",
                  gui_flags.resolve_cell(data, cell, ["SUCCZ", "60"]) is None)

        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.layer_group(["LEAFY"]),
            comment="layer note")
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("layer-scoped note resolves for any chain containing it",
                  gui_flags.resolve_cell(data, cell, ["LEAFY"]).flag
                  == {"comment": "layer note"})
        ok &= run("recipe scope still wins over the layer fallback",
                  gui_flags.resolve_cell(data, cell, ["LEAFY", "100"]).flag
                  == {"comment": "recipe-scoped note"})

        gui_flags.set_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.everywhere(),
            comment="everywhere note")
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("everywhere is the empty-chain fallback",
                  gui_flags.resolve_cell(data, cell, []).flag
                  == {"comment": "everywhere note"})

        gui_flags.clear_scoped_flag(
            temp_dir, cell, gui_flags.FlagTarget.recipe_chain("LEAFY+100"))
        data = gui_flags.load_annotations(temp_dir)
        ok &= run("clearing the recipe scope reveals the layer fallback",
                  gui_flags.resolve_cell(data, cell, ["LEAFY", "100"]).flag
                  == {"comment": "layer note"})
    return ok


def check_all_grid_flag_hooks() -> bool:
    """Issue #93 wires the formerly uncovered Doses/pH/Score grids too."""
    print("All data-grid flag hooks (issue #93)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100-ACID"]))
    panels = [build_doses_panel(session), build_ph_panel(session), build_score_panel(session)]
    ok = True
    for label, panel in zip(("Doses", "pH model", "Score"), panels):
        view = panel.findChild(QTableView)
        ok &= run(f"{label} installs a flag context menu",
                  view is not None and view.contextMenuPolicy() == Qt.CustomContextMenu)
        panel.deleteLater()
    custom_panels = [
        ("Ingredients", build_ingredients_panel(session)),
        ("Parameters", build_parameters_panel(session)),
        ("Ratios", build_ratio_panel(session)),
    ]
    for label, panel in custom_panels:
        view = panel.findChild(QTableView)
        ok &= run(f"{label} retains its custom flag context menu",
                  view is not None and view.contextMenuPolicy() == Qt.CustomContextMenu)
        panel.deleteLater()
    ph_rows = [row for row in build_ph_rows(session) if not isinstance(row, SectionRow)]
    duplicate_labels = {row.item for row in ph_rows
                        if sum(other.item == row.item for other in ph_rows) > 1}
    ok &= run("pH annotation keys distinguish repeated labels by section",
              bool(duplicate_labels)
              and len({row.annotation_key for row in ph_rows}) == len(ph_rows))
    app.processEvents()
    return ok


def check_issue189_live_score_breakdown() -> bool:
    """Issue #189: the Score panel's term values come from the *current*
    snapshot's breakdown, so % of bucket / % of score never divide a frozen
    numerator by moving totals; the grid rebuilds only on a key-set change."""
    print("Live Score breakdown (issue #189)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100-ACID"]))
    settled = session.snapshot
    formulation = session.formulation
    rows = score_panel.build_rows(session)
    term = next(r for r in rows if not isinstance(r, SectionRow)
                and r.key.startswith("quality.") and r.value > 0)
    before = (term.percent_of_bucket, term.percent_of_score)

    def streamed(result):
        session.set_snapshot(Snapshot(formulation=formulation, result=result,
                                      phase="LIMITS"), live=True)

    # A tick where every quality term and the quality total doubled.
    doubled = replace(
        settled.result, quality=settled.result.quality * 2,
        breakdown=[(k, v * 2 if k.startswith("quality.") else v)
                   for k, v in settled.result.breakdown])
    streamed(doubled)
    ok = run("a row's value follows the streamed breakdown",
             math.isclose(term.live_value, term.value * 2, rel_tol=1e-12))
    ok &= run("% of bucket is a same-result ratio (unchanged when the term "
              "and its bucket move together)",
              math.isclose(term.percent_of_bucket, before[0], rel_tol=1e-9))
    ok &= run("a Totals row reads the live bucket",
              math.isclose(next(r for r in rows if not isinstance(r, SectionRow)
                                and r.key == "quality").live_value,
                           doubled.quality))
    streamed(replace(settled.result, breakdown=None))
    ok &= run("a tick without a breakdown falls back to the stored value",
              term.live_value == term.value)

    panel = build_score_panel(session)
    view = panel.findChild(QTableView)
    resets: list[None] = []
    view.model().modelReset.connect(lambda: resets.append(None))
    session.set_snapshot(settled)  # a breakdown-carrying baseline
    app.processEvents()
    resets.clear()
    streamed(doubled)
    ok &= run("a live tick with the same key set repaints without a reset",
              not resets, f"resets={len(resets)}")
    streamed(replace(doubled, breakdown=doubled.breakdown
                     + [("quality.band.Zz", 1.0)]))
    ok &= run("a live tick whose key set changed rebuilds the grid once",
              len(resets) == 1, f"resets={len(resets)}")
    streamed(replace(doubled, breakdown=doubled.breakdown
                     + [("quality.band.Zz", 1.0)]))
    ok &= run("and the next tick with that same set does not",
              len(resets) == 1, f"resets={len(resets)}")
    panel.deleteLater()
    return ok


def check_issue134_edta_block() -> bool:
    """Issue #134: the Ratios-tab EDTA chelation block is display only and
    renders with and without stocks dosed."""
    print("EDTA chelation block (issue #134)")
    app = QApplication.instance() or QApplication([])
    ok = run("no report shows --",
             edta_summary(None, "why") == ("EDTA chelation: --", "why"))
    session = Session()
    empty_panel = build_ratio_panel(session)
    ok &= run("panel builds with no snapshot and shows --",
              any(lab.text() == "EDTA chelation: --"
                  for lab in empty_panel.findChildren(QLabel)))
    empty_panel.deleteLater()

    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ratio_panel(session)
    app.processEvents()

    def block():
        return next((lab for lab in panel.findChildren(QLabel)
                     if lab.text().startswith("EDTA chelation (")), None)

    label = block()
    text = label.text() if label else ""
    ok &= run("block reads demand, supply, net, pH limit and per-metal lines",
              label is not None and "Demand " in text and "Supply " in text
              and "Net to add" in text and "Fe-EDTA pH limit: " in text
              and "Mn: " in text and "root-zone pH 6.5" in text,
              detail=text)
    ok &= run("block is selectable and its tooltip carries the caveats",
              label is not None
              and bool(label.textInteractionFlags() & Qt.TextSelectableByMouse)
              and "Ca and Mg compete for EDTA" in label.toolTip()
              and "no soil surfaces" in label.toolTip()
              and "jar's water content is unmeasured" in label.toolTip()
              and "Display only; not scored." in label.toolTip())

    # Re-derived for the LEAFY-100 layer re-solved 2026-11-20 (plantz #192
    # step 7): was Demand 4.52-4.82-5.23 | Supply 4.45-4.71-4.95 | Net to
    # add 0.07-0.11-0.28, Fe-EDTA pH limit 7.23, Mn 69%. Re-derived again for
    # #216 (2026-11-21): the high-water demand reads the Zn high end, which now
    # includes the Zn impurity figures: was Demand 6.50-6.91-7.44, Net to add
    # 0.01-0.06-0.23. Again for the user's 2026-11-22 manual Mo/borax/Zn
    # proportions (700e45b): was Demand 6.50-6.91-7.63 | Supply 6.48-6.85-7.22.
    # Again for the #220 step 4 re-solve (2026-11-23): was Demand
    # 6.58-7.00-7.72 | Supply 6.56-6.94-7.31 | Net 0.01-0.06-0.41, Mn 72%.
    ok &= run("LEAFY-100 numbers: demand, supply, net, Fe-EDTA pH limit",
              "Demand 5.97-6.36-7.02 | Supply 5.96-6.31-6.64 | "
              "Net to add 0.01-0.06-0.37" in text
              and "Fe-EDTA pH limit: 7.14 (90% of Fe on EDTA)" in text
              and "Mn: 71% chelated at pH 6, 71% at root-zone pH 6.5" in text,
              detail=text)
    # Dosed explicitly: a re-solve may drop it (the 2026-11-20 LEAFY-100
    # layer doses none); 0.1557 is its share in the layer before that.
    session.edit_parameter("P_FloraNova_Bloom", 0.15565509296748578)
    app.processEvents()
    label = block()
    ok &= run("the tooltip flags FloraNova Bloom's assumed chelate forms",
              label is not None
              and "FloraNova Bloom: chelate form of Cu, Fe, Mn, Zn is assumed"
              in label.toolTip(),
              detail=label.toolTip()[-400:] if label else "no block")
    rev = session.snapshot.result.score
    session.edit_parameter("Root_Zone_pH", 7.0)
    app.processEvents()
    label = block()
    ok &= run("a Root_Zone_pH edit refreshes the block and scores nothing",
              label is not None and "root-zone pH 7" in label.text()
              and session.snapshot.result.score == rev,
              detail=label.text() if label else "no block")

    rejected = []
    session.edit_rejected.connect(rejected.append)
    session.push_edit("Root_Zone_pH", 9.0)
    ok &= run("an out-of-bounds Root_Zone_pH edit is rejected",
              len(rejected) == 1 and "Root_Zone_pH" in rejected[0]
              and "root-zone pH 7" in block().text(), detail=repr(rejected))

    # Without stocks dosed: every EDTA stock switched off.
    for product in session.snapshot.formulation.products:
        if product.edta_mg_per_salt_mg and product.enable_parameter:
            session.edit_parameter(product.enable_parameter, 0)
    app.processEvents()
    label = block()
    ok &= run("with no stock dosed the block still renders, supply 0",
              label is not None and "Supply 0.00-0.00-0.00" in label.text()
              and "Supply: no Na4EDTA stock is dosed." in label.toolTip(),
              detail=label.text() if label else "no block")
    panel.deleteLater()
    return ok


def check_issue180_proton_balance_warning() -> bool:
    """Real session edits refresh the panel's model-owned warning."""
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    for product in session.snapshot.formulation.products:
        if product.kind == "buffer":
            session.edit_parameter(product.parameter, 0)
    # Agsil off: the #220 re-solve's Agsil dose alone makes LEAFY-100 need
    # acid at pH 8 (the user, 2026-11-23; the crash that exposed it is #221).
    session.edit_parameter("P_Agsil_16H", 0)
    session.edit_parameter("pH", 8)
    panel = build_ph_panel(session)
    app.processEvents()
    warning = session.snapshot.result.proton_balance_warning
    ok = run("negative balance reaches the pH panel warning",
             warning is not None and any(warning in label.text()
             and not label.isHidden() for label in panel.findChildren(QLabel)))
    session.edit_parameter("pH", 6)
    app.processEvents()
    ok &= run("positive balance removes the unmet-base warning after an edit",
              session.snapshot.result.proton_balance_warning is None
              and all("Negative proton balance" not in label.text()
                      for label in panel.findChildren(QLabel)))
    panel.deleteLater()
    return ok


def check_issue86_npk_summary() -> bool:
    """Issue #86: the Ratios-tab N-P-K label is display only and agrees with
    the N:P2O5 and K2O:N rows."""
    print("N-P-K summary (issue #86)")
    app = QApplication.instance() or QApplication([])
    unset = "N-P-K: --"
    guard = "NPK_Ratio_N must be greater than 0 (Parameters tab)."
    leafy_low = {"N": 99.9, "P2O5": 33.33 * 0.94, "K2O": 147.88 * 0.9}
    avg = {"N": 99.90, "P2O5": 33.33, "K2O": 147.88}
    ok = run("LEAFY-100 average table reads 3-1.00-4.44",
             npk_summary(leafy_low, avg, leafy_low, 3)[0]
             == "N-P-K (N-P2O5-K2O, avg water): 3-1.00-4.44",
             detail=npk_summary(leafy_low, avg, leafy_low, 3)[0])
    _text, tip = npk_summary({}, {"N": 99.9, "P2O5": 33.3, "K2O": 147.9},
                            {"N": 100.0, "P2O5": 38.67, "K2O": 146.0}, 3)
    ok &= run("tooltip lists average ppm, a '--' low case and the high case",
              "Average water ppm: N 99.9, P2O5 33.3, K2O 147.9" in tip
              and "Low water: --" in tip and "High water: 3-1.16-4.38" in tip
              and "Display only; not scored." in tip, detail=repr(tip))
    ok &= run("anchor 2.5 prints 2.5 first",
              npk_summary({}, avg, {}, 2.5)[0].split(": ")[1].startswith("2.5-"))
    ok &= run("zero N scales the largest to the anchor",
              npk_summary({}, {"N": 0, "P2O5": 12, "K2O": 40}, {}, 3)[0]
              == "N-P-K (N-P2O5-K2O, avg water): 0-0.90-3")
    ok &= run("all zero shows --",
              npk_summary({}, {"N": 0, "P2O5": 0, "K2O": 0}, {}, 3)[0] == unset)
    ok &= run("anchor 0 shows -- with the guard tooltip",
              npk_summary({}, avg, {}, 0) == (unset, guard))
    ok &= run("anchor None shows -- with the guard tooltip",
              npk_summary({}, avg, {}, None) == (unset, guard))
    ok &= run("negative and NaN anchors show -- with the guard tooltip",
              npk_summary({}, avg, {}, -3) == (unset, guard)
              and npk_summary({}, avg, {}, float("nan")) == (unset, guard))
    ok &= run("missing keys count as 0",
              npk_summary({}, {"N": 50}, {}, 3)[0]
              == "N-P-K (N-P2O5-K2O, avg water): 3-0.00-0.00"
              and npk_summary({}, {"K2O": 20}, {}, 3)[0]
              == "N-P-K (N-P2O5-K2O, avg water): 0-0.00-3")

    session = Session()
    empty_panel = build_ratio_panel(session)
    ok &= run("panel builds with no snapshot and shows --",
              any(lab.text() == unset for lab in empty_panel.findChildren(QLabel)))
    empty_panel.deleteLater()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ratio_panel(session)
    app.processEvents()
    label = next((lab for lab in panel.findChildren(QLabel)
                  if lab.text().startswith("N-P-K")), None)
    ok &= run("panel label is set after a snapshot",
              # 3-1.00-4.44 before the 2026-11-20 LEAFY-100 re-solve; 3-1.00-4.50
              # before the #220 step 4 re-solve (K 124.5 -> 91.6 ppm).
              label is not None and label.text().endswith(": 3-1.00-3.32"),
              detail=label.text() if label else "no label")
    ok &= run("label is selectable and carries the tooltip",
              label is not None
              and bool(label.textInteractionFlags() & Qt.TextSelectableByMouse)
              and "Display only; not scored." in label.toolTip())

    result = session.snapshot.result
    rows = {row.label: row for row in build_ratio_rows(session)
            if hasattr(row, "block")}
    npk = [r for r in rows.values() if r.label in ("N:P2O5", "K2O:N")]
    n = result.ppm["N"]
    p_shown = result.ppm["P2O5"] * 3 / n
    k_shown = result.ppm["K2O"] * 3 / n
    ok &= run("both ratio rows found", len(npk) == 2)
    if len(npk) == 2:
        np_row, kn_row = rows["N:P2O5"], rows["K2O:N"]
        ok &= run("anchor / P equals the N:P2O5 row's A:A value",
                  abs(3 / p_shown - np_row.avg) < 1e-9,
                  detail=f"{3 / p_shown!r} vs {np_row.avg!r}")
        ok &= run("K / anchor equals the K2O:N row's A:A value",
                  abs(k_shown / 3 - kn_row.avg) < 1e-9,
                  detail=f"{k_shown / 3!r} vs {kn_row.avg!r}")

    session.edit_parameter("NPK_Ratio_N", 2.5)
    app.processEvents()
    ok &= run("pinning NPK_Ratio_N to 2.5 starts the label with 2.5-",
              next(lab for lab in panel.findChildren(QLabel)
                   if lab.text().startswith("N-P-K")
                   ).text().split(": ")[1].startswith("2.5-"))
    panel.deleteLater()
    return ok


def check_issue160_carbonate_stress_rows() -> bool:
    """Issue #160 renders model-owned stress consequences without redoing math."""
    print("Carbonate stress pH-model rows (issue #160)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["SUCCZ-60"]))
    # The stress case needs an N:S band it really crosses; issue #179
    # widened N:S to 3-8, so the old 6-12 band is applied as an edit.
    session.edit_parameter("NS_Ratio_Min", 6)
    session.edit_parameter("NS_Ratio_Max", 12)
    rows = [row for row in build_ph_rows(session) if isinstance(row, PHRow)]
    result = session.snapshot.result
    source, cases = next(iter(result.carbonate_stress.items()))
    # The re-solved SUCCZ-60 carries less sulfur, so only the higher-HCO3
    # cases cross the pinned N:S band; take the first one that does.
    case_label, consequence = next(
        (label, case) for label, case in cases.items()
        if any(b.label == "N:S" for b in case.breaches))
    breach = next(breach for breach in consequence.breaches
                  if breach.label == "N:S")
    prefix = f"↳ {source}: {case_label}"
    ok = run("stress rows expose dose, delta, breach, and residual HCO3",
             any(row.item == f"{prefix} — H2SO4 (60.3%) dose" for row in rows)
             and any(row.item == f"{prefix} — S total" for row in rows)
             and any(row.value == breach.text for row in rows)
             and all(any(row.item == f"{prefix} — HCO3 residual ({key})"
                         for row in rows) for key in ("low", "avg", "high")))
    stress_rows = [row for row in rows if row.item.startswith("↳ ")]
    ok &= run("stress rows receive unique annotation keys",
              len({row.annotation_key for row in stress_rows}) == len(stress_rows))

    panel = build_ph_panel(session)
    app.processEvents()
    ok &= run("stress breach text reaches the red panel warning",
              any(breach.text in label.text()
                  for label in panel.findChildren(QLabel)))
    panel.deleteLater()

    # A synthetic clean case gives the no-breach state a direct, stable GUI
    # check without depending on the present water stress data ever gaining
    # a naturally safe case.
    safe = CarbonateStressCase(
        demand=0.01,
        doses={"H2SO4 (60.3%)": 0.5},
        totals={"S": 20.0}, deltas={"S": 1.0}, ratios={}, breaches=(),
        notes=(), hco3_residual={"low": 1.0, "avg": 2.0, "high": 3.0})
    safe_result = replace(
        result, carbonate_sensitivity={"Synthetic": {"safe case": 0.01}},
        carbonate_stress={"Synthetic": {"safe case": safe}})
    session.set_snapshot(replace(session.snapshot, result=safe_result))
    safe_rows = [row for row in build_ph_rows(session) if isinstance(row, PHRow)]
    ok &= run("safe stress case declares no modeled breach",
              any(row.value == "No modeled nutrient or ratio breaches"
                  for row in safe_rows))
    app.processEvents()
    return ok


def check_driver_run_breakdown_matches_plain() -> bool:
    """Driver.run(breakdown=True) must reproduce
    Driver.run(breakdown=False)'s quality/model/score exactly -- confirms
    threading `breakdown` into _reporting_evaluate's own evaluate() call
    doesn't disturb the REPORTING_PARAMETERS restore/finally dance around
    it, only adds to what the returned Result carries.

    `phases=()` deliberately runs no phase at all -- run() still does its
    opening START evaluate and, since the phase loop body never executes,
    goes straight to the closing END evaluate this test cares about. No
    `_search` call happens, so this is one of the "cheap checks that run no
    live search" CLAUDE.md's concurrent-solves rule explicitly allows
    alongside (or instead of) an actual solve -- not a live solve itself.
    """
    print("Driver.run(breakdown=True) matches Driver.run(breakdown=False) "
          "(phases=(), no live search)")
    ok = True
    for recipe, chain in CHAINS.items():
        plain_driver = Driver(Formulation.load(data_dir(), overrides=tuple(chain)),
                              SolveLog(echo=False))
        plain = plain_driver.run(phases=(), breakdown=False)
        annotated_driver = Driver(Formulation.load(data_dir(), overrides=tuple(chain)),
                                  SolveLog(echo=False))
        annotated = annotated_driver.run(phases=(), breakdown=True)

        ok &= run(f"{recipe}: breakdown=False carries no breakdown",
                  plain.breakdown is None)
        ok &= run(f"{recipe}: breakdown=True carries one",
                  annotated.breakdown is not None)
        ok &= run(f"{recipe}: quality/model/score match exactly",
                  plain.quality == annotated.quality
                  and plain.model == annotated.model
                  and plain.score == annotated.score,
                  f"Q {plain.quality!r}/{annotated.quality!r}  "
                  f"M {plain.model!r}/{annotated.model!r}  "
                  f"S {plain.score!r}/{annotated.score!r}")
    return ok


def check_solved_result_persistence() -> bool:
    """Solved payloads retain benchmarks through every cheap local path."""
    print("Solved-result payload includes and reloads quality/model benchmarks")
    ok = True
    benchmarks = {
        "Quality_Ideal": 1.25,
        "Model_Ideal": 2.5,
        "Quality_Ideal_Limits": 3.75,
        "Model_Ideal_Limits": 5.0,
    }

    formulation = Formulation.load(data_dir(), overrides=CHAINS["LEAFY-100"])
    evaluated = formulation.evaluate(formulation.initial_vector())
    solved_parameters = dict(evaluated.parameters)
    solved_parameters.update(benchmarks)
    solved = replace(evaluated, parameters=solved_parameters)
    payload = solved_result_overrides(formulation, solved)

    ok &= run("one payload contains every benchmark",
              all(payload.get(name) == value
                  for name, value in benchmarks.items()))
    expected_proportions = {
        product.parameter
        for product in formulation.products
        if product.parameter and product.name in solved.raw_proportions
    }
    expected_proportions.add("P_Buffer_Total")
    ok &= run("the same payload still contains every solved proportion",
              expected_proportions <= payload.keys())

    unavailable = dict(solved_parameters)
    unavailable["Quality_Ideal"] = None
    partial_payload = solved_result_overrides(
        formulation, replace(solved, parameters=unavailable))
    ok &= run("unavailable benchmarks are omitted",
              "Quality_Ideal" not in partial_payload)

    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    # The committed -SOLVED layer carries its own benchmarks since #70's
    # backfill, so "pre-solve" is whatever the load already holds.
    pre_solve = {name: session.snapshot.parameters.get(name)
                 for name in SOLVED_BENCHMARK_NAMES}
    session.apply_result_as_edits(solved, "test solved reconciliation")
    ok &= run("console reconciliation keeps benchmarks after its rebuild",
              all(session.snapshot.parameters.get(name) == value
                  for name, value in benchmarks.items()))
    solved_manual = _layer_save_payload(session, "LEAFY-100-test-SOLVED")
    ok &= run("manual SOLVED payload uses the complete result",
              all(solved_manual.get(name) == value
                  for name, value in benchmarks.items())
              and expected_proportions <= solved_manual.keys())
    ok &= run("ordinary layer payload remains pending-edits-only",
              _layer_save_payload(session, "CUSTOM") == session.edits)
    session.undo_stack.undo()
    ok &= run("undo restores the pre-solve benchmark state",
              all(session.snapshot.parameters.get(name) == pre_solve[name]
                  for name in SOLVED_BENCHMARK_NAMES))
    session.undo_stack.redo()
    ok &= run("redo restores solved benchmarks",
              all(session.snapshot.parameters.get(name) == value
                  for name, value in benchmarks.items()))

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        write_override_layer(
            temp_data, "LEAFY-100-SOLVED", payload, merge=False)
        saved = json.loads(
            (temp_data / "overrides" / "LEAFY-100-SOLVED.json").read_text())
        ok &= run("SOLVED JSON uses the existing value-entry schema",
                  all(saved[name] == {"value": value}
                      for name, value in benchmarks.items()))

        reloaded = Formulation.load(
            temp_data, overrides=resolve_chain(temp_data, "LEAFY-100"))
        reloaded_result = reloaded.evaluate(reloaded.initial_vector())
        ok &= run("resolve_chain reloads every saved benchmark",
                  all(reloaded_result.parameters.get(name) == value
                      for name, value in benchmarks.items()))

        try:
            write_override_layer(
                temp_data, "SHARED", {"Quality_Ideal": 9.0})
        except ProportionLeakError as exc:
            guarded = exc.leaked == ["Quality_Ideal"]
        else:
            guarded = False
        ok &= run("shared layers reject recipe-specific benchmarks", guarded)

    ok &= run("percent of ideal follows solver-log direction",
              _percent_of_ideal(10.0, 9.5) == "95.0%")
    ok &= run("percent is unavailable without a usable denominator/value",
              _percent_of_ideal(10.0, None) == "--"
              and _percent_of_ideal(10.0, 0.0) == "--"
              and _percent_of_ideal(0.0, 9.5) == "--")
    return ok


def check_issue88_snapshot_persistence() -> bool:
    """
    The full-parameter-table snapshot (issue #88) round-trips through JSON,
    is genuinely invisible to ParameterSet's override machinery (the
    architectural risk this design was built to avoid -- storing it inside
    data/overrides/ would let a future -SOLVED load silently re-freeze
    every one of these names as a live override, the same failure shape
    issue #67 fixes, just worse), and Session's load-time drift diff
    handles all three real states: no snapshot yet, an unchanged snapshot,
    and a genuinely stale one.
    """
    print("Issue #88 full-snapshot persistence and drift diff")
    ok = True

    formulation = Formulation.load(data_dir(), overrides=CHAINS["LEAFY-100"])
    result = formulation.evaluate(formulation.initial_vector())
    payload = solved_snapshot_payload(data_dir(), CHAINS["LEAFY-100"])
    ok &= run("the payload round-trips through JSON unchanged",
              json.loads(json.dumps(payload)) == payload)
    ok &= run("the payload is the fresh resolved parameter table of the "
              "chain, not some other table",
              payload == dict(result.parameters))

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)

        write_solved_snapshot(temp_data, "LEAFY-100")
        snapshot_file = solved_snapshot_path(temp_data, "LEAFY-100")
        ok &= run("write_solved_snapshot creates the sibling file",
                  snapshot_file.exists()
                  and snapshot_file.parent.name == "solved_snapshots"
                  and snapshot_file.parent.parent == temp_data)

        parameters = ParameterSet.load(temp_data)
        # "Quality" is a full-snapshot-only key -- the real committed
        # LEAFY-100-SOLVED.json override file only ever carries P_* dose
        # proportions, never this. If it turned up in any applied layer's
        # available dict, the snapshot directory would have leaked into
        # the override address space.
        ok &= run("ParameterSet.load() never globs solved_snapshots/ -- "
                  "the snapshot is genuinely invisible to the override "
                  "machinery, not just unused by convention",
                  not any("Quality" in layer
                          for layer in parameters.available.values()))

        # The committed data now carries a snapshot for every saved recipe
        # (issue #70's backfill), so the "no snapshot yet" cases use a copy
        # with solved_snapshots/ removed.
        bare_data = Path(temp_dir) / "bare_data"
        shutil.copytree(data_dir(), bare_data,
                        ignore=shutil.ignore_patterns("solved_snapshots"))
        session = Session()
        session.data_dir = str(bare_data)
        session.load(list(CHAINS["LEAFY-100"]))
        ok &= run("a chain with no -SOLVED residual reports no drift claim "
                  "at all (None, not an empty list)",
                  session.snapshot_drift is None)

        solved_chain = list(resolve_chain(temp_data, "LEAFY-100"))
        session.data_dir = str(temp_data)
        session.load(solved_chain)
        ok &= run("an identical fresh resolve against its own snapshot "
                  "reports zero drift (an empty list, not None -- a real "
                  "comparison ran)",
                  session.snapshot_drift == [])

        tampered = dict(payload)
        tampered["Ca_Total"] = tampered.get("Ca_Total", 0.0) + 1000.0
        store_path = solved_snapshot_path(temp_data, "LEAFY-100")
        store_path.write_text(json.dumps(tampered))
        session.load(solved_chain)
        drift_names = {name for name, _, _ in session.snapshot_drift}
        ok &= run("a deliberately perturbed stored value is reported, and "
                  "only that value",
                  drift_names == {"Ca_Total"},
                  f"drift_names={drift_names}")

    # Issue #196: the real failure mode. A solve starts from the *prior*
    # layer, so the Result it hands back carries the old P_* proportions;
    # a snapshot written from that result drifted the moment its recipe was
    # reloaded. The writer must derive the table from the saved layer.
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        recipe = "LEAFY-100"
        prior_chain = resolve_chain(temp_data, recipe)
        prior_f = Formulation.load(temp_data, overrides=prior_chain)
        prior_result = prior_f.evaluate(prior_f.initial_vector())
        solved_layer = json.loads(
            (temp_data / "overrides" / f"{recipe}-SOLVED.json").read_text())
        changed = None
        for key, entry in solved_layer.items():
            if key.startswith("P_") and key != "P_Buffer_Total" \
                    and isinstance(entry.get("value"), (int, float)):
                changed = key
                break
        write_override_layer(
            temp_data, f"{recipe}-SOLVED",
            {changed: solved_layer[changed]["value"] * 0.5 + 0.123},
            merge=True)
        write_solved_snapshot(temp_data, recipe)
        stored = json.loads(
            solved_snapshot_path(temp_data, recipe).read_text())
        ok &= run("the snapshot carries the saved layer's proportion, not "
                  "the pre-change result's",
                  stored[changed] != prior_result.parameters[changed],
                  f"{changed}: stored={stored[changed]!r} "
                  f"prior={prior_result.parameters[changed]!r}")
        session = Session()
        session.data_dir = str(temp_data)
        session.load(list(resolve_chain(temp_data, recipe)))
        ok &= run("a snapshot written after the layer reloads with zero "
                  "drift (issue #196)",
                  session.snapshot_drift == [],
                  f"drift={session.snapshot_drift!r}"[:200])

    with tempfile.TemporaryDirectory() as temp_dir:
        bare_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), bare_data,
                        ignore=shutil.ignore_patterns("solved_snapshots"))
        bare_session = Session()
        bare_session.data_dir = str(bare_data)
        bare_session.load(list(CHAINS["LEAFY-100"]))
        ok &= run("a real committed -SOLVED layer with no solved_snapshots/ "
                  "counterpart (a file predating issue #88) reports no "
                  "drift claim, not hundreds of spurious \"missing\" keys",
                  not (bare_data / "solved_snapshots"
                       / "LEAFY-100-SOLVED.json").exists()
                  and bare_session.snapshot_drift is None)

    # Issue #70's backfill committed a snapshot beside every canonical
    # -SOLVED layer; each must still match a fresh resolve of its chain.
    for recipe, chain in CHAINS.items():
        real_session = Session()
        real_session.load(list(chain))
        ok &= run(f"the committed {recipe} snapshot exists and reports zero "
                  "drift against a fresh resolve",
                  (Path(real_session.data_dir) / "solved_snapshots"
                   / f"{recipe}-SOLVED.json").exists()
                  and real_session.snapshot_drift == [],
                  f"drift={real_session.snapshot_drift!r}"[:200])
    return ok


def check_save_layer_selection() -> bool:
    """M12.7: "Save as layer..." lets you pick which pending edits get
    written, via SaveLayerDialog, rather than always writing every one of
    session.edits. Runs entirely headless -- no live solve, per CLAUDE.md."""
    print("Selective Save-as-layer dialog (M12.7)")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    gallons = window.session.snapshot.parameters["Gallons_Total"]
    window.session.edit_parameter("Gallons_Total", gallons + 1)
    b_max = window.session.snapshot.parameters["B_Max"]
    window.session.edit_parameter("B_Max", b_max + 1)
    app.processEvents()

    ok = run("two pending edits", len(window.session.edits) == 2)
    ok &= run("rail button shows the count with a restored ellipsis",
              window.save_layer_button.text()
              == "Save 2 parameter edits as layer...",
              window.save_layer_button.text())

    ok &= run("_layer_save_payload with no names still returns every edit",
              _layer_save_payload(window.session, "CUSTOM")
              == window.session.edits)
    ok &= run("_layer_save_payload with names narrows to just those",
              _layer_save_payload(window.session, "CUSTOM", ["Gallons_Total"])
              == {"Gallons_Total": window.session.edits["Gallons_Total"]})

    expected_solved = solved_result_overrides(
        window.session.formulation, window.session.snapshot.result)
    solved_narrowed = _layer_save_payload(
        window.session, "LEAFY-100-SOLVED", ["Gallons_Total"])
    ok &= run("a -SOLVED destination's solved-result keys aren't narrowed "
              "by a partial selection",
              all(solved_narrowed.get(k) == v
                  for k, v in expected_solved.items()))

    dialog = SaveLayerDialog(
        window.session, regular_layers=window.regular_layers,
        solved_layers=window.solved_layers)
    ok &= run("opens with every pending edit checked",
              dialog.selected_names() == sorted(window.session.edits))

    dialog.name_combo.setCurrentText("CUSTOM")
    app.processEvents()
    ok &= run("no -SOLVED note for an ordinary name",
              not dialog.solved_note.isVisibleTo(dialog))
    ok &= run("no merge/replace group for a name with no file on disk",
              not dialog.merge_box.isVisibleTo(dialog))

    for index in range(dialog.edit_list.count()):
        item = dialog.edit_list.item(index)
        if item.data(Qt.UserRole) == "Gallons_Total":
            ok &= run("row reads name and old -> new",
                      "->" in item.text() and item.text().startswith("Gallons_Total"),
                      item.text())

    for button in dialog.findChildren(QPushButton):
        if button.text() == "Deselect all":
            button.click()
    ok &= run("Deselect all empties the selection",
              dialog.selected_names() == [])
    ok &= run("Save is disabled with nothing checked",
              not dialog.buttons.button(QDialogButtonBox.Ok).isEnabled())

    for button in dialog.findChildren(QPushButton):
        if button.text() == "Select all":
            button.click()
    ok &= run("Select all restores every row",
              dialog.selected_names() == sorted(window.session.edits))
    ok &= run("Save re-enables once something is checked",
              dialog.buttons.button(QDialogButtonBox.Ok).isEnabled())

    dialog.name_combo.setCurrentText("LEAFY-100-SOLVED")
    app.processEvents()
    ok &= run("typing a -SOLVED name shows the expansion note",
              dialog.solved_note.isVisibleTo(dialog)
              and "solved" in dialog.solved_note.text().lower())

    existing_name = window.regular_layers[0] if window.regular_layers else None
    if existing_name:
        dialog.name_combo.setCurrentText(existing_name)
        app.processEvents()
        ok &= run("an existing regular layer's name shows the merge group, "
                  "preselected to Merge",
                  dialog.merge_box.isVisibleTo(dialog)
                  and dialog.merge_radio.isChecked() and dialog.merge())
        dialog.replace_radio.setChecked(True)
        # Regression check: QDialog.accept() (what the real Ok/Save click
        # runs) hides the dialog before _save_as_layer ever reads merge(),
        # and an already-hidden widget's isVisible() is unconditionally
        # False -- merge() must not derive its answer from merge_box's own
        # visibility, or every post-exec() read would silently come back
        # True regardless of the Replace choice just made.
        dialog.hide()
        ok &= run("merge() still reads Replace correctly once the dialog "
                  "is hidden (as it is by the time a caller reads it after "
                  "exec() returns)",
                  not dialog.merge())

    dialog.name_combo.setCurrentText("CUSTOM")
    app.processEvents()
    dialog.deleteLater()

    window.session.clear_edits(["Gallons_Total"])
    app.processEvents()
    ok &= run("clear_edits(names) drops only the named edit",
              list(window.session.edits) == ["B_Max"])
    ok &= run("save button stays enabled, label reflects the reduced count",
              window.save_layer_button.isEnabled()
              and window.save_layer_button.text()
              == "Save 1 parameter edit as layer...",
              window.save_layer_button.text())

    window.session.clear_edits(["B_Max"])
    app.processEvents()
    ok &= run("clear_edits(names) with the last pending name empties it and "
              "disables the button",
              not window.session.edits and not window.save_layer_button.isEnabled())

    window.deleteLater()
    return ok


def check_supplementary_water_acid_checkbox() -> bool:
    """Issue #76's sole dedicated recipe setting stays in Session state."""
    print("Ingredients supplementary-water acid checkbox")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredients_panel(session)
    check = panel.findChild(QCheckBox, "supplementaryWaterAcidCheck")
    ok = run("checkbox is present with its specified label", check is not None
             and check.text() == "Include supplementary water in acid calculation")
    ok &= run("checkbox is disabled and unchecked before load", check is not None
              and not check.isEnabled() and not check.isChecked())
    toolbar = panel.layout().itemAt(0).layout()
    ok &= run("checkbox sits in the Ingredients toolbar opposite save, "
              "before its issue #108 buffer sibling",
              toolbar.itemAt(toolbar.count() - 2).widget() is check)

    session.load(list(CHAINS["LEAFY-100-ACID"]))
    app.processEvents()
    ok &= run("checkbox reflects false default after load",
              check.isEnabled() and not check.isChecked()
              and session.snapshot.parameters["Acid_Include_Supplementary_Water"] is False)

    undo_count = session.undo_stack.count()
    check.setChecked(True)
    app.processEvents()
    ok &= run("toggle pushes one recipe edit and reevaluates",
              session.is_edited("Acid_Include_Supplementary_Water")
              and session.snapshot.parameters["Acid_Include_Supplementary_Water"] is True
              and session.undo_stack.count() == undo_count + 1)
    session.undo_stack.undo()
    app.processEvents()
    ok &= run("undo resynchronizes checkbox without a recursive edit",
              not check.isChecked()
              and not session.is_edited("Acid_Include_Supplementary_Water")
              and session.undo_stack.count() == undo_count + 1)
    session.undo_stack.redo()
    app.processEvents()
    ok &= run("redo resynchronizes checkbox without a recursive edit",
              check.isChecked()
              and session.is_edited("Acid_Include_Supplementary_Water")
              and session.undo_stack.count() == undo_count + 1)
    check.setChecked(False)
    app.processEvents()
    ok &= run("returning to chain baseline clears pending edit",
              not session.is_edited("Acid_Include_Supplementary_Water")
              and not check.isChecked())
    session.load(list(CHAINS["SUCCZ-60-ACID"]))
    app.processEvents()
    ok &= run("recipe reload resynchronizes false value without recursive edit",
              not check.isChecked()
              and not session.is_edited("Acid_Include_Supplementary_Water")
              and session.undo_stack.count() == 0)  # load() clears history
    panel.deleteLater()
    return ok


def check_supplementary_water_buffer_checkbox() -> bool:
    """Issue #108's buffer-side sibling stays in Session state, mirroring
    the acid checkbox (issue #76) above."""
    print("Ingredients supplementary-water buffer checkbox")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredients_panel(session)
    check = panel.findChild(QCheckBox, "supplementaryWaterBufferCheck")
    ok = run("checkbox is present with its specified label", check is not None
             and check.text() == "Include supplementary water in buffer calculation")
    ok &= run("checkbox is disabled and unchecked before load", check is not None
              and not check.isEnabled() and not check.isChecked())
    toolbar = panel.layout().itemAt(0).layout()
    ok &= run("checkbox sits in the Ingredients toolbar, last, after its "
              "issue #76 acid sibling",
              toolbar.itemAt(toolbar.count() - 1).widget() is check)

    session.load(list(CHAINS["LEAFY-100-ACID"]))
    app.processEvents()
    ok &= run("checkbox reflects false default after load",
              check.isEnabled() and not check.isChecked()
              and session.snapshot.parameters["Buffer_Include_Supplementary_Water"] is False)

    undo_count = session.undo_stack.count()
    check.setChecked(True)
    app.processEvents()
    ok &= run("toggle pushes one recipe edit and reevaluates",
              session.is_edited("Buffer_Include_Supplementary_Water")
              and session.snapshot.parameters["Buffer_Include_Supplementary_Water"] is True
              and session.undo_stack.count() == undo_count + 1)
    session.undo_stack.undo()
    app.processEvents()
    ok &= run("undo resynchronizes checkbox without a recursive edit",
              not check.isChecked()
              and not session.is_edited("Buffer_Include_Supplementary_Water")
              and session.undo_stack.count() == undo_count + 1)
    session.undo_stack.redo()
    app.processEvents()
    ok &= run("redo resynchronizes checkbox without a recursive edit",
              check.isChecked()
              and session.is_edited("Buffer_Include_Supplementary_Water")
              and session.undo_stack.count() == undo_count + 1)
    check.setChecked(False)
    app.processEvents()
    ok &= run("returning to chain baseline clears pending edit",
              not session.is_edited("Buffer_Include_Supplementary_Water")
              and not check.isChecked())
    session.load(list(CHAINS["SUCCZ-60-ACID"]))
    app.processEvents()
    ok &= run("recipe reload resynchronizes false value without recursive edit",
              not check.isChecked()
              and not session.is_edited("Buffer_Include_Supplementary_Water")
              and session.undo_stack.count() == 0)  # load() clears history
    panel.deleteLater()
    return ok


def check_bool_column_checkbox_flags() -> bool:
    """Issue #89: every editable bool column grants ItemIsUserCheckable,
    and only where its own gating already allows an edit at all."""
    print("Bool-column checkbox flags")
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))

    ing_specs = columns_for("ingredients")
    ing_rows = build_ingredient_rows(session)
    ing_model = SpecTableModel(
        lambda: ing_rows, lambda: ing_specs, session,
        flag_scope=ingredient_flag_scope)

    def find_row(product_name: str) -> int:
        return next(i for i, r in enumerate(ing_rows)
                    if isinstance(r, ProductRow) and r.product.name == product_name)

    ordinary = find_row("RO H2O")
    rain = find_row("Rain")
    # issue #48's rescoped port (all ingredients static-capable): a salt
    # that never had a Static_* name before, plus one acid and one buffer
    # -- both only made static-capable by issue #50's group-normalization
    # fix landing first.
    ca_prills = find_row("Ca Prills")
    h3po4 = find_row("H3PO4")
    nahco3 = find_row("NaHCO3")

    def checkable(row_idx: int, key: str) -> bool:
        col = ing_specs.index(next(s for s in ing_specs if s.key == key))
        return bool(ing_model.flags(ing_model.index(row_idx, col))
                    & Qt.ItemIsUserCheckable)

    ok = True
    for key in ("on", "min", "bounce"):
        ok &= run(f"{key} is checkable on an ordinary row", checkable(ordinary, key))
    ok &= run("static is checkable on an ordinary row", checkable(ordinary, "static"))
    ok &= run("static is checkable on a previously-unwired ordinary row (Ca Prills)",
              checkable(ca_prills, "static"))
    ok &= run("static is checkable on an acid (H3PO4, issue #50 unblocked this)",
              checkable(h3po4, "static"))
    ok &= run("static is checkable on a buffer (NaHCO3, issue #50 unblocked this)",
              checkable(nahco3, "static"))
    ok &= run("static stays inert on Rain (outside RunTheSolver's live row range)",
              not checkable(rain, "static"))
    ok &= run("trace (no setter) is never checkable",
              not checkable(ordinary, "trace"))

    param_specs = columns_for(PARAMETERS_PANEL)
    param_rows = build_parameter_rows(session)
    param_model = SpecTableModel(lambda: param_rows, lambda: param_specs, session)
    derived_col = param_specs.index(next(s for s in param_specs if s.key == "derived"))
    ok &= run("Parameters' Derived? (no setter) is never checkable",
              not (param_model.flags(param_model.index(0, derived_col))
                   & Qt.ItemIsUserCheckable))
    return ok


def check_bool_column_checkbox_toggle() -> bool:
    """Issue #89: a Qt.CheckStateRole write -- what a real checkbox click
    delivers -- reaches spec.set as a Python bool, through the real grid."""
    print("Bool-column checkbox toggle")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredients_panel(session)
    view = panel.findChild(QTableView)
    model = view.model()
    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    specs = columns_for("ingredients")
    row_count = model.rowCount()
    ordinary = next(i for i in range(row_count)
                     if isinstance(model.row_at(i), ProductRow)
                     and model.row_at(i).product.name == "RO H2O")

    def col(key: str) -> int:
        return specs.index(next(s for s in specs if s.key == key))

    ok = True
    for key, param_of in (
        ("on", lambda p: p.enable_parameter),
        ("static", lambda p: p.static_parameter),
        # RO H2O has a named Min_RO_H2O cell (issue #132), so its "min"
        # checkbox resolves through the parameter exactly like on/static,
        # not the raw-field path "bounce" still uses below.
        ("min", lambda p: p.minimize_parameter),
    ):
        product = model.row_at(ordinary).product
        name = param_of(product)
        index = model.index(ordinary, col(key))
        before = bool(session.snapshot.parameters[name])
        new_state = Qt.Unchecked if before else Qt.Checked
        ok &= run(f"{key} checkbox write returns True",
                  model.setData(index, new_state, Qt.CheckStateRole))
        app.processEvents()
        ok &= run(f"{key} checkbox write flips the resolved parameter",
                  bool(session.snapshot.parameters[name]) != before)
        ok &= run(f"{key} checkbox re-reads the flipped state",
                  model.data(index, Qt.CheckStateRole)
                  == (Qt.Unchecked if before else Qt.Checked))

    for key, param_of in (("bounce", lambda p: p.bounce_parameter),):
        product = model.row_at(ordinary).product
        name = param_of(product)
        index = model.index(ordinary, col(key))
        before = bool(session.snapshot.parameters[name])
        ok &= run(f"{key} checkbox write returns True",
                  model.setData(index, Qt.Checked if not before else Qt.Unchecked,
                                Qt.CheckStateRole))
        app.processEvents()
        ok &= run(f"{key} checkbox write pushes a parameter edit",
                  session.is_edited(name)
                  and bool(session.snapshot.parameters[name]) != before)

    trace_index = model.index(ordinary, col("trace"))
    undo_count = session.undo_stack.count()
    ok &= run("trace (no setter) refuses a CheckStateRole write",
              not model.setData(trace_index, Qt.Checked, Qt.CheckStateRole)
              and session.undo_stack.count() == undo_count)
    panel.deleteLater()
    return ok


def check_bool_column_checkbox_raw_int_roundtrip() -> bool:
    """Post-#89 regression: a real checkbox click delivers its new state to
    setData() as a bare Python int (2/0), not the Qt.CheckState enum --
    crossing PySide6's generic QVariant-typed setData(index, value, role)
    binding drops the enum type. `Qt.CheckState` is a plain Enum, not an
    IntEnum, so `value == Qt.Checked` is silently False for a bare int 2 --
    which happened to still read correctly as "uncheck" (0 == Qt.Checked is
    also False) but broke every attempt to *recheck* a box, and broke
    Static? outright since its own baseline flip needs the same True write.
    The earlier check_bool_column_checkbox_toggle test above never caught
    this because it writes Qt.Checked/Qt.Unchecked (the enum) directly --
    this test reproduces the actual int-typed write a real click sends."""
    print("Bool-column checkbox raw-int round trip (post-#89 regression)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredients_panel(session)
    view = panel.findChild(QTableView)
    model = view.model()
    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    specs = columns_for("ingredients")
    row_count = model.rowCount()
    ordinary = next(i for i in range(row_count)
                     if isinstance(model.row_at(i), ProductRow)
                     and model.row_at(i).product.name == "RO H2O")

    def col(key: str) -> int:
        return specs.index(next(s for s in specs if s.key == key))

    ok = True
    for key in ("on", "static", "min", "bounce"):
        index = model.index(ordinary, col(key))
        # Two full round trips, each leg written as a bare int (2/0) rather
        # than Qt.Checked/Qt.Unchecked, mirroring what Qt's own checkbox
        # click handler actually sends through setData().
        for _ in range(2):
            before = model.data(index, Qt.CheckStateRole)
            target = 0 if before == Qt.Checked else 2
            ok &= run(f"{key}: raw-int write ({target}) returns True",
                      model.setData(index, target, Qt.CheckStateRole))
            app.processEvents()
            after = model.data(index, Qt.CheckStateRole)
            ok &= run(f"{key}: raw-int write actually flips the state",
                      after != before)
    panel.deleteLater()
    return ok


def check_grid_checkboxes_centered() -> bool:
    """Issue #138: every checkbox cell uses the centred style rectangle.

    Exercise both grids that currently declare real bool columns, including
    Ingredients' editable switches and Parameters' read-only Derived? cells.
    Checking every populated CheckStateRole cell also covers checked and
    unchecked indicators without coupling the assertion to column names.
    """
    print("Grid checkbox centering (issue #138)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    ingredients = build_ingredients_panel(session)
    parameters = build_parameters_panel(session)
    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    ok = True
    for panel_name, panel in (
        ("Ingredients", ingredients),
        ("Parameters", parameters),
    ):
        view = panel.findChild(QTableView)
        model = view.model()
        failures = []
        checkbox_count = 0
        for row in range(model.rowCount()):
            for column in range(model.columnCount()):
                index = model.index(row, column)
                if model.data(index, Qt.CheckStateRole) is None:
                    continue
                checkbox_count += 1
                option = QStyleOptionViewItem()
                option.initFrom(view)
                view.itemDelegate().initStyleOption(option, index)
                option.rect = QRect(
                    0, 0, max(1, view.columnWidth(column)),
                    max(1, view.rowHeight(row)))
                indicator = view.style().subElementRect(
                    QStyle.SE_ItemViewItemCheckIndicator, option, view)
                if (abs(indicator.center().x() - option.rect.center().x()) > 1
                        or abs(indicator.center().y()
                               - option.rect.center().y()) > 1):
                    failures.append((row, column))

        ok &= run(
            f"{panel_name}: every checkbox indicator is cell-centred",
            checkbox_count > 0 and not failures,
            f"checked={checkbox_count}, off-centre={failures[:5]}")

    ingredients.deleteLater()
    parameters.deleteLater()
    return ok


def check_bool_column_checkbox_real_multiclick() -> bool:
    """Post-#89 regression: a real mouse click, repeated several times on
    the same checkbox, through the actual running grid -- what
    check_bool_column_checkbox_toggle's direct setData() calls can't catch,
    since Qt's own click handling is what delivers the bare-int value the
    raw-int test above targets. Confirms both directions survive more than
    one click in a row (the original bug: only the first click ever took
    effect)."""
    print("Bool-column real multi-click round trip (post-#89 regression)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredients_panel(session)
    view = panel.findChild(QTableView)
    model = view.model()
    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    specs = columns_for("ingredients")
    row_count = model.rowCount()
    ordinary = next(i for i in range(row_count)
                     if isinstance(model.row_at(i), ProductRow)
                     and model.row_at(i).product.name == "RO H2O")

    def col(key: str) -> int:
        return specs.index(next(s for s in specs if s.key == key))

    def checkbox_center(index) -> "object":
        rect = view.visualRect(index)
        option = QStyleOptionViewItem()
        option.initFrom(view)
        view.itemDelegate().initStyleOption(option, index)
        option.rect = rect
        check_rect = view.style().subElementRect(
            QStyle.SE_ItemViewItemCheckIndicator, option, view)
        return check_rect.center() if not check_rect.isNull() else rect.center()

    ok = True
    for key in ("on", "static", "min", "bounce"):
        index = model.index(ordinary, col(key))
        view.scrollTo(index)
        app.processEvents()
        point = checkbox_center(index)
        for step in range(4):
            before = model.data(index, Qt.CheckStateRole)
            QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
            app.processEvents()
            after = model.data(index, Qt.CheckStateRole)
            ok &= run(f"{key}: real click #{step + 1} toggles the checkbox",
                      after != before)
    panel.deleteLater()
    return ok


def check_percent_editor_percentage_points() -> bool:
    """Issue #146: grid percentage editors use the same human-facing units
    as their display cells, while model/session values remain fractions."""
    print("Percent editor percentage-point round trip (issue #146)")
    app = QApplication.instance() or QApplication([])
    delegate = EditorDelegate()
    option = QStyleOptionViewItem()

    def ingredient_model(session):
        specs = columns_for("ingredients")
        rows = build_ingredient_rows(session)
        model = SpecTableModel(
            lambda: rows, lambda: specs, session,
            flag_scope=ingredient_flag_scope)
        ordinary = next(
            i for i, row in enumerate(rows)
            if isinstance(row, ProductRow) and row.product.name == "KNO3")
        return specs, rows, model, ordinary

    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    specs, rows, model, ordinary = ingredient_model(session)
    share_col = specs.index(next(spec for spec in specs if spec.key == "share"))
    rate_col = specs.index(next(spec for spec in specs if spec.key == "rate"))
    share_index = model.index(ordinary, share_col)

    editor = delegate.createEditor(None, option, share_index)
    delegate.setEditorData(editor, share_index)
    ok = run("a Share editor is a percentage-point spin box",
             isinstance(editor, QDoubleSpinBox)
             and editor.suffix() == "%"
             # The box rounds to its display decimals; KNO3 is dosed in the
             # re-solved recipe, so its share is no longer exactly 0.
             and abs(editor.value() - rows[ordinary].proportion * 100.0)
             <= 0.5 * 10 ** -editor.decimals() + 1e-9)

    editor.setValue(2.0)
    delegate.setModelData(editor, model, share_index)
    app.processEvents()
    ok &= run("typing 2 in Share stores 2%, not 200%",
              abs(session.edits.get(rows[ordinary].product.parameter, -1.0) - 0.02)
              < 1e-9)

    rate_index = model.index(ordinary, rate_col)
    rate_editor = delegate.createEditor(None, option, rate_index)
    delegate.setEditorData(rate_editor, rate_index)
    ok &= run("ordinary number editors remain unscaled",
              isinstance(rate_editor, QDoubleSpinBox)
              and rate_editor.suffix() == ""
              and abs(rate_editor.value() - rows[ordinary].rate) < 1e-9)

    high_session = Session()
    high_session.load(list(CHAINS["LEAFY-100"]))
    high_specs, high_rows, high_model, high_ordinary = ingredient_model(high_session)
    high_share_col = high_specs.index(
        next(spec for spec in high_specs if spec.key == "share"))
    high_index = high_model.index(high_ordinary, high_share_col)
    high_editor = delegate.createEditor(None, option, high_index)
    high_editor.setValue(150.0)
    delegate.setModelData(high_editor, high_model, high_index)
    app.processEvents()
    ok &= run("typing 150 in an ordinary Share stores the allowed 150%",
              abs(high_session.edits.get(
                  high_rows[high_ordinary].product.parameter, -1.0) - 1.5) < 1e-9)

    group_session = Session()
    group_session.load(list(CHAINS["LEAFY-100"]))
    group_specs, group_rows, group_model, _ = ingredient_model(group_session)
    group_share_col = group_specs.index(
        next(spec for spec in group_specs if spec.key == "share"))
    water = next(
        i for i, row in enumerate(group_rows)
        if isinstance(row, ProductRow) and row.product.name == "RO H2O")
    water_index = group_model.index(water, group_share_col)
    water_editor = delegate.createEditor(None, option, water_index)
    water_editor.setValue(150.0)
    delegate.setModelData(water_editor, group_model, water_index)
    app.processEvents()
    ok &= run("a normalized 150% Share is rejected without an edit",
              group_rows[water].product.parameter not in group_session.edits)
    return ok


def check_share_edit_multi_parameter_undo() -> bool:
    """Issue #185: a "%" edit on a lone buffer member is reachable only
    through P_Buffer_Total, so it writes two parameters -- as ONE undo step
    with the shown share equal to the typed one, and undo restores both."""
    print("Lone-buffer share edit is one undo step (issue #185)")
    from fertz_gui.panels.ingredients import _share_set

    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    for name, value in (("On_NaHCO3", False), ("On_KHCO3", True),
                        ("Static_KHCO3", False), ("P_KHCO3", 0.0),
                        ("P_Buffer_Total", 1.5)):
        session.edit_parameter(name, value)
    rows = build_ingredient_rows(session)
    row = next(r for r in rows
               if isinstance(r, ProductRow) and r.product.name == "KHCO3")
    depth = session.undo_stack.count()
    _share_set(row, 0.6)
    ok = run("one undo step for the two-parameter edit",
             session.undo_stack.count() == depth + 1,
             f"count {depth} -> {session.undo_stack.count()}")
    ok &= run("both P_Buffer_Total and the member's own dial were written",
              session.edits.get("P_Buffer_Total") == 0.6
              and session.edits.get("P_KHCO3") == 1.0,
              f"edits={session.edits!r}")
    shown = next(r for r in build_ingredient_rows(session)
                 if isinstance(r, ProductRow)
                 and r.product.name == "KHCO3").proportion
    ok &= run("the displayed share is the typed one",
              abs(shown - 0.6) < 1e-9, f"shown={shown!r}")
    session.undo_stack.undo()
    ok &= run("undo restores both parameters in one step",
              session.edits.get("P_Buffer_Total") == 1.5
              and session.edits.get("P_KHCO3") is None,
              f"edits={session.edits!r}")
    return ok


def check_bool_column_editor_dropped() -> bool:
    """Issue #89: a genuine bool column no longer pops a redundant combo-box
    editor over its checkbox glyph. The Parameters "Value" column is the one
    column that shares this code path for a different reason (it mixes
    bool/float/str across rows) -- confirmed unaffected: it still gets a
    combo-box editor for a bool-valued row, just not the drop-to-None
    treatment a real bool column gets, since it is reached via the
    delegate's runtime type detection rather than a declared bool `kind`.
    Issue #118 (that detection never actually firing, because `get=`
    returned a pre-formatted display string rather than the raw bool) is
    fixed now via `ColumnSpec.get_edit` -- see
    check_parameters_value_column_bool_roundtrip for the full round trip."""
    print("Bool-column combo-box editor dropped")
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    delegate = EditorDelegate()
    option = QStyleOptionViewItem()

    ing_specs = columns_for("ingredients")
    ing_rows = build_ingredient_rows(session)
    ing_model = SpecTableModel(
        lambda: ing_rows, lambda: ing_specs, session,
        flag_scope=ingredient_flag_scope)
    ordinary = next(i for i, r in enumerate(ing_rows)
                     if isinstance(r, ProductRow) and r.product.name == "RO H2O")
    on_col = ing_specs.index(next(s for s in ing_specs if s.key == "on"))
    ok = run("a real bool column's editor is dropped (issue #89)",
              delegate.createEditor(None, option, ing_model.index(ordinary, on_col))
              is None)

    param_specs = columns_for(PARAMETERS_PANEL)
    param_rows = build_parameter_rows(session)
    param_model = SpecTableModel(lambda: param_rows, lambda: param_specs, session)
    value_col = param_specs.index(next(s for s in param_specs if s.key == "value"))
    bool_row = next(i for i, r in enumerate(param_rows)
                     if getattr(r, "is_bool", False) and not r.is_derived)
    value_editor = delegate.createEditor(
        None, option, param_model.index(bool_row, value_col))
    ok &= run("Parameters' mixed Value column now gets a combo-box editor "
              "for a bool-valued row (issue #118, fixed)",
              isinstance(value_editor, QComboBox))
    return ok


def check_parameters_value_column_bool_roundtrip() -> bool:
    """Issue #118: the Parameters panel's mixed-type "Value" column must
    round-trip a bool parameter as a real `bool`, not the literal string a
    plain QLineEdit would have committed. `ColumnSpec.get_edit` is the fix
    -- it hands the delegate's runtime type detection (and setEditorData/
    setModelData) the row's raw `.value` for Qt.EditRole, while `get=`
    still returns the formatted `.display` string for Qt.DisplayRole. This
    checks both ends: the editor type, and that committing through
    setData() actually lands a bool in session.edits."""
    print("Parameters Value column bool round trip (issue #118)")
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    delegate = EditorDelegate()
    option = QStyleOptionViewItem()

    param_specs = columns_for(PARAMETERS_PANEL)
    param_rows = build_parameter_rows(session)
    param_model = SpecTableModel(lambda: param_rows, lambda: param_specs, session)
    value_col = param_specs.index(next(s for s in param_specs if s.key == "value"))
    bool_row = next(i for i, r in enumerate(param_rows)
                     if getattr(r, "is_bool", False) and not r.is_derived)
    row = param_rows[bool_row]
    index = param_model.index(bool_row, value_col)

    ok = run("Qt.EditRole reads the raw bool, not the formatted string",
              param_model.data(index, Qt.EditRole) is row.value)

    editor = delegate.createEditor(None, option, index)
    ok &= run("editor is the TRUE/FALSE combo box", isinstance(editor, QComboBox))
    delegate.setEditorData(editor, index)
    ok &= run("combo box preselects the row's current value",
              editor.currentData() == row.value)

    target = not row.value
    ok &= run("setData() commit returns True",
              param_model.setData(index, target, Qt.EditRole))
    ok &= run("session.edits stores a real bool, not a string",
              session.edits.get(row.name) is target)
    return ok


def check_parameters_group_by_nutrient() -> bool:
    """Issue #109 follow-up: both views cover the exact resolved parameter
    set; the opt-in/default view groups by nutrient *and* ingredient, while
    the unchecked view preserves meaningful mechanism bands."""
    print("Parameters grouping invariant (issue #109)")
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    ok = True

    names = set(session.snapshot.parameters)
    ok &= run("resolved parameter set is non-empty", bool(names))

    mech_rows = build_parameter_rows(session, by_nutrient=False)
    nut_rows = build_parameter_rows(session, by_nutrient=True)

    def names_by_section(rows: list) -> dict[str, set[str]]:
        by_section: dict[str, set[str]] = {}
        current = None
        for row in rows:
            if isinstance(row, SectionRow):
                current = row.title.rsplit("  (", 1)[0]
            elif isinstance(row, ParameterRow):
                by_section.setdefault(current, set()).add(row.name)
        return by_section

    mech_sections = names_by_section(mech_rows)
    nut_sections = names_by_section(nut_rows)

    mech_names = set().union(*mech_sections.values()) if mech_sections else set()
    nut_names = set().union(*nut_sections.values()) if nut_sections else set()
    ok &= run("every resolved name appears under the mechanism grouping",
              mech_names == names)
    ok &= run("every resolved name appears under the by-nutrient grouping "
              "(nothing silently dropped into an unlisted section)",
              nut_names == names)
    ok &= run("mechanism view emits every parameter exactly once",
              sum(isinstance(row, ParameterRow) for row in mech_rows) ==
              len(names))
    ok &= run("nutrient/ingredient view emits every parameter exactly once",
              sum(isinstance(row, ParameterRow) for row in nut_rows) ==
              len(names))

    ok &= run("mechanism view has no unexplained Other rows",
              not mech_sections.get(FALLBACK))
    ok &= run("nutrient/ingredient view has no unexplained Other rows",
              not nut_sections.get(FALLBACK))

    def section_for(name: str, sections: dict[str, set[str]]) -> str | None:
        return next((title for title, members in sections.items()
                     if name in members), None)

    expectations = [
        # Mechanism view stays mechanism-oriented.
        (mech_sections, "Ca_W", "Nutrient limits and weights"),
        (mech_sections, "Ca_Total", "Nutrient totals and diagnostics"),
        (mech_sections, "P_CaCl2", "Ingredient proportions"),
        (mech_sections, "On_CaCl2", "Ingredient controls"),
        (mech_sections, "FeNa_EDDHA_W", "Ingredient controls"),
        (mech_sections, "Fe_Meh_Percent", "Nutrient totals and diagnostics"),
        # Checked view groups both nutrient and ingredient parameters.
        (nut_sections, "Ca_W", "Ca"),
        (nut_sections, "Ca_Total", "Ca"),
        (nut_sections, "HCO3_Min", "HCO3"),
        (nut_sections, "N_Abs", "N"),
        (nut_sections, "Unalloc_N_W", "N"),
        (nut_sections, "Fe_Meh_Percent", "Fe"),
        (nut_sections, "FeNa_EDDHA_W", "Iron Chelate (Fe-EDDHA)"),
        (nut_sections, "RO_H2O_Max", "RO H2O"),
        (nut_sections, "P_CaCl2", "Calcium Chloride"),
        (nut_sections, "On_CaCl2", "Calcium Chloride"),
        (nut_sections, "Static_CaCl2", "Calcium Chloride"),
        (nut_sections, "P_Urea", "Urea"),
    ]
    for sections, name, expect in expectations:
        if name not in names:
            continue
        got = section_for(name, sections)
        ok &= run(f"{name} groups under {expect!r}", got == expect,
                  detail=f"got {got!r}")

    for name in ("CaN_Ratio_Min", "NPK_Ratio_N", "N_P2O5_Ideal_Ratio",
                 "K2O_N_Ideal_Ratio"):
        if name not in names:
            continue
        ok &= run(f"{name} stays in Ratio bands in both views",
                  section_for(name, mech_sections) == "Ratio bands" and
                  section_for(name, nut_sections) == "Ratio bands")

    acid_members = {"P_Buffer_Total", "pH", "HCO3_Capacity",
                    "HCO3_Ideal", "HCO3_pKa"}
    for sections, view_name in ((mech_sections, "mechanism"),
                                (nut_sections, "nutrient/ingredient")):
        actual = sections.get("pH, acid, and buffer balance", set())
        ok &= run(f"{view_name} view moves buffer/pH/HCO3 chemistry into "
                  "the renamed acid section",
                  acid_members <= actual,
                  detail=str(sorted(acid_members - actual)))

    # The control is both accurately named and checked on first build.
    QApplication.instance() or QApplication([])
    panel = build_parameters_panel(session)
    checkbox = next((box for box in panel.findChildren(QCheckBox)
                     if "nutrient" in box.text().lower()), None)
    ok &= run("grouping toggle names both nutrient and ingredient",
              checkbox is not None and checkbox.text() ==
              "Group by nutrient && ingredient")
    ok &= run("nutrient/ingredient grouping is checked by default",
              checkbox is not None and checkbox.isChecked())
    return ok


def check_ingredient_editor_rate_term_paging() -> bool:
    """Issue #133: rate-expression terms are pages rather than a growing
    vertical list. Navigation is presentation-only; structural and factor
    edits still emit exactly once and feed the existing live-commit path."""
    print("Ingredient editor rate-term paging (issue #133)")
    app = QApplication.instance() or QApplication([])
    expression = {
        "aggregate": "max",
        "terms": [
            {"factors": [{"parameter": "A"}]},
            {"factors": [{"total": "N"}, {"parameter": "B"}]},
            {"factors": [{"constant": 2.0}]},
        ],
    }
    editor = RateExpressionEditor(["A", "B", "C"], ["N"], expression)
    editor.show()
    app.processEvents()
    emitted = []
    editor.valuesChanged.connect(lambda: emitted.append(True))
    original = editor.values()

    ok = run("multi-term expression opens on its first and only visible page",
             editor.term_stack.count() == 3
             and editor.term_stack.currentWidget() is editor._terms[0]["box"]
             and editor._terms[0]["box"].isVisible()
             and not editor._terms[1]["box"].isVisible()
             and not editor._terms[2]["box"].isVisible()
             and editor.term_page_label.text() == "Term 1 of 3"
             and not editor.previous_term_button.isEnabled()
             and editor.next_term_button.isEnabled())

    editor.next_term_button.click()
    app.processEvents()
    ok &= run("Next changes page without changing or committing the expression",
              editor.term_stack.currentWidget() is editor._terms[1]["box"]
              and editor.term_page_label.text() == "Term 2 of 3"
              and editor.values() == original
              and not emitted)

    editor.next_term_button.click()
    editor.add_term_button.click()
    app.processEvents()
    ok &= run("Add term appends, selects, and emits one structural edit",
              editor.term_stack.count() == 4
              and editor.term_stack.currentWidget() is editor._terms[3]["box"]
              and editor.term_page_label.text() == "Term 4 of 4"
              and len(emitted) == 1)

    editor._remove_term(editor._terms[3])
    app.processEvents()
    ok &= run("removing the last term selects the preceding survivor once",
              editor.term_stack.count() == 3
              and editor.term_stack.currentWidget() is editor._terms[2]["box"]
              and editor.term_page_label.text() == "Term 3 of 3"
              and len(emitted) == 2)

    editor._set_current_term(1)
    editor._remove_term(editor._terms[1])
    app.processEvents()
    ok &= run("removing a middle page selects the next survivor at its index",
              editor.term_stack.count() == 2
              and editor.term_stack.currentWidget() is editor._terms[1]["box"]
              and editor.term_page_label.text() == "Term 2 of 2"
              and len(emitted) == 3)
    editor.deleteLater()

    single = RateExpressionEditor(["A"], [], {
        "terms": [{"factors": [{"parameter": "A"}]}],
    })
    single.show()
    app.processEvents()
    ok &= run("single term disables both navigation buttons",
              single.term_page_label.text() == "Term 1 of 1"
              and not single.previous_term_button.isEnabled()
              and not single.next_term_button.isEnabled())
    single._remove_term(single._terms[0])
    app.processEvents()
    ok &= run("removing the final term leaves an addable empty pager",
              single.term_stack.count() == 0
              and single.term_page_label.text() == "No terms"
              and not single.previous_term_button.isEnabled()
              and not single.next_term_button.isEnabled()
              and single.add_term_button.isEnabled())
    single.deleteLater()

    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ingredient_editor_panel(session)
    app.processEvents()
    product = next(
        product for product in session.formulation.products
        if (getattr(product, "rate_expression", None)
            and any(any("parameter" in factor for factor in term["factors"])
                    for term in product.rate_expression["terms"][1:]))
    )
    panel.select_product(product.name)
    app.processEvents()
    live_editor = panel.rate_expression_editor
    term_index = next(
        index for index, term in enumerate(product.rate_expression["terms"])
        if index > 0 and any("parameter" in factor for factor in term["factors"]))
    live_editor._set_current_term(term_index)
    table = live_editor._terms[term_index]["table"]
    factor_row = next(
        row for row in range(table.rowCount())
        if table.cellWidget(row, 0).currentIndex() == 0)
    parameter_combo = table.cellWidget(factor_row, 1).widget(0)
    replacement = next(name for name in live_editor._parameter_names
                       if name != parameter_combo.currentText())
    before = session.undo_stack.count()
    parameter_combo.setCurrentText(replacement)
    app.processEvents()
    ok &= run("typing a parameter name does not commit until editing finishes",
              session.undo_stack.count() == before)
    parameter_combo.lineEdit().editingFinished.emit()
    app.processEvents()
    ok &= run("factor edits on a later page still live-commit the full tree",
              session.undo_stack.count() == before + 1
              and session.product_field_value(product.name, "rate_expression")
                  == live_editor.values())
    panel.deleteLater()
    return ok


def check_ingredient_editor_live_commit() -> bool:
    """Issue #98: the embedded Edit Ingredient tab commits each field the
    instant its edit completes -- no Apply/OK step -- and a paired P/P2O5
    (or K/K2O) composition edit must land as exactly one undo step, not
    two, since CompositionEditor.valuesChanged is gated on _pairing_active
    and only connected to _update_sum *after* the oxide-pairing signal
    connections (see ingredient_editor.py's module comments)."""
    print("Ingredient editor live-commit (issue #98)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ingredient_editor_panel(session)
    app.processEvents()

    ordinary = next(product.name for product in session.formulation.products
                    if not _is_furniture(product) and not product.is_water)
    panel.select_product(ordinary)
    app.processEvents()
    ok = run("select_product loads the header", ordinary in panel.header_label.text())

    before = session.undo_stack.count()
    panel.push_spin.setValue(panel.push_spin.value() + 1.0)
    panel.push_spin.editingFinished.emit()
    ok &= run("Push edit commits immediately, one undo step",
              session.undo_stack.count() == before + 1
              and session.is_product_field_edited(ordinary, "push"))

    before = session.undo_stack.count()
    panel.bounce_check.setChecked(not panel.bounce_check.isChecked())
    ok &= run("Bounce? edit commits immediately, one undo step",
              session.undo_stack.count() == before + 1
              and session.is_product_field_edited(ordinary, "bounce"))

    composition_editor = panel.composition_editor
    if "P" in composition_editor._spins and "P2O5" in composition_editor._spins:
        before = session.undo_stack.count()
        p_spin = composition_editor._spins["P"]
        p_spin.setValue(p_spin.value() + 1.0)
        ok &= run("a paired P/P2O5 composition edit is one undo step, not two",
                  session.undo_stack.count() == before + 1)
        committed = session.product_field_value(ordinary, "composition")
        p2o5_spin = composition_editor._spins["P2O5"]
        ok &= run("the committed composition carries the resynced P2O5, not stale",
                  committed is not None
                  and abs(committed.get("P2O5", 0.0)
                          - composition_editor._raw(p2o5_spin.value())) < 1e-9)

    # Issue #127: `ordinary` isn't guaranteed to have a rate_expression
    # built, and switching *to* Computed with nothing built is correctly a
    # no-op (issue #121 guard) -- pick a product that genuinely has one so
    # this generic switch check always has something committable both
    # directions.
    computed_name = next(
        product.name for product in session.formulation.products
        if getattr(product, "rate_expression", None))
    panel.select_product(computed_name)
    app.processEvents()
    before = session.undo_stack.count()
    was_fixed = panel.rate_fixed_radio.isChecked()
    if was_fixed:
        panel.rate_computed_radio.setChecked(True)
    else:
        panel.rate_fixed_radio.setChecked(True)
    # rate_expression isn't necessarily part of the pending-edits diff here
    # (Session.edit_product_fields drops a field pushed back equal to its
    # on-disk baseline) -- rate_mode/rate_value are what genuinely change on
    # this flip; product_spec confirms the expression itself still reads
    # back intact either way.
    ok &= run("switching Fixed<->Computed rate is one atomic undo step",
              session.undo_stack.count() == before + 1
              and session.is_product_field_edited(computed_name, "rate_mode")
              and session.is_product_field_edited(computed_name, "rate_value")
              and bool(session.product_spec(computed_name).get("rate_expression")))

    panel.deleteLater()
    return ok


def check_ingredient_editor_frozen_lists_refresh() -> bool:
    """Issue #120: the composition table and rate-expression dropdowns used
    to be built from the nutrient/parameter lists as they existed at panel-
    construction time -- always empty, since app.py builds every panel
    before a recipe is ever loaded -- and never refreshed. Construct the
    panel with no formulation yet (matching the real app's build order),
    then load a chain, and confirm both widgets pick up the real lists via
    _refresh_products's chain_changed handler rather than staying frozen at
    zero."""
    print("Ingredient editor composition/rate lists refresh on load (issue #120)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    panel = build_ingredient_editor_panel(session)
    app.processEvents()
    ok = run("no formulation yet: composition table starts at 0 rows",
             panel.composition_editor.table.rowCount() == 0)
    ok &= run("no formulation yet: rate nutrient list starts empty",
              panel.rate_expression_editor._nutrient_names == [])

    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()
    ok &= run("after load: composition table gets real rows",
              panel.composition_editor.table.rowCount() > 0
              and panel.composition_editor.table.rowCount()
                  == len(session.formulation.nutrients))
    ok &= run("after load: rate nutrient list is populated",
              panel.rate_expression_editor._nutrient_names
              == session.formulation.nutrients)
    ok &= run("after load: rate parameter list is populated",
              len(panel.rate_expression_editor._parameter_names) > 0)

    panel.deleteLater()
    return ok


def check_ingredient_editor_rate_mode_round_trip() -> bool:
    """Issue #121: switching rate mode Computed -> Fixed -> Computed used
    to leave the radio snapped back on Fixed -- clicking Computed always
    read the just-reseeded (empty) expression editor as None and pushed an
    invalid (None, None) pair, which _load() reads as "must be Fixed."
    Drive the full round trip on a real computed-rate product and confirm
    it actually lands back on Computed, not Fixed.

    Issue #126: the radio landing back on Computed wasn't the whole story
    -- the prior two individual field updates re-entered _load() via
    their synchronous rebuilds and reseeded
    rate_expression_editor from a spec that only had rate_value committed
    yet, silently wiping the live expression out of the widget itself even
    though the radio read correctly. Assert the actual expression data
    (not just the radio) survives the round trip -- the gap that let #126
    ship past this test's original #121 assertions.

    Issue #127: rate_mode is now the explicit, persisted decision, and the
    pair is no longer forced into strict either/or -- rate_expression is
    preserved across a save made while Fixed is active (so this round trip
    still finds it intact), while rate_value is forced to None on any save
    made while Computed is active (it's a live read-only preview there, not
    a literal worth keeping)."""
    print("Ingredient editor rate-mode round trip (issues #121/#126/#127)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ingredient_editor_panel(session)
    app.processEvents()

    computed_name = next(
        product.name for product in session.formulation.products
        if getattr(product, "rate_expression", None))
    panel.select_product(computed_name)
    app.processEvents()
    original_expression = panel.rate_expression_editor.values()
    ok = run("starts on Computed", panel.rate_computed_radio.isChecked())
    ok &= run("Value box starts read-only (live preview)",
              not panel.rate_value_spin.isEnabled())

    panel.rate_fixed_radio.setChecked(True)
    app.processEvents()
    ok &= run("switches to Fixed, Value box now editable",
              panel.rate_fixed_radio.isChecked()
              and panel.rate_value_spin.isEnabled())
    # product_field_value reads the pending-edits diff, and pushing
    # rate_expression back unchanged from its on-disk baseline correctly
    # drops it from that diff (Session.edit_product_fields' own "round trip
    # to on-disk clears the entry" rule) -- product_spec (pending overlaid
    # on disk) is the right accessor for "what would this look like."
    ok &= run("rate_expression is preserved, not nulled, by a Fixed save",
              session.product_spec(computed_name).get("rate_expression")
                  == original_expression)
    ok &= run("rate_mode is committed as fixed",
              session.product_field_value(computed_name, "rate_mode")
                  == "fixed")

    panel.rate_computed_radio.setChecked(True)
    app.processEvents()
    ok &= run("switches back to Computed, not snapped back to Fixed",
              panel.rate_computed_radio.isChecked()
              and not panel.rate_fixed_radio.isChecked())
    ok &= run("computed expression survives the round trip",
              panel.rate_expression_editor.values() == original_expression
              and session.product_spec(computed_name).get("rate_expression")
                  == original_expression)
    ok &= run("rate_value is nulled once Computed is active again",
              session.product_field_value(computed_name, "rate_value") is None)

    panel.deleteLater()
    return ok


def check_ingredient_editor_rate_widgets_always_visible() -> bool:
    """Issue #126: on a *fresh* panel's very first _load() call, the rate
    mode radio could show "Computed" checked while the still-visible
    widget was the Fixed-value spinner -- QButtonGroup starts with neither
    button checked, and Qt only emits `toggled` for a button whose checked
    state actually *changes*, so the Fixed radio's `toggled` (the only
    signal wired to the old QStackedWidget's page index) never fired on
    that first-ever selection. It only looked right once you viewed an
    actual Fixed-rate ingredient and switched back. Load a chain whose
    first product is Computed-rate *before* the panel is even built, so
    _refresh_products()'s initial call is this panel's first-ever _load()
    -- exactly the trigger the user reported -- and confirm both rate widgets
    are visible/enabled and the radio already matches immediately, with no
    need to detour through another ingredient first."""
    print("Ingredient editor rate widgets visible on first load (issue #126)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    first_name = next(product.name for product in session.formulation.products
                      if not _is_furniture(product))
    first_product = next(product for product in session.formulation.products
                         if product.name == first_name)
    ok = run("fixture's first product is Computed-rate (test setup check)",
             bool(getattr(first_product, "rate_expression", None)))

    panel = build_ingredient_editor_panel(session)
    panel.show()
    app.processEvents()

    ok &= run("first-ever load lands on the right product",
              panel._current_name == first_name)
    ok &= run("radio correctly reads Computed immediately",
              panel.rate_computed_radio.isChecked()
              and not panel.rate_fixed_radio.isChecked())
    ok &= run("both rate widgets visible without viewing another ingredient",
              panel.rate_value_spin.isVisible()
              and panel.rate_expression_editor.isVisible())
    # Issue #127: Value is a read-only live preview while Computed is
    # active, not an editable literal -- only rate_expression_editor stays
    # enabled in that state.
    ok &= run("Value is read-only, expression editor enabled, while Computed",
              not panel.rate_value_spin.isEnabled()
              and panel.rate_expression_editor.isEnabled())

    panel.deleteLater()
    return ok


def check_ingredient_editor_save_button_present() -> bool:
    """Issue #119: "Save ingredient changes..." used to exist only on the
    Ingredients grid tab, even though every field Edit Ingredient itself
    edits needs it too. Build the real MainWindow (headless) and confirm
    both tabs' save buttons exist and enable/disable together off the same
    session.product_edits state, regardless of which tab's edit triggered
    it."""
    print("Ingredient editor save button on both tabs (issue #119)")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    ok = run("grid save button exists", hasattr(window, "save_ingredients_button"))
    ok &= run("Edit Ingredient save button exists",
              hasattr(window, "save_ingredient_edits_button"))
    ok &= run("both start disabled (no pending edits)",
              not window.save_ingredients_button.isEnabled()
              and not window.save_ingredient_edits_button.isEnabled())

    window.session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()
    ordinary = next(product.name for product in window.session.formulation.products
                    if not _is_furniture(product))
    window.session.push_product_field_edit(ordinary, "rate_value", 999.0)
    app.processEvents()
    ok &= run("an edit enables the grid's save button",
              window.save_ingredients_button.isEnabled())
    ok &= run("...and Edit Ingredient's save button together",
              window.save_ingredient_edits_button.isEnabled())

    window.deleteLater()
    return ok


def check_console_pause_and_next_phase_controls() -> bool:
    """Issues #94/#95: the Console exposes separate, correctly-forwarded
    pause and whole-phase controls without starting a real solve."""
    print("Console Pause and NEXT PHASE controls (issues #94/#95)")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    ok = run("Pause and NEXT PHASE start disabled outside a solve",
             not window.pause_button.isEnabled()
             and not window.next_phase_button.isEnabled())

    class FakeWorker:
        def __init__(self):
            self.calls: list[str] = []

        def isRunning(self):
            return True

        def request_pause(self):
            self.calls.append("pause")

        def request_resume(self):
            self.calls.append("resume")

        def request_next_phase(self):
            self.calls.append("next phase")

        def request_next_step(self):
            self.calls.append("next step")

        def request_stop(self):
            self.calls.append("stop")

    fake = FakeWorker()
    window.worker = fake
    window.pause_button.setEnabled(True)
    window.next_step_button.setEnabled(True)
    window.next_phase_button.setEnabled(True)
    window.stop_button.setEnabled(True)
    window._toggle_pause()
    window._next_phase()
    ok &= run("Pause toggles to Resume and NEXT PHASE remains independent",
              window.pause_button.text() == "Resume"
              and fake.calls == ["pause", "next phase"])
    window._toggle_pause()
    ok &= run("Resume restores the Pause label and forwards separately",
              window.pause_button.text() == "Pause"
              and fake.calls[-1] == "resume")
    window._stop_solve()
    ok &= run("Stop disables every in-flight control",
              fake.calls[-1] == "stop"
              and not window.stop_button.isEnabled()
              and not window.pause_button.isEnabled()
              and not window.next_step_button.isEnabled()
              and not window.next_phase_button.isEnabled())

    # The same helper must route controls to BatchWorker when it is the only
    # running worker; no real recipe loading or solver search is involved.
    batch_fake = FakeWorker()
    window.worker = None
    window.batch_worker = batch_fake
    window.pause_button.setEnabled(True)
    window.next_phase_button.setEnabled(True)
    window._toggle_pause()
    window._next_phase()
    ok &= run("batch Console controls use the active batch worker",
              batch_fake.calls == ["pause", "next phase"])

    window.deleteLater()
    app.processEvents()
    return ok


def check_tab_refresh_lifecycle() -> bool:
    """Issue #139: hidden tabs defer UI work, then catch up once.

    The small fake-session portion pins the gate's precedence/coalescing
    contract directly.  The real-window portion verifies the contract is
    actually installed around models, non-tab controls, and the embedded
    ingredient editor rather than merely existing as an unused helper.
    """
    print("Lifecycle-aware inactive-tab refresh (issue #139)")
    ok = True

    class FakeSession(QObject):
        chain_changed = Signal()
        snapshot_changed = Signal()
        live_tick = Signal()
        annotations_changed = Signal()

        def __init__(self):
            super().__init__()
            self.snapshot = object()

    fake = FakeSession()
    calls: list[str] = []
    gate = TabRefreshGate(
        fake,
        rebuild=lambda: calls.append("rebuild"),
        settled=lambda: calls.append("settled"),
        live=lambda: calls.append("live"),
        annotations=lambda: calls.append("annotations"))

    fake.chain_changed.emit()
    fake.snapshot_changed.emit()
    ok &= run("active structural update is immediate and coalesces its snapshot",
              calls == ["rebuild"], repr(calls))

    calls.clear()
    gate.set_active(False)
    fake.snapshot = object()
    fake.snapshot_changed.emit()
    fake.live_tick.emit()
    fake.annotations_changed.emit()
    ok &= run("hidden settled/live/annotation updates do no immediate work",
              not calls and gate.pending, repr(calls))
    gate.set_active(True)
    ok &= run("activation performs one strongest settled refresh",
              calls == ["settled"], repr(calls))

    calls.clear()
    gate.set_active(False)
    fake.live_tick.emit()
    fake.annotations_changed.emit()
    fake.snapshot = object()
    fake.snapshot_changed.emit()
    fake.snapshot = object()
    fake.chain_changed.emit()
    fake.snapshot_changed.emit()
    gate.set_active(True)
    ok &= run("hidden structural update supersedes every weaker invalidation",
              calls == ["rebuild"], repr(calls))

    calls.clear()
    fake.snapshot = object()
    fake.chain_changed.emit()
    fake.snapshot_changed.emit()
    fake.snapshot = object()
    fake.snapshot_changed.emit()
    ok &= run("a distinct later snapshot is not coalesced away",
              calls == ["rebuild", "settled"], repr(calls))

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    window.session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()

    def tab_index(title: str) -> int:
        return next(i for i in range(window.tabs.count())
                    if window.tabs.tabText(i) == title)

    def tab_view(title: str) -> QTableView:
        view = window.tabs.widget(tab_index(title)).findChild(QTableView)
        assert view is not None
        return view

    parameters_index = tab_index("Parameters")
    nutrients_index = tab_index("Nutrients")
    editor_index = tab_index("Edit Ingredient")
    parameters_view = tab_view("Parameters")
    nutrients_view = tab_view("Nutrients")
    parameters_model = parameters_view.model()
    nutrients_model = nutrients_view.model()

    # Loading while Console is current leaves every data tab stale.  Make
    # Parameters current once to populate it, then count a committed edit.
    window.tabs.setCurrentIndex(parameters_index)
    app.processEvents()
    parameter_resets: list[None] = []
    parameter_changes: list[tuple] = []
    nutrient_resets: list[None] = []
    nutrient_changes: list[None] = []
    parameters_model.modelReset.connect(lambda: parameter_resets.append(None))
    parameters_model.dataChanged.connect(
        lambda first, last: parameter_changes.append((first.row(), last.row())))
    nutrients_model.modelReset.connect(lambda: nutrient_resets.append(None))
    nutrients_model.dataChanged.connect(lambda *_: nutrient_changes.append(None))

    # A sentinel makes this independent of whether this particular edit
    # happens to alter one of the status line's displayed result values.
    window.status_label.setText("stale")
    gallons = window.session.snapshot.parameters["Gallons_Total"]
    window.session.edit_parameter("Gallons_Total", gallons + 1)
    ok &= run("active Parameters edit updates one stable row without reset",
              not parameter_resets and len(parameter_changes) == 1,
              f"resets={len(parameter_resets)}, changes={parameter_changes}")
    ok &= run("hidden Nutrients receives no reset or repaint during edit",
              not nutrient_resets and not nutrient_changes,
              f"resets={len(nutrient_resets)}, changes={len(nutrient_changes)}")
    ok &= run("save and status controls update synchronously outside tabs",
              window.save_layer_button.isEnabled()
              and window.status_label.text() != "stale")

    # The deferred chain change needs a rebuild on first activation.
    window.tabs.setCurrentIndex(nutrients_index)
    app.processEvents()
    ok &= run("first hidden structural catch-up rebuilds once",
              len(nutrient_resets) == 1, str(len(nutrient_resets)))

    # A later settled snapshot only repaints, retaining current row/scroll.
    chosen = nutrients_model.index(min(1, nutrients_model.rowCount() - 1), 0)
    nutrients_view.setCurrentIndex(chosen)
    scroll = nutrients_view.verticalScrollBar()
    scroll.setValue(min(1, scroll.maximum()))
    expected_row = nutrients_view.currentIndex().row()
    expected_scroll = scroll.value()
    nutrient_resets.clear()
    nutrient_changes.clear()
    window.tabs.setCurrentIndex(parameters_index)
    window.session.reevaluate()
    ok &= run("hidden settled refresh remains deferred",
              not nutrient_resets and not nutrient_changes)
    window.tabs.setCurrentIndex(nutrients_index)
    app.processEvents()
    ok &= run("settled catch-up repaints without resetting rows",
              not nutrient_resets and len(nutrient_changes) == 1,
              f"resets={len(nutrient_resets)}, changes={len(nutrient_changes)}")
    ok &= run("in-place catch-up preserves selection and scroll",
              nutrients_view.currentIndex().row() == expected_row
              and scroll.value() == expected_scroll,
              f"row={nutrients_view.currentIndex().row()}, scroll={scroll.value()}")

    # A synthetic changed live tick exercises the live path without a
    # CPU-heavy solve. An identical tick should now be a true no-op.
    nutrient_changes.clear()
    window.tabs.setCurrentIndex(parameters_index)
    old_snapshot = window.session.snapshot
    old_result = old_snapshot.result
    changed_ppm = dict(old_result.ppm)
    changed_ppm["N"] = changed_ppm.get("N", 0.0) + 1.0
    window.session.set_snapshot(
        replace(old_snapshot, result=replace(old_result, ppm=changed_ppm)),
        live=True)
    ok &= run("hidden live tick remains deferred", not nutrient_changes)
    window.tabs.setCurrentIndex(nutrients_index)
    app.processEvents()
    ok &= run("activation catches up deferred live columns",
              bool(nutrient_changes), str(len(nutrient_changes)))

    # app.py selects first, then changes tabs; the gate must still refresh
    # Edit Ingredient's selector from the latest formulation on activation.
    window.tabs.setCurrentIndex(parameters_index)
    window.session.load(list(CHAINS["LEAFY-100-ACID"]))
    product_name = next(product.name for product in window.session.formulation.products
                        if not _is_furniture(product))
    window._open_ingredient_editor(product_name)
    editor = window.tabs.widget(editor_index)
    ok &= run("programmatic Edit Ingredient navigation catches up its tab",
              window.tabs.currentIndex() == editor_index
              and editor._current_name == product_name
              and not editor._tab_refresh_gate.pending)

    window.close()
    window.deleteLater()
    return ok


def check_notes_panel_scoping_and_autosave() -> bool:
    """Issue #87: the Notes tab autosaves per scope, reseeds on recipe
    switch, and falls back exactly the way scoped cell flags already do.

    Copies data/ into a temp dir first, like the SOLVED-benchmark
    write_override_layer check above: unlike every other MainWindow-based
    check in this file, this one exercises real disk-writing
    session.set_scoped_flag/clear_scoped_flag calls, so it must not touch
    the real data/annotations.json.
    """
    print("Notes tab autosave and scoping (issue #87)")
    app = QApplication.instance() or QApplication([])
    ok = True
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        session = Session(data_dir=str(temp_data))
        session.load(list(CHAINS["LEAFY-100"]))
        widget = build_notes_panel(session)

        text_edit = widget.findChild(QPlainTextEdit)
        scope_combo = widget.findChild(ComboBox)
        clear_button = widget.findChild(QPushButton)
        annotations_path = temp_data / gui_flags.FILENAME

        ok &= run("Notes tab starts on recipe scope with no note",
                  scope_combo.currentData() == "recipe"
                  and text_edit.toPlainText() == ""
                  and not clear_button.isEnabled())

        text_edit.setPlainText("first recipe's note")
        widget._flush()
        saved = json.loads(annotations_path.read_text())
        ok &= run("typing at recipe scope autosaves to annotations.json",
                  saved["notes"]["recipe"]["recipes"][session.chain_key()]
                  == {"comment": "first recipe's note"})

        first_chain_key = session.chain_key()
        session.load(list(CHAINS["SUCCZ-60"]))
        ok &= run("switching recipes reseeds an empty note for the new chain",
                  text_edit.toPlainText() == ""
                  and not clear_button.isEnabled())

        scope_combo.setCurrentIndex(scope_combo.findData("everywhere"))
        text_edit.setPlainText("applies to every recipe")
        widget._flush()
        saved = json.loads(annotations_path.read_text())
        ok &= run("everywhere-scoped note saves independently of any chain",
                  saved["notes"]["recipe"]["everywhere"]
                  == {"comment": "applies to every recipe"})

        scope_combo.setCurrentIndex(scope_combo.findData("layers"))
        layer_list = widget.findChild(QListWidget)
        for i in range(layer_list.count()):
            item = layer_list.item(i)
            if item.data(Qt.UserRole) in {"LEAFY", "100"}:
                item.setCheckState(Qt.Checked)
        text_edit.setPlainText("linked layer note")
        widget._flush()
        layer_note = gui_flags.exact_flag(
            gui_flags.load_annotations(temp_data),
            gui_flags.CellKey("notes", "recipe"),
            gui_flags.FlagTarget.layer_group(["LEAFY", "100"]),
        )
        ok &= run("linked layer scope saves independently",
                  layer_note == {"comment": "linked layer note"})

        session.load(list(CHAINS["LEAFY-100"]))
        ok &= run("the first recipe's own note survived the everywhere edit",
                  text_edit.toPlainText() == "first recipe's note"
                  and session.chain_key() == first_chain_key)

        scope_combo.setCurrentIndex(scope_combo.findData("everywhere"))
        ok &= run("a chain with its own note can still see the everywhere scope",
                  text_edit.toPlainText() == "applies to every recipe")

        scope_combo.setCurrentIndex(scope_combo.findData("recipe"))
        text_edit.setPlainText("")
        widget._flush()
        saved = json.loads(annotations_path.read_text())
        ok &= run("emptying a note clears its record instead of storing blank text",
                  first_chain_key not in saved["notes"]["recipe"].get("recipes", {}))

        widget.deleteLater()
        app.processEvents()
    return ok


def check_grid_refresh_work_avoidance() -> bool:
    """Issue #145: ordinary resets retain fitted widths, unchanged live
    snapshots emit no paint work, and paired ingredient edits rebuild once."""
    print("Active-grid refresh work avoidance (issue #145)")
    app = QApplication.instance() or QApplication([])
    ok = True

    rows = [SimpleNamespace(value="short"), SimpleNamespace(value="long value")]
    spec = ColumnSpec(key="value", title="Value", kind="text",
                      tone="plain", get=lambda row: row.value)
    width_model = SpecTableModel(lambda: rows, lambda: [spec], None)
    width_view = make_grid(width_model)
    # Wider than the viewport so surplus redistribution cannot legitimately
    # alter it; the reset itself must leave it untouched.
    width_view.setColumnWidth(0, 1333)
    width_model.rebuild()
    ok &= run("ordinary model reset retains a fitted/user column width",
              width_view.columnWidth(0) == 1333,
              str(width_view.columnWidth(0)))
    width_view.deleteLater()

    session = Session()
    panel = build_ingredients_panel(session)
    session.load(list(CHAINS["LEAFY-100"]))
    app.processEvents()
    live_view = panel.findChild(QTableView)
    assert live_view is not None
    live_model = live_view.model()
    live_changes: list[tuple[int, int]] = []
    live_model.dataChanged.connect(
        lambda first, last: live_changes.append((first.row(), last.row())))

    session.set_snapshot(session.snapshot, live=True)
    ok &= run("unchanged live snapshot emits no cell repaint",
              not live_changes, repr(live_changes))

    old_snapshot = session.snapshot
    old_result = old_snapshot.result
    product = next(iter(old_result.doses))
    changed_doses = dict(old_result.doses)
    changed_doses[product] = changed_doses.get(product, 0.0) + 1.0
    session.set_snapshot(
        replace(old_snapshot, result=replace(old_result, doses=changed_doses)),
        live=True)
    ok &= run("changed live value repaints only its affected live cells",
              bool(live_changes), repr(live_changes))
    panel.deleteLater()

    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    product = next(product for product in session.formulation.products
                   if not _is_furniture(product) and not product.is_water)
    old_push = session.product_field_value(
        product.name, "push", session.product_spec(product.name).get("push", 0.0))
    old_bounce = session.product_field_value(
        product.name, "bounce", session.product_spec(product.name).get("bounce", False))
    chain_events: list[None] = []
    snapshot_events: list[None] = []
    session.chain_changed.connect(lambda: chain_events.append(None))
    session.snapshot_changed.connect(lambda: snapshot_events.append(None))
    before = session.undo_stack.count()
    session.push_product_field_edits(
        product.name, {"push": float(old_push or 0.0) + 1.0,
                       "bounce": not old_bounce},
        f"edit {product.name} controls")
    ok &= run("paired product fields create one undo step and one rebuild",
              session.undo_stack.count() == before + 1
              and len(chain_events) == 1 and len(snapshot_events) == 1,
              f"undo={session.undo_stack.count() - before}, "
              f"chain={len(chain_events)}, snapshot={len(snapshot_events)}")
    chain_events.clear()
    snapshot_events.clear()
    session.undo_stack.undo()
    ok &= run("undo restores the paired fields in one rebuild",
              not session.is_product_field_edited(product.name, "push")
              and not session.is_product_field_edited(product.name, "bounce")
              and len(chain_events) == 1 and len(snapshot_events) == 1,
              f"chain={len(chain_events)}, snapshot={len(snapshot_events)}")
    return ok


def check_audit_2026_10_04_gui_fixes() -> bool:
    """2026-10-04 audit, Phase 2: headless checks for the GUI fixes that can
    be confirmed without a live window (focus/timing behaviour needs a
    human look -- see the plan's live-check list)."""
    print("2026-10-04 audit: GUI fixes")
    app = QApplication.instance() or QApplication([])
    ok = True

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        session = Session(data_dir=str(temp_data))
        session.load(list(CHAINS["LEAFY-100"]))

        # 1. Notes: ticking layer boxes must not delete a linked group note.
        session.set_scoped_flag(
            "notes", "recipe", None,
            gui_flags.FlagTarget.layer_group(["LEAFY", "100"], linked=True),
            comment="group note")
        widget = build_notes_panel(session)
        scope_combo = widget.findChild(ComboBox)
        layer_list = widget.layer_list
        ok &= run("the panel opens on the linked group's layer scope",
                  scope_combo.currentData() == "layers"
                  and widget.text_edit.toPlainText() == "group note")
        # Untick then re-tick the members one at a time: each step shows a
        # different (empty) layer set, which used to clear the group's note.
        for state in (Qt.Unchecked, Qt.Checked):
            for name in ("LEAFY", "100"):
                for i in range(layer_list.count()):
                    item = layer_list.item(i)
                    if item.data(Qt.UserRole) == name:
                        item.setCheckState(state)
                        break
                app.processEvents()
        stored = json.loads((temp_data / gui_flags.FILENAME).read_text())
        groups = stored["notes"]["recipe"]["layers"]
        ok &= run("ticking layer boxes keeps the linked group's note on disk",
                  any(g["flag"].get("comment") == "group note" for g in groups),
                  repr(groups))
        ok &= run("the ticked group's note is shown in the editor",
                  widget.text_edit.toPlainText() == "group note")
        widget.deleteLater()

        # 2. load() clears the undo history; a failing load is atomic.
        session.push_edit("pH", 5.5)
        ok &= run("an edit lands on the undo stack",
                  session.undo_stack.count() == 1)
        previous_chain = list(session.chain)
        try:
            session.load(["NO_SUCH_LAYER"])
            raised = False
        except KeyError:
            raised = True
        ok &= run("a failing load raises and leaves chain and edits untouched",
                  raised and session.chain == previous_chain
                  and session.edits == {"pH": 5.5}
                  and session.undo_stack.count() == 1)
        session.load(previous_chain)
        ok &= run("a successful load clears undo history and edits",
                  session.undo_stack.count() == 0 and not session.edits)

        # 10. push_edit ignores None names and no-op values.
        session.push_edit(None, 1.0)
        session.push_edit("pH", session.snapshot.parameters["pH"])
        ok &= run("push_edit refuses a None name and a no-op value",
                  session.undo_stack.count() == 0 and not session.edits)
        product = next(p for p in session.formulation.products
                       if p.kind == "product")
        session.push_product_field_edit(
            product.name, "purity", session.product_spec(product.name).get("purity"))
        ok &= run("push_product_field_edit refuses a no-op value",
                  session.undo_stack.count() == 0)

        # 8. flag fields: None clears, UNSET leaves alone.
        cell = ("parameters", "pH", None)
        session.set_scoped_flag(*cell, gui_flags.FlagTarget.everywhere(),
                                color="red", comment="why")
        session.set_scoped_flag(*cell, gui_flags.FlagTarget.everywhere(),
                                color=None)
        flag = session.get_flag(*cell)
        ok &= run("color=None clears the colour and keeps the comment",
                  flag == {"comment": "why"}, repr(flag))
        session.set_scoped_flag(*cell, gui_flags.FlagTarget.everywhere(),
                                comment=gui_flags.UNSET, color="blue")
        ok &= run("UNSET leaves a field as it was",
                  session.get_flag(*cell) == {"color": "blue", "comment": "why"},
                  repr(session.get_flag(*cell)))
        session.set_scoped_flag(*cell, gui_flags.FlagTarget.everywhere(),
                                color=None, comment=None)
        ok &= run("clearing both fields removes the flag",
                  session.get_flag(*cell) is None)

        # 7. detach_selected survives the dialog being closed.
        session.set_scoped_flag(
            "notes", "recipe", None,
            gui_flags.FlagTarget.layer_group(["LEAFY", "100"], linked=True),
            comment="linked")
        dialog = FlagDialog(
            records=session.flag_records("notes", "recipe"),
            chain=session.chain, regular_layers=["LEAFY", "100"])
        dialog.detach_check.setChecked(True)
        dialog.accept()
        ok &= run("detach_selected reads a plain attribute after the dialog closes",
                  not dialog.detach_check.isVisible()
                  and dialog.detach_selected() is True)

    # 5. A row with no backing parameter name is not editable.
    nutrient_session = Session()
    nutrient_session.load(list(CHAINS["LEAFY-100"]))
    rows = nutrients_panel.build_rows(nutrient_session)
    inapplicable = next(r for r in rows if r.target_name("min") is None)
    applicable = next(r for r in rows if r.target_name("min"))
    min_column = next(c for c in columns_for(nutrients_panel.PANEL)
                      if c.key == "min")
    ok &= run("nutrient target cells are editable only with a backing name",
              not min_column.editable(inapplicable)
              and min_column.editable(applicable))

    # 3/6. MainWindow: solve lock, and Advanced ticks survive a list rebuild.
    window = MainWindow()
    window.session.load(list(CHAINS["LEAFY-100"]))
    first_name = window.layer_list.item(0).text()
    window.layer_list.item(0).setCheckState(Qt.Checked)
    window._refresh_layer_lists()
    ok &= run("rebuilding the Advanced layer list keeps ticked layers",
              window.layer_list.item(0).checkState() == Qt.Checked
              and window.layer_list.item(0).text() == first_name)
    window._set_solve_locked(True)
    ok &= run("a running solve disables Load, the layer rail and Save as layer",
              not window.load_recipe_button.isEnabled()
              and not window.advanced_box.isEnabled()
              and not window.save_layer_button.isEnabled())
    window.session.push_edit("pH", window.session.snapshot.parameters["pH"] + 0.1)
    ok &= run("a pending edit cannot re-enable Save as layer mid-solve",
              not window.save_layer_button.isEnabled())
    window._set_solve_locked(False)
    ok &= run("unlocking restores Load and Save as layer",
              window.load_recipe_button.isEnabled()
              and window.save_layer_button.isEnabled())

    # Issue #190: the finish handlers run while the worker's thread can still
    # read as running, and session.adopt emits snapshot_changed synchronously
    # inside them -- the status line must be the settled one anyway.
    class _StillRunning:
        driver = None

        def isRunning(self) -> bool:
            return True

    formulation = window.session.formulation
    settled = window.session.snapshot
    window._solving = True
    window.worker = _StillRunning()
    window.session.set_snapshot(
        Snapshot(formulation=formulation, result=settled.result, phase="LIMITS"),
        live=True)
    ok &= run("mid-solve the status line reads as current best",
              window.status_label.text().startswith("current best"),
              window.status_label.text()[:40])
    window._finished(formulation, settled.result, None, reconcile=False, phases=())
    ok &= run("#190 _finished settles the status line while the worker still "
              "reads as running",
              window.status_label.text().startswith("quality"),
              window.status_label.text()[:40])
    window.worker = None
    window._solving = True
    window.batch_worker = _StillRunning()
    window.session.set_snapshot(
        Snapshot(formulation=formulation, result=settled.result, phase="LIMITS"),
        live=True)
    window._batch_all_finished()
    ok &= run("#190 _batch_all_finished settles the status line while the "
              "batch worker still reads as running",
              window.status_label.text().startswith("quality"),
              window.status_label.text()[:40])
    window.batch_worker = None
    window.close()

    # 10. A density spin left at 0 over an unset density commits nothing.
    editor_session = Session()
    editor_session.load(list(CHAINS["LEAFY-100"]))
    editor = build_ingredient_editor_panel(editor_session)
    app.processEvents()
    # No shipped liquid has an unset density, so unset one as a pending edit.
    liquid = next(p for p in editor_session.formulation.products
                  if p.unit == "mL" and p.kind == "product"
                  and editor_session.product_spec(p.name).get("density_g_ml"))
    editor_session.push_product_field_edit(liquid.name, "density_g_ml", None)
    app.processEvents()
    editor.select_product(liquid.name)
    app.processEvents()
    before = editor_session.undo_stack.count()
    editor.density_spin.setValue(0.0)
    editor.density_spin.editingFinished.emit()
    ok &= run("a density spin left at 0 with no baseline commits nothing",
              editor_session.undo_stack.count() == before
              and editor_session.product_field_value(
                  liquid.name, "density_g_ml", "absent") is None)
    editor.deleteLater()
    return ok


def check_issue202_evidence_view_and_range_guard() -> bool:
    """Issue #202: the ingredient editor's range cells are locked for every
    evidence product (an edit used to raise in QUndoCommand.redo and leave a
    no-op undo step), and a read-only Evidence section shows each layer. All
    cases drive the real panel."""
    print("Issue #202 evidence view and range-cell guard")
    app = QApplication.instance() or QApplication([])
    record_digest = lambda: {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in sorted(glob.glob(str(data_dir() / "products" / "*.json")))}
    before = record_digest()
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ingredient_editor_panel(session)
    app.processEvents()
    editor = panel.composition_editor
    section = panel.evidence_section

    def derived_low(name: str) -> float:
        assert session.formulation is not None
        low = session.formulation.by_name[name].composition_low
        assert low is not None
        return low["Ca"]

    def select(name: str) -> str:
        panel.select_product(name)
        app.processEvents()
        return panel.evidence_text.toPlainText()

    formulation = session.formulation
    assert formulation is not None
    specs = {p.name: session.product_spec(p.name)
             for p in formulation.products}
    evidence_names = [n for n, spec in specs.items() if has_evidence(spec)
                      and not spec.get("acid_stock")]
    ok = run("the data set has evidence products to test",
             len(evidence_names) >= 30, f"{len(evidence_names)} products")

    # Range cells: locked with an explanation for every evidence product.
    locked = []
    for name in evidence_names:
        select(name)
        spins = [*editor._low_spins.values(), *editor._high_spins.values(),
                 *editor._clear_buttons.values()]
        locked.append(spins and not any(w.isEnabled() for w in spins)
                      and all("composition_evidence" in w.toolTip()
                              and "in the data folder" in w.toolTip()
                              for w in spins) and editor.range_locked
                      and panel._has_evidence)
    ok &= run("Low/High/Clear are disabled with a tooltip for every "
              "evidence product", all(locked), f"{sum(map(bool, locked))}/{len(locked)}")
    select("Ca Prills")
    ok &= run("the locked cells show the derived range, not blanks",
              abs(editor._raw(editor._low_spins["Ca"].value())
                  - derived_low("Ca Prills"))
              < 1e-5 and editor._low_spins["Ca"].optional_value() is not None)
    before_stack = session.undo_stack.count()
    editor._low_spins["Ca"].setValue(editor._low_spins["Ca"].value() + 1.0)
    app.processEvents()
    ok &= run("a forced range edit pushes no command, raises nothing and "
              "leaves no pending edit",
              session.undo_stack.count() == before_stack
              and not session.product_edits)
    select("Ca Prills")
    ok &= run("a reload restores the derived value",
              abs(editor._raw(editor._low_spins["Ca"].value())
                  - derived_low("Ca Prills"))
              < 1e-5)
    select("Tap H2O")
    ok &= run("a water keeps editable lab ranges and no Evidence section",
              editor._low_spins["HCO3"].isEnabled() and not editor.range_locked
              and section.isHidden() and not panel._has_evidence)
    plain = next(n for n, spec in specs.items()
                 if not has_evidence(spec) and spec.get("kind") == "product"
                 and not spec.get("acid_stock"))
    select(plain)
    ok &= run(f"{plain} (no evidence) keeps its editor behaviour and has no "
              "Evidence section",
              not editor.range_locked and section.isHidden()
              and editor._low_spins[next(iter(editor._low_spins))].isEnabled())
    select("Tap H2O")
    select("KNO3")
    ok &= run("the lock follows a product switch (water -> evidence)",
              editor.range_locked)

    # Section content per class.
    text = select("MaxiBloom")
    ok &= run("assay blend: basis, assays, floor, table, titration",
              not section.isHidden() and "Basis: assay" in text
              and "Assay " in text and "Stoichiometric floor" in text
              and "Composition: label, low / central / high" in text
              and "Titration endpoints" in text and "Provenance" in text)
    text = select("Resinator")
    ok &= run("prior blend: population and paired endpoints",
              "Basis: prior" in text and "Inspection population" in text
              and "paired: content and bound protons" in text)
    text = select("KH2PO4")
    ok &= run("spec salt: assay range and source",
              "Basis: spec" in text and "Spec assay 98.077" in text
              and "uralchem" in text)
    text = select("NaHCO3")
    ok &= run("NaHCO3: spec, effective purity, INFERRED grade, uptake",
              "Spec assay 99" in text and "effective purity 0.987525" in text
              and "INFERRED" in text and "Uptake 0 % to 2 %" in text)
    text = select("KHCO3")
    ok &= run("KHCO3: BRAND UNVERIFIED shown",
              "BRAND UNVERIFIED" in text and "effective purity 0.99" in text)
    text = select("Ca Prills")
    ok &= run("water-layer salt: uptake and observation",
              "Water (judgment)" in text and "Observed:" in text)
    html = panel.evidence_text.toHtml()
    ok &= run("judgment layers carry the dark-amber colour",
              "a8610a" in html.lower())
    text = select("FeSO4.7H2O.Na4EDTA")
    ok &= run("stock layer: weighing, volume, evaporation, resolved state",
              "Stock preparation (judgment)" in text and "weighing" in text.lower()
              and "Resolved state: stock solution" in text)
    text = select("H2SO4 (60.3%)")
    ok &= run("acid: strength range with its basis; range cells keep their "
              "existing disabled state",
              "Acid strength range" in text
              and "Basis: Equal-starting-volume" in text
              and not any(spin.isEnabled()
                          for spin in editor._low_spins.values()))
    ok &= run("a product without evidence hides the section",
              (select(plain), section.isHidden())[1])

    # Follows edits, undo/redo, layer switch, and the stock/powder switch.
    select("Ca Prills")
    first = panel.evidence_text.toPlainText()
    ca_spin = editor._spins["Ca"]
    ca_spin.setValue(ca_spin.value() + 1.0)
    app.processEvents()
    edited = panel.evidence_text.toPlainText()
    ok &= run("a label edit refreshes the section", edited != first)
    session.undo_stack.undo()
    app.processEvents()
    ok &= run("undo restores it", panel.evidence_text.toPlainText() == first)
    session.undo_stack.redo()
    app.processEvents()
    ok &= run("redo reapplies it", panel.evidence_text.toPlainText() == edited)
    session.undo_stack.undo()
    app.processEvents()
    session.load(list(CHAINS["SUCCZ-60"]))
    app.processEvents()
    ok &= run("a layer switch keeps the section and the lock",
              not section.isHidden() and editor.range_locked
              and "Water (judgment)" in panel.evidence_text.toPlainText())
    select("FeNa-EDDHA")
    powder = panel.evidence_text.toPlainText()
    session.push_edit("Stock_FeNa_EDDHA", True)
    app.processEvents()
    stock = panel.evidence_text.toPlainText()
    ok &= run("the FeNa-EDDHA stock/powder switch refreshes the section",
              "Resolved state: powder" in powder
              and "Resolved state: stock solution" in stock
              and "Stock_FeNa_EDDHA = true" in stock)
    session.undo_stack.undo()
    app.processEvents()
    ok &= run("...and undoing it restores the powder state",
              "Resolved state: powder" in panel.evidence_text.toPlainText())

    # Missing derived values: no exception.
    bare = SimpleNamespace(purity=None, label_composition={},
                           composition={}, composition_low=None,
                           composition_high=None, range_provenance={},
                           proton_band={}, stock_parameter=None)
    try:
        blocks = evidence_blocks(bare, {"composition_evidence": {
            "content": {"basis": "spec"}, "water": {"uptake": {
                "low": 0.0, "high": 0.01}}, "titration": {}}}, None)
        render_html(blocks)
        none_ok = True
    except Exception as exc:                       # pragma: no cover
        none_ok = False
        print("   ", repr(exc))
    ok &= run("evidence with every derived value None renders without an "
              "exception", none_ok)

    # Tooltips.
    select("NaHCO3")
    ok &= run("purity tooltip names record and effective purity",
              "Record purity 1" in panel.purity_spin.toolTip()
              and "Effective purity is 0.987525" in panel.purity_spin.toolTip())
    select(plain)
    ok &= run("...and is empty without evidence",
              panel.purity_spin.toolTip() == "")
    ok &= run("parameter tooltips carry the defaults note",
              "stock solution" in session.describe_parameter("Stock_FeNa_EDDHA")
              and "Judgment" in session.describe_parameter(
                  "CO2_Exchange_Fraction_Low")
              and "Judgment" in session.describe_parameter(
                  "CO2_Exchange_Fraction_High"))
    session.load(list(CHAINS["SUCCZ-60"]))
    rows = build_ph_rows(session)
    sections = {row.title.split("  (")[0]: row for row in rows
                if isinstance(row, SectionRow)}
    model = SpecTableModel(lambda: build_ph_rows(session),
                           lambda: columns_for("ph_model"), session)
    tips = {title: str(model.data(model.index(rows.index(sections[title]), 0),
                                  Qt.ToolTipRole) or "")
            for title in ("Acid demand and dose band",
                          "Proton-source band dimensions (Δ low / high)",
                          "Staged acid dosing")}
    ok &= run("pH-tab band section headers explain themselves",
              all(tips.values()) and "worst case" in tips[
                  "Acid demand and dose band"].lower()
              and "root-sum-square" in tips["Acid demand and dose band"])

    # Read-only: opening every evidence product wrote nothing.
    for name in evidence_names:
        select(name)
    panel.deleteLater()
    ok &= run("record JSON is byte-identical after opening every evidence "
              "product", record_digest() == before)
    return ok


def check_ingredient_editor_range_editing() -> bool:
    """Issue #99: Edit Ingredient's Low/High columns. Tap H2O carries a
    real, on-disk composition_low/composition_high (checked via its own
    data/products/ file while planning this), so it's the natural fixture
    for a round trip: the loaded values show up, a live edit commits both
    fields as one undo step, per-row Clear removes an override (undoably),
    and switching Kind away from water disables the columns."""
    print("Ingredient editor Low/High range editing (issue #99)")
    app = QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(CHAINS["LEAFY-100"]))
    panel = build_ingredient_editor_panel(session)
    app.processEvents()

    tap = next((product.name for product in session.formulation.products
                     if product.name == "Tap H2O"), None)
    ok = run("Tap H2O is in this chain", tap is not None)
    if tap is None:
        panel.deleteLater()
        return ok

    panel.select_product(tap)
    app.processEvents()
    editor = panel.composition_editor
    ok &= run("HCO3 Low loads from the on-disk override",
              "HCO3" in editor._low_keys
              and abs(editor._raw(editor._low_spins["HCO3"].value()) - 440.0) < 1e-6)
    ok &= run("HCO3 High loads from the on-disk override",
              "HCO3" in editor._high_keys
              and abs(editor._raw(editor._high_spins["HCO3"].value()) - 570.0) < 1e-6)
    ok &= run("Low/High are enabled for a water product",
              editor._low_spins["HCO3"].isEnabled())

    before = session.undo_stack.count()
    ca_low_spin = editor._low_spins["Ca"]
    ca_low_spin.setValue(ca_low_spin.value() + 1.0)
    ok &= run("editing a Low cell commits composition_low/composition_high "
              "as one undo step",
              session.undo_stack.count() == before + 1
              and session.is_product_field_edited(tap, "composition_low")
              and session.is_product_field_edited(tap, "composition_high"))
    committed_low = session.product_field_value(tap, "composition_low")
    ok &= run("the committed composition_low carries the new Ca value",
              committed_low is not None
              and abs(committed_low.get("Ca", 0.0) - editor._raw(ca_low_spin.value()))
                  < 1e-9)

    before = session.undo_stack.count()
    editor._clear_buttons["HCO3"].click()
    app.processEvents()
    ok &= run("Clear removes the HCO3 override (one more undo step)",
              session.undo_stack.count() == before + 1
              and "HCO3" not in editor._low_keys
              and "HCO3" not in editor._high_keys)
    ok &= run("...and leaves both cleared cells visibly blank",
              editor._low_spins["HCO3"].optional_value() is None
              and editor._high_spins["HCO3"].optional_value() is None)
    committed_low_after_clear = session.product_field_value(
        tap, "composition_low")
    ok &= run("...and the cleared key is actually gone from the committed dict",
              committed_low_after_clear is not None
              and "HCO3" not in committed_low_after_clear)

    ok &= run("Clear is itself undoable",
              session.undo_stack.canUndo())
    session.undo_stack.undo()
    app.processEvents()
    ok &= run("undoing Clear restores the HCO3 override in the committed field",
              (session.product_field_value(tap, "composition_low") or {})
              .get("HCO3") == 440.0)

    # Issue #222: Tap H2O's impurity metals Co, Mo, Zn are
    # `in_composition` (waters only), so its switch is refused with a
    # message: no exception, Kind and undo stack unchanged.
    import sys
    from fertz_gui.panels import ingredient_editor as editor_module
    raised: list = []
    warned: list = []
    old_hook, old_warning = sys.excepthook, editor_module.QMessageBox.warning
    sys.excepthook = lambda *args: raised.append(args)
    editor_module.QMessageBox.warning = staticmethod(
        lambda *args, **kwargs: warned.append(args))
    try:
        before = session.undo_stack.index()
        shown = (editor.values(), editor._raw(editor._low_spins["HCO3"].value()),
                 editor._raw(editor._high_spins["HCO3"].value()))
        panel.kind_combo.setCurrentText("product")
        app.processEvents()
        ok &= run("a refused Kind switch shows the water's values again (no ppm/% "
                  "rescale left behind)",
                  (editor.values(),
                   editor._raw(editor._low_spins["HCO3"].value()),
                   editor._raw(editor._high_spins["HCO3"].value())) == shown,
                  f"HCO3 {editor.values().get('HCO3')} vs {shown[0].get('HCO3')}")
        ok &= run("a water with in_composition impurities refuses the Kind "
                  "switch without an exception (issue #222)",
                  not raised and len(warned) == 1)
        ok &= run("...leaves Kind, the spec and the undo stack unchanged",
                  panel.kind_combo.currentText() == "water"
                  and session.product_field_value(tap, "kind") is None
                  and session.product_spec(tap).get("kind") == "water"
                  and session.undo_stack.index() == before)
        ok &= run("...and the message names the metals to change first",
                  all(metal in (panel.last_kind_refusal or "")
                      for metal in ("Co", "Mo", "Zn")))
        ok &= run("...and Low/High stay editable for the still-water product",
                  editor._low_spins["HCO3"].isEnabled())

        # A water without in_composition entries switches as before.
        rain = next((product.name for product in session.formulation.products
                     if product.name == "Rain"), None)
        ok &= run("Rain is in this chain", rain is not None)
        if rain is not None:
            panel.select_product(rain)
            app.processEvents()
            before = session.undo_stack.index()
            panel.kind_combo.setCurrentText("product")
            app.processEvents()
            ok &= run("switching Rain's Kind away from water commits one "
                      "undo step, unrefused",
                      not raised and len(warned) == 1
                      and panel.last_kind_refusal is None
                      and session.undo_stack.index() == before + 1
                      and session.product_field_value(rain, "kind") == "product",
                      f"raised {len(raised)}, warned {len(warned)}, undo "
                      f"+{session.undo_stack.index() - before}, kind "
                      f"{session.product_field_value(rain, 'kind')!r}")
            ok &= run("...and retains editable Low/High",
                      editor._low_spins["HCO3"].isEnabled()
                      and editor._high_spins["HCO3"].isEnabled()
                      and editor._clear_buttons["HCO3"].isEnabled(),
                      f"{editor._low_spins['HCO3'].isEnabled()} "
                      f"{editor._high_spins['HCO3'].isEnabled()} "
                      f"{editor._clear_buttons['HCO3'].isEnabled()}")
            session.undo_stack.undo()
            app.processEvents()
    finally:
        sys.excepthook = old_hook
        editor_module.QMessageBox.warning = old_warning

    panel.deleteLater()
    return ok


def check_edit_ratio_dialog_keeps_operands() -> bool:
    """"Edit ratio..." opens on every block, and saving it untouched keeps
    the definition, sums included (operands are stored as nutrient lists)."""
    print("Edit ratio dialog keeps each block's operands")
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_data = Path(temp_dir) / "data"
        shutil.copytree(data_dir(), temp_data)
        session = Session(data_dir=str(temp_data))
        session.load(list(CHAINS["LEAFY-100"]))
        fields = ("kind", "numerator", "denominator", "nutrient")

        def definitions():
            return {block["label"]: tuple(block.get(f) for f in fields)
                    for block in session.formulation.ratio_blocks}

        before = definitions()
        refused = []
        for label in before:
            block = next(b for b in session.formulation.ratio_blocks
                         if b["label"] == label)
            dialog = EditRatioDialog(session, block)
            dialog._accept()
            if dialog.result() != QDialog.Accepted:
                refused.append(f"{label}: {dialog.error_label.text()}")
        app.processEvents()
        changed = [label for label, value in definitions().items()
                   if value != before[label]]
        sums = [value for value in before.values() if len(value[1] or ()) > 1]
        ok = run("every untouched save is accepted", not refused,
                 f"refused: {refused}")
        ok &= run("every definition survives an untouched save",
                  not changed, f"changed: {changed}")
        ok &= run("the sweep covered a summed operand", bool(sums))
    return ok


def main() -> int:
    ok = check_wslg_combo_popup_workaround()
    print()
    ok &= check_rate_chart_axes()
    print()
    ok &= check_ppm_reconciliation()
    print()
    ok &= check_ratio_panel_agrees_with_scorer()
    print()
    ok &= check_breakdown_sums_agree_with_scorer()
    print()
    ok &= check_toxic_panel_agrees_with_scorer()
    print()
    ok &= check_breakdown_flag_is_pure_bookkeeping()
    print()
    ok &= check_contribution_grid_reconciles_exactly()
    print()
    ok &= check_zero_contribution_cells_are_blank()
    print()
    ok &= check_zero_composition_cells_are_blank()
    print()
    ok &= check_ingredient_composition_precision()
    print()
    ok &= check_precision_column_decisions()
    print()
    ok &= check_ingredients_contributions_ppm_precision()
    print()
    ok &= check_water_composition_unit_is_on_section_header()
    print()
    ok &= check_product_sections_follow_display_order()
    print()
    ok &= check_new_ingredient_has_no_worksheet_row()
    print()
    ok &= check_composition_range_rows()
    print()
    ok &= check_water_expansion_spans()
    print()
    ok &= check_water_detail_flags()
    print()
    ok &= check_issue147_154_168_annotation_scope()
    print()
    ok &= check_issue198_band_rows()
    print()
    ok &= check_model_owned_flag_scopes()
    print()
    ok &= check_scoped_cell_flags()
    print()
    ok &= check_notes_bucket_scoping()
    print()
    ok &= check_all_grid_flag_hooks()
    print()
    ok &= check_issue189_live_score_breakdown()
    print()
    ok &= check_issue160_carbonate_stress_rows()
    ok &= check_issue180_proton_balance_warning()
    print()
    ok &= check_driver_run_breakdown_matches_plain()
    print()
    ok &= check_solved_result_persistence()
    print()
    ok &= check_issue88_snapshot_persistence()
    print()
    ok &= check_save_layer_selection()
    print()
    ok &= check_supplementary_water_acid_checkbox()
    print()
    ok &= check_supplementary_water_buffer_checkbox()
    print()
    ok &= check_bool_column_checkbox_flags()
    print()
    ok &= check_bool_column_checkbox_toggle()
    print()
    ok &= check_bool_column_checkbox_raw_int_roundtrip()
    print()
    ok &= check_grid_checkboxes_centered()
    print()
    ok &= check_bool_column_checkbox_real_multiclick()
    print()
    ok &= check_percent_editor_percentage_points()
    ok &= check_share_edit_multi_parameter_undo()
    print()
    ok &= check_bool_column_editor_dropped()
    print()
    ok &= check_parameters_value_column_bool_roundtrip()
    print()
    ok &= check_parameters_group_by_nutrient()
    print()
    ok &= check_ingredient_editor_rate_term_paging()
    print()
    ok &= check_ingredient_editor_live_commit()
    print()
    ok &= check_ingredient_editor_frozen_lists_refresh()
    print()
    ok &= check_ingredient_editor_rate_mode_round_trip()
    print()
    ok &= check_ingredient_editor_rate_widgets_always_visible()
    print()
    ok &= check_ingredient_editor_save_button_present()
    print()
    ok &= check_console_pause_and_next_phase_controls()
    print()
    ok &= check_tab_refresh_lifecycle()
    print()
    ok &= check_notes_panel_scoping_and_autosave()
    print()
    ok &= check_edit_ratio_dialog_keeps_operands()
    print()
    ok &= check_grid_refresh_work_avoidance()
    print()
    ok &= check_ingredient_editor_range_editing()
    print()
    ok &= check_issue202_evidence_view_and_range_guard()
    print()
    ok &= check_issue86_npk_summary()
    print()
    ok &= check_issue134_edta_block()

    ok &= check_audit_2026_10_04_gui_fixes()
    print()
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
