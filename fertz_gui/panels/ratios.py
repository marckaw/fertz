"""
Ratio checks -- all twenty-two ratio_blocks rows (five that started life
as "wide" blocks -- Ca:N, K:Ca, Mg:N, K:Mg, Ca:Mg -- compact ones,
plus the HCO3 nutrient band and five composite-operand checks; the wide/compact split was the sheet's own
physical layout, not a conceptual distinction -- both kinds share one
column set here, so they render as a single flowing list, no SectionRow
between them) and the nutrient-combination checks (NH4+U:N, NH4+U:N ideal,
U:N, N:P2O5, K2O:N -- rows 118-123) that have no ratio_blocks entry of
their own.

Every ratio_blocks-backed row calls Formulation._block_value -- the exact
staticmethod Formulation._ratio_block_errors itself calls -- so this panel
cannot disagree with the score; it only exposes what the score already
computed and discarded (which of nine water combinations is actually
binding, something the sheet never surfaced). The composite-operand rows
(N:P2O5, K2O:N, ...) are ordinary ratio_blocks entries (`term_prefix:
"composite"`) on the same RatioRow path, so no special-casing applies.

Only one of the nine water-combination columns (A:A) is visible by
default. The other eight become a column-chooser discovery (M8.3) or
M17.4's per-row 3x3 detail view, rather than a second table widget, since
ColumnSpec.visible already exists precisely to make an optional column
cheap.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout, QLabel, QMenu, QSplitter, QVBoxLayout, QWidget)

from fertz import chelation, errors, ions, reporting

from .. import formatting
from ..columns import ColumnSpec, columns_for, register_columns
from ..registry import panel
from ..rows import RatioRow, SectionRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import add_flag_actions, make_grid
from .edit_ratio import EditRatioDialog
from .new_ratio import NewRatioDialog

PANEL = "ratios"

VARIANT_LABELS = ["L:L", "L:A", "L:H", "A:L", "A:A", "A:H", "H:L", "H:A", "H:H"]
# M17.3: L:L/H:H dropped from default visibility -- nine always-visible
# variant columns was noise; A:A (plus the "Worst combo"/"Error" columns
# just to its right) already says what matters day to day. Still reachable
# via the column chooser, and via M17.4's per-row 3x3 detail view.
_DEFAULT_VISIBLE_VARIANTS = {"A:A"}


def _bound_set(key: str):
    return lambda row, value: row.session.push_edit(row.block.get(f"{key}_name"), value)


def _bound_editable(key: str):
    """A bound with no `<key>_name` parameter (a cached-literal-only block)
    has nothing to edit through push_edit. The Si block's Min cell (#214)
    shows the live floor, a derived value, so it is read-only."""
    if key == "min":
        return lambda row: bool(row.block.get("min_name")) and not row.min_shows_live_floor
    return lambda row: bool(row.block.get(f"{key}_name"))


def _bound_dirty(key: str):
    return lambda row: bool(row.block.get(f"{key}_name") and row.session.is_edited(row.block[f"{key}_name"]))


def _variant_column(label: str) -> ColumnSpec:
    return ColumnSpec(
        key=f"variant_{label.replace(':', '_')}", title=label,
        # The parenthetical (Low:Avg:High, numerator:denominator) explainer
        # this band used to carry moved to the per-cell tooltip below --
        # M9.3, once M9.2's real spanning band gave the group label actual
        # screen real estate to overflow in (it visibly truncated).
        group="Water combo",
        fmt="{:.3f}", live=True,
        visible=label in _DEFAULT_VISIBLE_VARIANTS,
        get=lambda r, _label=label: r.values.get(_label),
        tooltip=lambda r, _label=label: (
            f"{r.label} under the {_label} water combination "
            f"(Low:Avg:High, numerator:denominator)"
            + (" -- the A:A ideal check's own basis" if _label == "A:A" else "")))


# No explicit widths -- the grid's one-time display-width fit handles this
# panel on its own, with no hand-maintained measurement table needed.
register_columns(PANEL, [
    ColumnSpec(key="label", title="Ratio", kind="text", tone="plain",
               get=lambda r: r.label),
    ColumnSpec(key="kind", title="Kind", kind="text", tone="plain",
               visible=False, get=lambda r: r.kind,
               tooltip=lambda r: ("ratio (numerator:denominator) | nutrient "
                                  "(bare concentration) | composite (an "
                                  "inline check, not a ratio_blocks row)")),

    # HCO3's band displays as residual (post-acid) ppm -- 30/60/90, the
    # figure the user's intent is actually written in -- via RatioRow's
    # display_minimum/display_ideal/display_maximum, a no-op passthrough
    # for every other block. .minimum/.ideal/.maximum (raw) stay what
    # scoring/RatioDetailView read; only these three cells' tooltips carry
    # the raw equivalent.
    ColumnSpec(key="min", title="Min", group="Band", fmt="{:g}", tone="input",
               get=lambda r: r.display_minimum, set=_bound_set("min"), editable=_bound_editable("min"), dirty=_bound_dirty("min"),
               tooltip=lambda r: r.min_tooltip("the low end of the acceptable band")),
    ColumnSpec(key="ideal", title="Ideal", group="Band", fmt="{:g}",
               tone="input", get=lambda r: r.display_ideal, set=_bound_set("ideal"), editable=_bound_editable("ideal"), dirty=_bound_dirty("ideal"),
               tooltip=lambda r: r._bound_tooltip(
                   "checked only on the A:A (average water) "
                   "case -- a preference about the typical "
                   "mix, not a constraint the extremes must "
                   "also satisfy", r.ideal)),
    ColumnSpec(key="max", title="Max", group="Band", fmt="{:g}", tone="input",
               get=lambda r: r.display_maximum, set=_bound_set("max"), editable=_bound_editable("max"), dirty=_bound_dirty("max"),
               tooltip=lambda r: r._bound_tooltip(
                   "the high end of the acceptable band", r.maximum)),

    # issue #110: the worst-of-nine value and which combination produced it
    # sit immediately right of A:A (VARIANT_LABELS[4]) rather than after all
    # nine variants -- only A:A is visible by default, and the other eight
    # exist purely for the column chooser (M8.3)/detail view (M17.4), so
    # they'd otherwise separate this pair from the number it explains.
    *[_variant_column(label) for label in VARIANT_LABELS[:5]],

    ColumnSpec(key="worst_value", title="Worst", group="Water combo",
               fmt="{:.3f}", live=True, get=lambda r: r.worst_value,
               tooltip=lambda r: ("the actual value of whichever water "
                                  "combination is binding -- paired with "
                                  "Worst combo/Error just to the right")),
    ColumnSpec(key="worst_variant", title="Worst combo", group="Water combo",
               kind="text", tone="plain", live=True, get=lambda r: r.worst_variant,
               tooltip=lambda r: ("which of the nine water combinations is "
                                  "actually costing score -- the sheet only "
                                  "ever showed the combinations, never "
                                  "which one binds")),

    *[_variant_column(label) for label in VARIANT_LABELS[5:]],

    ColumnSpec(key="worst_error", title="Error", group="Score", fmt="{:.4f}",
               live=True, heat=lambda r: r.band_heat,
               get=lambda r: r.worst_error,
               tooltip=lambda r: ("the worst-of-nine range penalty this "
                                  "block adds to Quality")),
    ColumnSpec(key="ideal_error", title="Ideal error", group="Score",
               fmt="{:.4f}", live=True, heat=lambda r: r.ideal_heat,
               get=lambda r: r.ideal_error,
               tooltip=lambda r: "the A:A-only ideal penalty, added separately"),

    ColumnSpec(key="range_weight", title="Weight", group="Weights",
               fmt="{:.2f}", tone="input", get=lambda r: r.range_weight, set=_bound_set("range_weight"), editable=_bound_editable("range_weight"), dirty=_bound_dirty("range_weight"),
               tooltip=lambda r: "zero means the band is not scored"),
    ColumnSpec(key="ideal_weight", title="Ideal", group="Weights",
               fmt="{:.2f}", tone="input", get=lambda r: r.ideal_weight, set=_bound_set("ideal_weight"), editable=_bound_editable("ideal_weight"), dirty=_bound_dirty("ideal_weight"),
               tooltip=lambda r: "zero means the ideal term is not scored"),
])


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []

    blocks = session.snapshot.formulation.ratio_blocks
    rows: list = []
    if blocks:
        rows.append(SectionRow(f"Ratio blocks  ({len(blocks)})"))
        rows.extend(RatioRow(session=session, block=b) for b in blocks)

    return rows


_NPK_UNSET = "N-P-K: --"
_NPK_ANCHOR_TIP = "NPK_Ratio_N must be greater than 0 (Parameters tab)."


def _npk_triple(table: dict, anchor: float):
    """((N, P2O5, K2O) scaled so N equals `anchor`, indices printed as `{:g}`),
    or None with nothing to scale. Without N, the largest of P2O5 and K2O
    takes the anchor instead and N prints as a plain 0."""
    n = table.get("N", 0.0) or 0.0
    p = table.get("P2O5", 0.0) or 0.0
    k = table.get("K2O", 0.0) or 0.0
    if n > 0:
        factor, plain = anchor / n, (0,)
    elif max(p, k) > 0:
        factor, plain = anchor / max(p, k), (0, 1 if p >= k else 2)
    else:
        return None
    return (n * factor, p * factor, k * factor), plain


def _npk_text(table: dict, anchor: float) -> str | None:
    """The `3-1.00-4.44` figure for one ppm table: the anchored value in
    `{:g}` (with no N, N too), the others in `{:.2f}`; None when there is nothing to scale."""
    scaled = _npk_triple(table, anchor)
    if scaled is None:
        return None
    values, plain = scaled
    return "-".join(f"{v:g}" if i in plain else f"{v:.2f}"
                    for i, v in enumerate(values))


def npk_summary(ppm_low: dict, ppm: dict, ppm_high: dict,
                anchor) -> tuple[str, str]:
    """Issue #86: the N-P-K label (average water) and its tooltip. Display
    only -- reads the same ppm tables RatioRow._aggregations reads, so it
    cannot disagree with the N:P2O5 and K2O:N rows, and scores nothing."""
    if (isinstance(anchor, bool) or not isinstance(anchor, (int, float))
            or not math.isfinite(anchor) or anchor <= 0):
        return _NPK_UNSET, _NPK_ANCHOR_TIP
    avg = _npk_text(ppm, anchor)
    if avg is None:
        text = _NPK_UNSET
    else:
        text = f"N-P-K (N-P2O5-K2O, avg water): {avg}"
    low = _npk_text(ppm_low, anchor)
    high = _npk_text(ppm_high, anchor)
    tooltip = "\n".join((
        "Average water ppm: N {:.1f}, P2O5 {:.1f}, K2O {:.1f}".format(
            ppm.get("N", 0.0) or 0.0, ppm.get("P2O5", 0.0) or 0.0,
            ppm.get("K2O", 0.0) or 0.0),
        f"Low water: {'--' if low is None else low}",
        f"High water: {'--' if high is None else high}",
        "N scaled to NPK_Ratio_N (Parameters tab). With no N, the largest "
        "of P2O5 and K2O is scaled instead.",
        "Display only; not scored. The scored checks are the N:P2O5 and "
        "K2O:N rows below.",
    ))
    return text, tooltip


_EDTA_UNSET = "EDTA chelation: --"


def _band_text(values, fmt="{:.2f}") -> str:
    return "-".join(fmt.format(v) for v in values)


def edta_summary(report, reason: str | None = None) -> tuple[str, str]:
    """Issue #134: the EDTA chelation block text and tooltip. Display only --
    `report` is a `fertz.chelation.ChelationReport` (None with a `reason`
    when there is nothing to show); nothing here is scored."""
    if report is None:
        return _EDTA_UNSET, reason or "No per-product contributions yet."
    bands = chelation.BANDS
    ppm = report.ppm_na4edta
    demand = [ppm(report.demand(b)) for b in bands]
    supply = [ppm(report.supply(b)) for b in bands]
    net = [ppm(report.net(b)) for b in bands]
    excess = [ppm(report.excess(b)) for b in bands]
    if any(v > 0 for v in net):
        balance = f"Net to add {_band_text(net)}"
    else:
        balance = f"Excess {_band_text(excess)}"
    feed = report.settings["pH"]
    root = report.settings["Root_Zone_pH"]
    kind, limit = report.ph_limit
    target = report.settings["EDTA_Chelated_Target"]
    if kind == "limit":
        limit_text = f"{limit:.2f}"
    elif kind == "above":
        limit_text = f"above {chelation.PH_SCAN_HIGH:g}"
    elif kind == "below":
        limit_text = f"below {chelation.PH_SCAN_LOW:g}"
    else:
        limit_text = "--"
    lines = [
        f"EDTA chelation (ppm Na4EDTA, low-avg-high water): Demand "
        f"{_band_text(demand)} | Supply {_band_text(supply)} | {balance}",
        f"Fe-EDTA pH limit: {limit_text} ({target:.0%} of Fe on EDTA)",
    ]
    for metal in chelation.COUNTED_METALS:
        if not report.totals.get(metal):
            continue
        at_feed = report.at_feed_ph.chelated.get(metal, 0.0)
        at_root = report.at_root_zone_ph.chelated.get(metal, 0.0)
        line = (f"{metal}: {at_feed:.0%} chelated at pH {feed:g}, "
                f"{at_root:.0%} at root-zone pH {root:g}")
        lost = report.at_feed_ph.precipitated.get(metal, 0.0)
        if lost >= 0.005:
            line += f" ({lost:.0%} precipitated at pH {feed:g})"
        lines.append(line)
    text = "\n".join(lines)

    tip = ["Average-water amounts in umol/L:"]
    for metal, sources in report.demand_sources["avg"].items():
        parts = ", ".join(f"{name} {mol * 1e6:.3f}"
                          for name, mol in sources.items())
        tip.append(f"Demand {metal} (arrives unchelated): {parts}")
    if report.supply_sources["avg"]:
        parts = ", ".join(f"{name} {mol * 1e6:.3f}"
                          for name, mol in report.supply_sources["avg"].items())
        tip.append(f"Supply (EDTA from stocks): {parts}")
    else:
        tip.append("Supply: no Na4EDTA stock is dosed.")
    tip += [
        f"Equilibrium EDTA {report.edta_total * 1e6:.3f} = stocks "
        f"{report.stock_edta * 1e6:.3f} + blend EDTA {report.blend_edta * 1e6:.3f}.",
        f"{report.at_feed_ph.ca_mg_edta_fraction:.0%} of the EDTA sits on Ca "
        f"and Mg at pH {feed:g}. Ca and Mg compete for EDTA; unchelated Mn, "
        "Zn, Cu are plant-available at feed pH.",
        "Demand excludes DTPA and EDDHA Fe and blend metal labelled "
        "EDTA-chelated (self-covered at 1:1); unknown forms count as salt. "
        "Fe is Fe(III).",
        "Solution chemistry only: no soil surfaces or soil Fe/Al exchange. "
        "Only ferrihydrite can precipitate; other solids (e.g. MnHPO4) and "
        "phosphate, carbonate and sulfate complexes are not modeled.",
        f"Na4EDTA molar mass {report.settings['Na4EDTA_Molar_Mass']:g} g/mol "
        "is SOLNZ.xlsx's tetrahydrate assumption; the jar's water content "
        "is unmeasured. Root-zone pH is a placeholder until a pour-through "
        "reading. Ionic strength "
        f"{report.ionic_strength:.4f} (Davies).",
        "pH is the pH parameter (the target the acid dose is sized to), not "
        "a solved pH of the mix.",
        *report.notes,
        "Display only; not scored. Settings: Na4EDTA_Molar_Mass, "
        "EDTA_Chelated_Target, Root_Zone_pH (Parameters tab).",
    ]
    return text, "\n".join(tip)


_AGGREGATIONS = ("low", "avg", "high")


def conflict_summary(conflicts) -> tuple[str, str]:
    """Issue #182: the clipped-floor warning line of the Ratios tab and its
    tooltip. Empty text when no floor is clipped (the label is hidden)."""
    text = reporting.conflict_text(conflicts)
    return text, (reporting.CONFLICT_TOOLTIP if text else "")


def reservoir_summary(dump_point) -> tuple[str, str]:
    """Issue #182: the reservoir dump point and the top-off rule, as one
    two-line block, and its tooltip. Empty when the layer does not set
    `Reservoir_Report`."""
    lines = reporting.reservoir_lines(dump_point)
    return "\n".join(lines), (reporting.DUMP_TOOLTIP if lines else "")


_EC_UNSET = "EC (77 \u00b0F): --"


def ec_summary(ec, parameters) -> tuple[str, str]:
    """Issue #169: the predicted-EC row of the Ratios tab and its tooltip.
    Scored through `quality.band.EC`; this shows the same two checks."""
    if not ec:
        return _EC_UNSET, "No result yet."
    minimum = parameters.get("EC_Min")
    maximum = parameters.get("EC_Max")
    status = ions.ec_band_status(ec, minimum, maximum)
    band = ("" if status == "no band set" else
            f"  [{'none' if minimum is None else f'{minimum:g}'}"
            f" - {'none' if maximum is None else f'{maximum:g}'}]")
    tooltip = "\n".join((
        "Specific conductance at 77 F (25 C), mS/cm, of the final mix at "
        "the target pH: per-ion conductance with PHREEQC's ionic-strength "
        "correction.",
        "Low and high water add that analysis' ion differences to the "
        "nominal mix; the acid dose is held at nominal.",
        "Band: EC_Min checks the low-water value, EC_Max the high-water "
        "value (Parameters tab); weight EC_W. Null = not checked.",
        "Products without species names use a generic ion at an organic "
        "diffusivity, so their share of EC is an estimate.",
    ))
    return f"{ions.ec_text(ec)} -- {status}{band}", tooltip


_ABBR = {"low": "L", "avg": "A", "high": "H"}


class RatioDetailView(QWidget):
    """
    M17.4: a 3x3 grid (numerator aggregation x denominator aggregation)
    showing every one of row.values for whichever row is currently
    selected in the main table. The sheet never surfaced more than three
    hand-picked combinations (L:L/A:A/H:H) at once; this shows all nine on
    selection rather than adding more always-visible columns (M17.3's own
    move was the opposite direction).

    Reads row.values directly -- uniformly 9-keyed for both RatioRow and
    CompositeRatioRow as of M17.2, so no special-casing by row type is
    needed here. Per-cell heat reuses formatting.heat_brush (the same ramp
    every other Error/% column in this GUI already uses) computed via
    errors.range_error directly -- the same shared function every row's
    own worst_error already calls, not a new implementation of the
    scoring rule, just a finer-grained (per-cell rather than per-row) use
    of it purely for display.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = QLabel("Select a row above to see all nine "
                             "water combinations")
        self._title.setWordWrap(True)

        grid = QGridLayout()
        grid.setSpacing(2)
        corner = QLabel("num \\ den")
        corner.setStyleSheet("color: gray; font-size: 10px;")
        grid.addWidget(corner, 0, 0)
        for col, den_agg in enumerate(_AGGREGATIONS, start=1):
            header = QLabel(_ABBR[den_agg])
            header.setAlignment(Qt.AlignCenter)
            grid.addWidget(header, 0, col)

        self._cells: dict[str, QLabel] = {}
        for row_index, num_agg in enumerate(_AGGREGATIONS, start=1):
            header = QLabel(_ABBR[num_agg])
            header.setAlignment(Qt.AlignCenter)
            grid.addWidget(header, row_index, 0)
            for col, den_agg in enumerate(_AGGREGATIONS, start=1):
                cell = QLabel("--")
                cell.setAlignment(Qt.AlignCenter)
                cell.setMinimumSize(72, 30)
                grid.addWidget(cell, row_index, col)
                self._cells[f"{_ABBR[num_agg]}:{_ABBR[den_agg]}"] = cell

        outer = QVBoxLayout(self)
        outer.addWidget(self._title)
        outer.addLayout(grid)
        outer.addStretch(1)

    def show_row(self, row) -> None:
        if row is None or getattr(row, "is_section", False):
            self._title.setText("Select a row above to see all nine "
                                "water combinations")
            for cell in self._cells.values():
                cell.setText("--")
                cell.setStyleSheet("")
            return

        self._title.setText(f"{row.label} -- all nine water combinations")
        values = row.values
        worst_variant = getattr(row, "worst_variant", "") or ""
        minimum = getattr(row, "minimum", None)
        maximum = getattr(row, "maximum", None)
        range_weight = getattr(row, "range_weight", 0.0) or 0.0
        scoreable = (range_weight and isinstance(minimum, (int, float))
                    and isinstance(maximum, (int, float)))

        for label, cell in self._cells.items():
            value = values.get(label)
            cell.setText("--" if value is None else f"{value:.4f}")
            style = ""
            if value is not None and scoreable:
                heat = min(errors.range_error(value, minimum, maximum,
                                              range_weight,
                                              floor=row.parameters.get(
                                                  "TRACE_FLOOR", errors.NOMINAL_FLOOR)) / range_weight,
                          1.0)
                style = (f"background-color: "
                        f"{formatting.heat_brush(heat).color().name()};")
            if label == "A:A":
                style += "border: 2px solid #375623; font-weight: bold;"
            if label and label == worst_variant:
                style += "border: 2px solid #9C0006;"
            cell.setStyleSheet(style)


def _show_context_menu(view, model: SpecTableModel, session: Session, point) -> None:
    """M10's cell-flag menu (Ratios had no right-click menu before it) plus
    M17.5's "New ratio..." and issue #100's "Edit ratio..." -- same
    menu-sharing pattern ingredients.py's "Edit ingredient.../New
    ingredient..." uses: flag actions need a real row+column clicked on,
    New is always available, Edit only when a real RatioRow (one with an
    actual ratio_blocks.json entry, not a section
    heading) was clicked on."""
    index = view.indexAt(point)
    row = model.row_at(index.row()) if index.isValid() else None
    scope = (model.flag_scope_at(index.row(), index.column())
             if index.isValid() else None)

    menu = QMenu(view)
    if scope is not None:
        add_flag_actions(menu, view, session, scope)
        menu.addSeparator()
    new_action = menu.addAction("New ratio...")
    edit_action = menu.addAction("Edit ratio...")
    edit_action.setEnabled(isinstance(row, RatioRow))

    chosen = menu.exec(view.viewport().mapToGlobal(point))
    if chosen is new_action:
        NewRatioDialog(session, view).exec()
    elif chosen is edit_action:
        EditRatioDialog(session, row.block, view).exec()


@panel(key=PANEL, title="Ratios", order=25)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("ratios", row.label, spec.key))
    view = make_grid(model, panel_key=PANEL)
    view.setContextMenuPolicy(Qt.CustomContextMenu)
    view.customContextMenuRequested.connect(
        lambda point: _show_context_menu(view, model, session, point))

    # M17.4: a splitter, not a second table widget -- the detail pane
    # tracks whatever row is currently selected in the main grid.
    detail = RatioDetailView()

    def _refresh_detail(*_args) -> None:
        index = view.currentIndex()
        detail.show_row(model.row_at(index.row()) if index.isValid() else None)

    view.selectionModel().currentChanged.connect(_refresh_detail)

    # Issue #86: the N-P-K summary of the two rows below it.
    npk_label = QLabel(_NPK_UNSET)
    npk_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    npk_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    npk_label.setContentsMargins(6, 4, 6, 4)
    layout.addWidget(npk_label)

    # Issue #134: EDTA chelation diagnostic, beside the N-P-K summary.
    edta_label = QLabel(_EDTA_UNSET)
    edta_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    edta_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    edta_label.setContentsMargins(6, 4, 6, 4)
    layout.addWidget(edta_label)

    # Issue #169: predicted EC against its band.
    ec_label = QLabel(_EC_UNSET)
    ec_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    ec_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    ec_label.setContentsMargins(6, 4, 6, 4)
    layout.addWidget(ec_label)

    # Issue #182: floors clipped by their maxima, and the reservoir dump
    # point with its top-off rule (HYDRO). Hidden while empty.
    conflict_label = QLabel("")
    reservoir_label = QLabel("")
    for label in (conflict_label, reservoir_label):
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        label.setContentsMargins(6, 4, 6, 4)
        label.setWordWrap(True)
        label.setVisible(False)
        layout.addWidget(label)

    splitter = QSplitter(Qt.Horizontal)
    splitter.addWidget(view)
    splitter.addWidget(detail)
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 0)
    layout.addWidget(splitter, 1)  # the table takes the spare height, not the labels

    def _refresh_label() -> None:
        snapshot = session.snapshot
        if snapshot is None:
            npk_label.setText(_NPK_UNSET)
            npk_label.setToolTip("")
            edta_label.setText(_EDTA_UNSET)
            edta_label.setToolTip("")
            ec_label.setText(_EC_UNSET)
            ec_label.setToolTip("")
            for label in (conflict_label, reservoir_label):
                label.setText("")
                label.setVisible(False)
            return
        result = snapshot.result
        ec_text, ec_tip = ec_summary(result.ec, snapshot.parameters)
        ec_label.setText(ec_text)
        ec_label.setToolTip(ec_tip)
        for label, (text, tip) in (
                (conflict_label, conflict_summary(result.conflicts)),
                (reservoir_label, reservoir_summary(result.dump_point))):
            label.setText(text)
            label.setToolTip(tip)
            label.setVisible(bool(text))
        text, tooltip = npk_summary(
            result.ppm_low, result.ppm, result.ppm_high,
            snapshot.parameters.get("NPK_Ratio_N"))
        npk_label.setText(text)
        npk_label.setToolTip(tooltip)
        try:
            report = chelation.analyze(result, snapshot.formulation.products)
        except Exception as exc:  # display only: never take the tab down
            edta_text, edta_tip = edta_summary(
                None, f"{type(exc).__name__}: {exc}")
        else:
            edta_text, edta_tip = edta_summary(report)
        edta_label.setText(edta_text)
        edta_label.setToolTip(edta_tip)

    # The model must refresh before the detail pane reads its selected row.
    def _rebuild() -> None:
        model.rebuild()
        _refresh_detail()
        _refresh_label()

    def _refresh() -> None:
        model.refresh_all()
        _refresh_detail()
        _refresh_label()

    def _refresh_live() -> None:
        model.refresh_live()
        _refresh_detail()
        _refresh_label()

    bind_tab_refresh(widget, session, rebuild=_rebuild, settled=_refresh,
                     live=_refresh_live, annotations=model.refresh_all)  # M10
    _refresh_label()
    return widget
