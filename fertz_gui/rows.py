"""
Row adapters -- what a ColumnSpec getter actually receives.

A row bundles one subject (a product, a nutrient, a parameter) with the
`Session` it is being viewed through. Getters stay one-liners because every
derived quantity a grid needs is a property here.

Rows deliberately hold the *session*, not a snapshot: `snapshot` is a
property that reads whatever the session currently holds. A live solve tick
therefore repaints through the same row objects instead of rebuilding the
model two or three times a second, which is what keeps scroll position and
selection stable while a solve runs.

This module is also the only place that reaches into `Formulation`'s
underscore-prefixed accessors (`_target`, `_ceiling`, `_normalized_minimum`,
`_scaled_minimum`). They are the sole way to read the nutrient target block,
and centralising them means promoting one to a public name later is a change
in one file rather than across every panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fertz import errors, impurities
from fertz.model import (
    Formulation, K2O_TO_K, MG_PER_GALLON_TO_PPM,
    ML_PER_GALLON_TO_PPM, P2O5_TO_P, Product,
    derive_acid_stock,
)

from .formatting import clamp_heat
from .session import Session
from .snapshot import Snapshot


def format_parameter_value(value: Any) -> str:
    """Render one resolved-parameter-table value the way ParameterRow.display
    does -- booleans and numbers share a column there, so formatting is a
    shared function rather than the column's job. Also used by
    save_layer_dialog.SaveLayerDialog for its old -> new rows, so a pending
    edit's before/after reads identically to how the same value would show
    up in the Parameters grid."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


@dataclass
class SectionRow:
    """
    A group heading. The TEST sheet separates ingredient bands with blank
    rows (Buffers, Silicon, Micronutrients, ...); reproducing that as a row
    in the flat model -- rather than as a tree -- lets one SpecTableModel
    serve every panel with no special-casing.
    """
    title: str
    group_labels: dict[str, str] = field(default_factory=dict)
    """Optional labels for merged column groups on this heading row.
    Water composition is the current use: its unit spans the nutrient
    values, while the heading at the left still names the water section."""
    is_section: bool = True
    tooltip: str = ""
    """Optional explanation shown when hovering the heading (issue #202)."""


@dataclass
class _Row:
    """Shared plumbing: every row reads live through its session."""

    session: Session
    is_section: bool = False

    @property
    def snapshot(self) -> Snapshot:
        return self.session.snapshot

    @property
    def parameters(self) -> dict:
        return self.session.snapshot.parameters

    @property
    def formulation(self):
        return self.session.snapshot.formulation


@dataclass
class ProductRow(_Row):
    """One ingredient."""

    product: Product = None
    range_expandable: bool = False
    range_expanded: bool = False

    @property
    def display_name(self) -> str:
        """Ingredient label, with a disclosure marker for measured water.

        QTableView is intentionally flat (section rows and saved column
        layouts depend on that), so the marker plus the two adjacent detail
        rows provide tree-like disclosure without replacing the grid with a
        second model/view architecture.
        """
        if not self.range_expandable:
            return self.product.name
        marker = "▾" if self.range_expanded else "▸"
        return f"{marker} {self.product.name}"

    # -- spec provenance ----------------------------------------------------

    @property
    def _spec(self) -> dict:
        return self.session.product_spec(self.product.name)

    @property
    def common_name(self) -> str:
        return self._spec.get("common_name") or ""

    @property
    def purity(self) -> float | None:
        """Water rows carry the literal string "Total" here rather than a
        number -- the sheet uses that cell as a label, not an assay fraction.
        None renders as a blank cell rather than a misleading 0.000."""
        value = self.product.purity
        return float(value) if isinstance(value, (int, float)) else None

    @property
    def density(self) -> float | None:
        """None for any liquid without a sourced density (or any non-liquid)
        -- renders as a blank cell rather than a misleading 0.000. Issue
        #153."""
        value = self.product.density_g_ml
        return float(value) if isinstance(value, (int, float)) else None

    # -- solver-facing state ------------------------------------------------

    @property
    def dose(self) -> float:
        return self.snapshot.result.doses.get(self.product.name, 0.0)

    @property
    def proportion(self) -> float:
        """The post-normalization share (column AD). For buffers, acids and
        base water this is the group-normalized value, not the raw weight
        the user typed -- raw arrives with Result.raw_proportions in M6."""
        return self.snapshot.result.proportions.get(self.product.name, 0.0)

    @property
    def rate(self) -> float:
        return self.snapshot.result.rates.get(self.product.name, 0.0)

    @property
    def enabled(self) -> bool:
        return self.formulation.is_enabled(self.product, self.parameters)

    @property
    def static(self) -> bool:
        """The resolved Static_* toggle for this recipe (issue #48) -- not
        Product.static, which is a frozen extraction-time snapshot from
        whichever recipe happened to be live on TEST when spec.json was
        last built. Mirrors enabled's own resolved-vs-frozen distinction."""
        return self.formulation.is_static(self.product, self.parameters)

    @property
    def minimized(self) -> bool:
        """The resolved Min_* toggle for this recipe (issue #132) -- not
        Product.minimize, which is a frozen extraction-time snapshot from
        whichever recipe happened to be live on TEST when spec.json was
        last built. Mirrors static's own resolved-vs-frozen distinction."""
        return self.formulation.is_minimized(self.product, self.parameters)

    @property
    def is_active(self) -> bool:
        """Actually dispensed -- what Total_Count counts."""
        return self.dose > 0

    @property
    def floor(self) -> float:
        """The dispensing minimum for this product's unit (AQ85:AQ89)."""
        return self.formulation.minimum_floor(self.product)

    @property
    def straddles(self) -> bool:
        """Dosed, but below what can actually be measured out -- the state
        the LIMITS ladder exists to resolve."""
        return 0 < self.dose < self.floor

    def ppm(self, nutrient: str) -> float:
        return self.ppm_for_composition(nutrient, self.product.composition)

    def ppm_for_composition(self, nutrient: str, composition: dict[str, float]) -> float:
        """This product's own contribution to a nutrient, in ppm --
        reconstructed, not read. Superseded by `contribution()` below
        wherever a real per-product breakdown is available (M6); kept as
        that method's fallback for a Result with none (every live-solve
        tick still evaluates with breakdown=False -- see
        fertz_gui/worker.py/snapshot.py). Water rows carry their
        composition already in ppm and are dosed in quarts, so they scale
        by share of the batch; everything else inverts _add_product's own
        arithmetic:

            quantity     = reference * proportion * total_gallons / purity
            contribution = reference * factor * fraction * proportion

        so contribution = dose * purity * factor * fraction / total_gallons
        -- purity multiplies back in here, mirroring _add_product's own
        asymmetry (it divides purity out of the dose but not out of the ppm
        contribution). `total_gallons`, not `gallons`, per that method's own
        Aug 2026 comment: excluding supplementary water here was a real bug
        once already.

        Verified against Result.ppm across all five saved recipes: agrees to
        within 0.5% for every nutrient except two known residuals, neither
        fixable without the real per-product breakdown:

        - Acid-borne nutrients (P2O5 from H3PO4, S from H2SO4) are ~34%
          under-attributed here. _add_acids doses acids from proton demand
          and scales by the dilution ratio, not from `reference * proportion`
          at all, so this reconstruction has no path to their contribution.
        - A product zeroed by _apply_minimum (a straddling sub-floor dose)
          diverges, because `dose` here is the post-minimum value while the
          model accumulated the pre-minimum quantity.
        """
        if self.product.acid_stock:
            # A streamed solve snapshot has no per-product contribution map.
            # Rebuild formula-defined acid nutrients from the post-floor
            # stock dose, so its P2O5/S/Cl rows conserve the same moles as
            # Formulation._add_acids instead of falling through the generic
            # reference-dose reconstruction below.
            stock = derive_acid_stock(self.product.acid_stock)
            element = "P" if nutrient == "P2O5" else nutrient
            atoms = self.product.acid_stock["atoms"]
            if element not in atoms or not self.formulation.settings.final_litres:
                return 0.0
            moles = self.dose * stock.molarity / 1000.0
            ppm = (moles * stock.formula_mass
                   * stock.pure_element_fractions[element] * 1000.0
                   / self.formulation.settings.final_litres)
            return ppm / P2O5_TO_P if nutrient == "P2O5" else ppm
        if nutrient == "P2O5":
            fraction = composition.get("P", 0.0) / P2O5_TO_P
        elif nutrient == "K2O":
            fraction = composition.get("K", 0.0) / K2O_TO_K
        else:
            fraction = composition.get(nutrient, 0.0)
        if not fraction:
            return 0.0
        settings = self.formulation.settings
        if self.product.is_water:
            quarts = settings.quarts + settings.extra_quarts
            return fraction * (self.dose / quarts) if quarts else 0.0
        if not settings.total_gallons:
            return 0.0
        factor = (ML_PER_GALLON_TO_PPM * (self.product.density_g_ml or 1.0)
                  if self.product.is_liquid else MG_PER_GALLON_TO_PPM)
        purity = self.purity if self.purity is not None else 1.0
        return (self.dose * (purity or 1.0) * factor * fraction
                / settings.total_gallons)

    def contribution(self, nutrient: str) -> float:
        """This product's real per-nutrient ppm contribution (average water),
        read from Result.contributions when the current snapshot has one
        (M6 -- populated whenever the snapshot came from an
        evaluate(breakdown=True) call, which is every plain evaluate; see
        Snapshot.evaluate's docstring). Falls back to ppm()'s reconstruction
        -- documented residuals and all -- for a Result with none, which
        today is only ever a streamed mid-solve tick."""
        contributions = self.snapshot.result.contributions
        if contributions is not None:
            return contributions.get(self.product.name, {}).get(nutrient, 0.0)
        return self.ppm(nutrient)

    # -- parameter lookups --------------------------------------------------

    def param(self, name: str | None, default: float = 0.0) -> float:
        if not name:
            return default
        value = self.parameters.get(name, default)
        return float(value) if isinstance(value, (int, float)) else default

    def param_bool(self, name: str | None) -> bool:
        return bool(self.parameters.get(name, False)) if name else False

    def origin_tooltip(self, name: str | None) -> str:
        return self.session.describe_parameter(name)


def has_composition_range(product: Product) -> bool:
    """Whether either endpoint has a value worth disclosing.

    Empty endpoint maps intentionally do not expand a row: the calculation
    still falls back to nominal, but there is no measured endpoint to show.
    A Zn / Mo impurity figure (#216) widens the high end, so its product
    discloses a High row too: without it the Contributions tab's high
    endpoint would not sum to the Nutrients table's.
    """
    return (bool(product.composition_low) or bool(product.composition_high)
            or bool(product.impurity_band_high))


def _is_furniture(product) -> bool:
    """A sheet row that's presentation-only -- a label/heading like "Water
    weight sum" (TEST row 54, the water block's own heading), not a real
    dispensable ingredient. Keyed off the structural tell (no P_*/On_*
    parameter pair at all -- confirmed unique to this one row today by
    loading the real formulation) rather than its display name, so a
    rename or a future similar row doesn't silently slip through. The
    sheet reads it as part of the furniture; so do we.

    `kind == "buffer_total"` (issue #140) is the other case: the searched
    P_Buffer_Total pseudo-product genuinely does carry a P_*/On_* pair (it
    needs both to ride free_products()'s existing filter), so the check
    above alone wouldn't catch it -- checked here too rather than teaching
    every caller of this function a second exclusion."""
    return ((product.parameter is None and product.enable_parameter is None)
           or product.kind == "buffer_total")


@dataclass
class CompositionRangeRow(_Row):
    """Read-only Low/High detail beneath one ranged ingredient.

    `SpecTableModel` recognizes the small `is_detail`/`value_for_column`
    protocol and leaves every column blank except the row label and nutrient
    values. `panel` selects raw source composition for Ingredients versus the
    currently dosed contribution for Contributions.
    """

    product: Product = None
    endpoint: str = "low"
    panel: str = "ingredients"
    is_detail: bool = True

    @property
    def label(self) -> str:
        return f"    {self.endpoint.title()}"

    def composition(self, nutrient: str) -> float | None:
        endpoint = (self.product.composition_low if self.endpoint == "low"
                    else self.product.composition_high)
        if nutrient == "P2O5":
            value = (endpoint or {}).get("P")
            return None if value is None else value / P2O5_TO_P
        if nutrient == "K2O":
            value = (endpoint or {}).get("K")
            return None if value is None else value / K2O_TO_K
        if self.endpoint == "high" and nutrient in self.product.impurity_band_high:
            # #216: the unlabelled Zn / Mo impurity figure, as dosed. The
            # dosed-product fold divides it by purity; the acid fold uses
            # stock mass and does not, so an acid shows the bare figure.
            product = self.product
            divisor = 1.0 if product.acid_stock else (product.purity or 1.0)
            return max((endpoint or {}).get(nutrient,
                                            product.composition.get(nutrient, 0.0)),
                       product.impurity_band_high[nutrient] / divisor)
        return (endpoint or {}).get(nutrient)

    def contribution(self, nutrient: str) -> float | None:
        # _dose derives oxide totals after accumulating elemental P/K; the
        # detail row must use the identical derivation rather than looking
        # for oxide keys the raw water analysis does not carry.
        if self.composition(nutrient) is None:
            return None
        contributions = (self.snapshot.result.contributions_low
                         if self.endpoint == "low"
                         else self.snapshot.result.contributions_high)
        if contributions is not None:
            return contributions.get(self.product.name, {}).get(nutrient, 0.0)
        composition = (self.product.composition_low if self.endpoint == "low"
                       else self.product.composition_high) or {}
        return self.product_row.ppm_for_composition(nutrient, composition)

    @property
    def product_row(self) -> ProductRow:
        return ProductRow(session=self.session, product=self.product)

    def value_for_column(self, key: str):
        if key in ("name", "product"):
            return self.label
        if not key.startswith("n_"):
            return None
        nutrient = key[2:]
        if self.panel == "contributions":
            value = self.contribution(nutrient)
        else:
            value = self.composition(nutrient)
        return value

    def tooltip_for_column(self, key: str) -> str | None:
        if key in ("name", "product"):
            return f"{self.product.name}: {self.endpoint} composition range"
        if not key.startswith("n_"):
            return None
        nutrient = key[2:]
        if self.composition(nutrient) is None:
            return (f"No explicit {self.endpoint} value for {nutrient}; "
                    "the model uses nominal composition internally.")
        if self.panel == "contributions":
            text = (f"{self.product.name}'s {self.endpoint}-analysis "
                    f"contribution to {nutrient}")
        else:
            unit = "raw ppm" if self.product.is_water else "percentage"
            text = (f"{self.product.name}'s {self.endpoint} {nutrient} "
                    f"analysis, {unit}")
        # Issue #198: where an evidence-derived range came from. Oxides
        # share their element's ratio, so P2O5/K2O fall back to P/K.
        if (self.endpoint == "high"
                and nutrient in self.product.impurity_band_high):
            text += ("\nIncludes the product's impurity figure "
                     "(WSDA registrant or analog, #216)")
        provenance = self.product.range_provenance
        source = provenance.get(nutrient) or provenance.get(
            {"P2O5": "P", "K2O": "K"}.get(nutrient, ""))
        if source:
            text += f"\nSource: {source}"
        return text

    def annotation_key(self, column_key: str) -> str:
        """Stable, endpoint-specific key beneath an annotation bucket."""
        return f"{self.endpoint}:{column_key}"


@dataclass
class NutrientRow(_Row):
    """One column of the nutrient target block, AT75:BP103, shown as a row."""

    nutrient: str = ""

    @property
    def ppm(self) -> float:
        return self.snapshot.result.ppm.get(self.nutrient, 0.0)

    @property
    def ppm_low(self) -> float:
        return self.snapshot.result.ppm_low.get(self.nutrient, 0.0)

    @property
    def ppm_high(self) -> float:
        return self.snapshot.result.ppm_high.get(self.nutrient, 0.0)

    @property
    def floor(self) -> float:
        """Row 77 -- the normalized minimum actually scored against."""
        return self.formulation._normalized_minimum(self.nutrient, self.parameters)

    @property
    def scaled_floor(self) -> float:
        """Row 76 -- the floor before any ceiling clamp."""
        return self.formulation._scaled_minimum(self.nutrient, self.parameters)

    @property
    def ceiling(self) -> float | None:
        """Row 82."""
        return self.formulation._ceiling(self.nutrient, self.parameters)

    def target(self, key: str, default: float | None = None) -> float | None:
        entry = self.formulation.targets.get(self.nutrient, {}).get(key) or {}
        if not entry.get("applicable", True):
            return None
        return self.formulation._target(
            self.nutrient, key, self.parameters, default)

    def target_name(self, key: str) -> str | None:
        entry = self.formulation.targets.get(self.nutrient, {}).get(key) or {}
        return entry.get("name") if entry.get("applicable", True) else None

    @property
    def weight(self) -> float | None:
        return self.target("weight")

    @property
    def toxic(self) -> float | None:
        return self.target("toxic")

    @property
    def trace_floor(self) -> float:
        return self.parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR)

    @property
    def effective_ceiling(self) -> float | None:
        return self.trace_floor if self.ceiling == 0 else self.ceiling

    @property
    def effective_toxic(self) -> float | None:
        return self.trace_floor if self.toxic == 0 else self.toxic

    @property
    def toxic_weight(self) -> float | None:
        return self.target("toxic_weight")

    @property
    def toxic_actual(self) -> float:
        """The concentrate-basis value the toxicity cap is checked
        against -- issue #90. Routed through Formulation._toxic_actual,
        the exact method _nudges itself calls, so this can't disagree with
        the score (same guarantee RatioRow's docstring claims for
        _block_value)."""
        return self.formulation._toxic_actual(
            self.nutrient, self.snapshot.result.ppm_high, self.parameters)

    @property
    def percent_of_toxic(self) -> float | None:
        cap = self.effective_toxic
        return self.toxic_actual / cap if cap is not None else None

    @property
    def toxic_nudge(self) -> float:
        """This nutrient's own nudge.toxic.* contribution (issue #90).
        Recomputed via errors.cap_error directly -- the same function
        _nudges calls -- rather than looked up from Result.breakdown,
        the same choice RatioRow's worst_error/ideal_error already make:
        no per-nutrient breakdown is stored, only the flat term list."""
        return errors.cap_error(
            actual=self.toxic_actual, cap=self.toxic, weight=self.toxic_weight or 0.0,
            floor=self.trace_floor)

    @property
    def percent_of_floor(self) -> float:
        """Row 83. Under 1.0 means the soft-water end misses its minimum."""
        return self.ppm_low / self.floor if self.floor else 0.0

    @property
    def percent_of_ceiling(self) -> float | None:
        """Row 84. Over 1.0 means the hard-water end breaches its maximum."""
        cap = self.effective_ceiling
        return self.ppm_high / cap if cap is not None else None

    @property
    def in_band(self) -> bool | None:
        """True/False against floor..ceiling, or None where the nutrient
        carries no weight and so is not actually being scored."""
        if not self.weight:
            return None
        return (self.ppm_low >= self.floor
                and (self.effective_ceiling is None
                     or self.ppm_high <= self.effective_ceiling))

    @property
    def band_heat(self) -> float:
        """How far outside its band this nutrient sits, 0..1, for the
        conditional colouring the sheet puts on its `%` rows."""
        if self.in_band is not False:
            return 0.0
        under = (1.0 - self.percent_of_floor) if self.floor else 0.0
        percent = self.percent_of_ceiling
        over = (percent - 1.0) if percent is not None else 0.0
        return clamp_heat(max(under, over))

    @property
    def floor_form(self) -> str:
        return self.formulation.targets.get(
            self.nutrient, {}).get("normalized_minimum_form", "")

    @property
    def residual_low(self) -> float | None:
        return self._residual("low")

    @property
    def residual(self) -> float | None:
        return self._residual("avg")

    @property
    def residual_high(self) -> float | None:
        return self._residual("high")

    def _residual(self, key: str) -> float | None:
        """Post-acid HCO3 ppm; identical to the public HCO3 ppm table."""
        if self.nutrient != "HCO3":
            return None
        return self.snapshot.result.hco3_residual.get(key)

    @property
    def raw_low(self) -> float | None:
        return self._raw_hco3("low")

    @property
    def raw(self) -> float | None:
        return self._raw_hco3("avg")

    @property
    def raw_high(self) -> float | None:
        return self._raw_hco3("high")

    def _raw_hco3(self, key: str) -> float | None:
        """Delivered HCO3 before target-pH carbonate speciation."""
        if self.nutrient != "HCO3":
            return None
        return self.snapshot.result.hco3_raw.get(key)


_TRACE_CACHE: list = [None, None]      # [snapshot, TraceReport]: one entry


def trace_report(snapshot: Snapshot) -> impurities.TraceReport:
    """Delivered trace metals for this snapshot (#216), cached by snapshot
    identity: the ten TraceRows of one refresh share one pass."""
    if _TRACE_CACHE[0] is not snapshot:
        formulation = snapshot.formulation
        _TRACE_CACHE[1] = impurities.delivered(
            formulation.products, snapshot.result.doses,
            formulation.settings.final_litres, result=snapshot.result,
            caps=formulation.trace_caps)
        _TRACE_CACHE[0] = snapshot
    return _TRACE_CACHE[1]


@dataclass
class TraceRow(_Row):
    """One panel metal of the Nutrients tab's "Trace contaminants" section
    (#216): delivered ug/L from the dosed products (Co: every source, #218),
    against a display cap; no target or score."""

    metal: str = ""

    @property
    def report(self) -> impurities.MetalReport:
        return trace_report(self.snapshot).metals[self.metal]

    @property
    def has_data(self) -> bool:
        return self.report.has_data

    @property
    def low(self) -> float | str:
        return self.report.low if self.has_data else "no data"

    @property
    def high(self) -> float | str:
        return self.report.high if self.has_data else "no data"

    @property
    def low_text(self) -> str:
        return f"{self.report.low:.3g}" if self.has_data else "no data"

    @property
    def high_text(self) -> str:
        return f"{self.report.high:.3g}" if self.has_data else "no data"

    @property
    def analog(self) -> bool:
        """Whether any analog (brand-unknown) product feeds this metal."""
        return self.report.any_analog

    @property
    def gap_count(self) -> int:
        return len(self.report.gaps)

    @property
    def cap(self) -> float | None:
        return self.report.cap.ug_l

    @property
    def cap_percent(self) -> float | None:
        """High end over the cap, as a fraction; None without a cap or data."""
        return self.report.cap_fraction

    @property
    def amber(self) -> bool:
        """High end at or above the amber fraction of the cap (#218)."""
        return self.report.amber

    @property
    def cap_tooltip(self) -> str:
        cap = self.report.cap
        if cap.ug_l is None:
            return (f"{self.metal}: no cap shown"
                    + (f" ({cap.note})." if cap.note else "."))
        text = (f"{self.metal}: {cap.ug_l:g} ug/L, {cap.basis}. Amber at "
                f"{self.report.amber_fraction:.0%} of the cap, on the High end.")
        if cap.drinking_water:
            text += (" A drinking-water limit, not a plant limit: shown as a "
                     "reference because FAO 29 lists no value.")
        text += f"\nSource: {cap.source}"
        return text

    @property
    def high_tooltip(self) -> str:
        report = self.report
        if not report.has_data:
            lines = [f"{self.metal}: no data for any dosed product "
                     "(no source reports it)."]
        else:
            lines = [f"{self.metal}: contributions, largest first "
                     "(ug/L, low-high):"]
            for c in report.contributions:
                kind = {"label": "label, nutrient table",
                        "water": "water"}.get(c.kind) or (
                    f"analog ({c.analog_n})" if c.analog else "exact")
                lines.append(f"  {c.product}: {c.low:.3g}-{c.high:.3g} "
                             f"[{kind}]")
        if self.metal in impurities.BAND_ELEMENTS:
            lines.append("Unlabelled shares are in the nutrient band highs; "
                         "labelled elements are in the nutrient table above.")
        if self.metal == "Co":
            lines.append("Co is not a target: this row totals labelled "
                         "product Co, water Co and unlabelled impurity Co.")
        if report.cap.ug_l is not None and report.has_data:
            lines.append(f"Cap {report.cap.ug_l:g} ug/L ({report.cap.basis}); "
                         f"High is {report.cap_fraction * 100:.2g}% of it.")
        if report.gaps:
            lines.append("Gaps:")
            lines.extend(f"  {gap}" for gap in report.gaps)
        return "\n".join(lines)


@dataclass
class RatioRow(_Row):
    """
    One block from ratio_blocks -- a numerator:denominator ratio, or (for
    the one `kind="nutrient"` block, HCO3) a bare concentration -- checked
    across nine low/average/high water combinations for both its numerator
    and denominator.

    Every number here is read through Formulation._block_value, the exact
    staticmethod `Formulation._ratio_block_errors` itself calls -- this row
    cannot disagree with the score, because it is not a second
    implementation of the rule, only a second *caller* of the same one.
    `worst_error`/`worst_value`/`ideal_error` do recompute range_error/
    ideal_error rather than read a stored total (the model keeps no
    per-block breakdown), but
    against `errors.range_error`/`errors.ideal_error` directly, and the
    verification suite sums these across all 17 blocks and asserts the
    total equals `_ratio_block_errors`'s own return value exactly.
    """

    block: dict = None

    @property
    def label(self) -> str:
        return self.block["label"]

    @property
    def kind(self) -> str:
        return self.block["kind"]  # "ratio" or "nutrient"

    @property
    def minimum(self):
        return self._bound("min")

    @property
    def ideal(self):
        return self._bound("ideal")

    @property
    def maximum(self):
        return self._bound("max")

    def _bound(self, key: str):
        """Live-resolved, not the block's own cached value -- the same issue
        #68 reasoning as `range_weight` below, extended to the bounds
        (HCO3's min/ideal/max are direct residual 30/60/90 ppm targets).
        Routed through the model's own
        `_block_bound` so this row stays a second *caller* of the rule rather
        than a second implementation of it -- see this class's docstring."""
        return Formulation._block_bound(self.block, key, self.parameters)

    # Issue #214: this block's scoring band minimum stops scaling above N 100
    # (so its ideal term does not spike), which would read 15 at N 133. Its
    # Min cell shows the live nutrient floor instead; scoring still reads
    # `minimum` (the raw bound). Keyed on the parameter name, not the label.
    SI_BAND_MIN_NAME = "Si_Ideal_Band_Min"
    SI_FLOOR_NAME = "Si_Min_Norm"

    @property
    def min_shows_live_floor(self) -> bool:
        return (self.block.get("min_name") == self.SI_BAND_MIN_NAME
                and isinstance(self.parameters.get(self.SI_FLOOR_NAME), (int, float)))

    @property
    def display_minimum(self):
        if self.min_shows_live_floor:
            return self.parameters[self.SI_FLOOR_NAME]
        return self._display_bound(self.minimum)

    def min_tooltip(self, base: str) -> str:
        if not self.min_shows_live_floor:
            return self._bound_tooltip(base, self.minimum)
        return (f"{base}: the live Si floor ({self.SI_FLOOR_NAME}, {self.parameters[self.SI_FLOOR_NAME]:.2f}), "
                f"read-only. The block scores against [{self.SI_BAND_MIN_NAME} = {self.minimum:.2f}, "
                f"Si_Max] so its ideal term stays finite above N 100")

    @property
    def display_ideal(self):
        return self._display_bound(self.ideal)

    @property
    def display_maximum(self):
        return self._display_bound(self.maximum)

    def _display_bound(self, raw):
        """Every block is displayed on the same basis used for scoring."""
        return raw

    def _bound_tooltip(self, base: str, raw) -> str:
        """All bounds now use their displayed scoring basis."""
        return base

    @property
    def range_weight(self) -> float:
        """Live-resolved, not the block's own cached value -- issue #68:
        the cache freezes at whatever moment extract.py last ran, and goes
        stale the moment a later data/defaults.json/override edit changes
        the same-named weight. Matches Formulation._ratio_block_errors'
        own resolution exactly, which is what keeps this row's total
        agreeing with the real score (see this class's docstring)."""
        return self.parameters.get(
            self.block.get("range_weight_name"),
            self.block.get("range_weight")) or 0.0

    @property
    def ideal_weight(self) -> float:
        return self.parameters.get(
            self.block.get("ideal_weight_name"),
            self.block.get("ideal_weight")) or 0.0

    @property
    def scored(self) -> bool:
        """False for the one block (NO3:N) with no min/max in the sheet --
        _ratio_block_errors skips it outright rather than scoring against a
        missing band, and this row does the same."""
        return (isinstance(self.minimum, (int, float))
                and isinstance(self.maximum, (int, float)))

    @property
    def target_only(self) -> bool:
        return self.block.get("ideal_mode") == "target"

    @property
    def _aggregations(self) -> dict:
        result = self.snapshot.result
        return {"low": result.ppm_low, "avg": result.ppm, "high": result.ppm_high}

    @property
    def values(self) -> dict[str, float | None]:
        """All 9 variants, keyed by their sheet label (L:L, L:A, ..., H:H).
        A `kind="nutrient"` block ignores the denominator half of the
        variant (Formulation._block_value's own doing), so its 9 keys
        collapse to 3 distinct values -- an honest reflection of what the
        sheet actually varies for a bare concentration."""
        aggregations = self._aggregations
        return {variant["label"]: self.formulation._block_value(
            self.block, variant, aggregations)
            for variant in self.block["variants"]}

    @property
    def avg(self) -> float | None:
        """The A:A variant -- the headline number, and the only one the
        ideal term is ever checked against."""
        return self.values.get("A:A")

    def _worst(self) -> tuple[float, str | None, float | None]:
        if not self.scored or not self.range_weight:
            return 0.0, None, None
        aggregations = self._aggregations
        worst_error, worst_label, worst_value = 0.0, None, None
        for variant in self.block["variants"]:
            actual = self.formulation._block_value(
                self.block, variant, aggregations)
            if actual is None:
                continue
            error = errors.range_error(
                actual, self.minimum, self.maximum, self.range_weight,
                floor=self.parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))
            if error > worst_error:
                worst_error, worst_label, worst_value = error, variant["label"], actual
        return worst_error, worst_label, worst_value

    @property
    def worst_error(self) -> float:
        """The one variant (of nine) that actually costs score -- what
        `_ratio_block_errors` adds for this block. The sheet never surfaced
        which combination was worst; this is the reason the row exists."""
        return self._worst()[0]

    @property
    def worst_variant(self) -> str:
        return self._worst()[1] or ""

    @property
    def worst_value(self) -> float | None:
        """The actual worst-of-nine value -- paired with worst_variant
        (which combination) and worst_error (what it costs). issue #110."""
        return self._worst()[2]

    @property
    def ideal_error(self) -> float:
        """The A:A-only ideal term, matching the scorer: an ideal expresses
        a preference about the typical mix, not a constraint the low/high
        extremes must also satisfy."""
        if (not self.ideal_weight or not isinstance(self.ideal, (int, float))
                or (not self.scored and not self.target_only)):
            return 0.0
        actual = self.avg
        if actual is None:
            return 0.0
        if self.target_only:
            return errors.target_error(actual, self.ideal, self.ideal_weight)
        return errors.ideal_error(actual, self.ideal, self.minimum, self.maximum,
                                  self.ideal_weight)

    @property
    def in_band(self) -> bool | None:
        if not self.scored or not self.range_weight:
            return None
        actual = self.avg
        if actual is None:
            return None
        return self.minimum <= actual <= self.maximum

    @property
    def band_heat(self) -> float:
        """0..1 conditional-format weight, same shape as NutrientRow's --
        scaled by how far the *worst* variant sits outside the band, since
        that is what actually drives worst_error."""
        if not self.scored or self.in_band is not False:
            return 0.0
        worst_error, _, _ = self._worst()
        return min(worst_error / self.range_weight, 1.0) if self.range_weight else 0.0

    @property
    def ideal_heat(self) -> float:
        """band_heat's sibling for the Ideal err column -- issue #111.
        Same min(error/weight, 1.0) shape, but scaled by ideal_weight
        rather than range_weight, since worst_error/ideal_error live on
        different scales (the reason this isn't just band_heat reused)."""
        if not self.scored or not self.ideal_weight \
                or not isinstance(self.ideal, (int, float)):
            return 0.0
        return min(self.ideal_error / self.ideal_weight, 1.0)


_AGGREGATION_ABBR = {"low": "L", "avg": "A", "high": "H"}



@dataclass
class ParameterRow(_Row):
    """One named scalar from the resolved parameter table."""

    name: str = ""
    group: str = ""

    @property
    def value(self) -> Any:
        return self.parameters.get(self.name)

    @property
    def numeric(self) -> float:
        value = self.value
        return float(value) if isinstance(value, (int, float)) else 0.0

    @property
    def is_bool(self) -> bool:
        return isinstance(self.value, bool)

    @property
    def display(self) -> str:
        """Booleans and numbers share one column here, so formatting is the
        row's job rather than the column's."""
        return format_parameter_value(self.value)

    @property
    def is_derived(self) -> bool:
        """A formula output rather than an input -- either flagged as such by
        the extraction, or carried as an expression/weight rule in the
        parameter set. These render as output, never as an editable input."""
        return self.session.is_derived(self.name)

    @property
    def origin(self) -> str:
        """Which layer last set this, for the tooltip."""
        return self.session.origin_of(self.name)


@dataclass
class PHRow(_Row):
    """One line of the pH model panel (issue #101).

    Unlike every other row type here, there is no single live object a
    getter could re-read on each repaint: a "proton balance" row's subject
    is one entry of a dict PHBlock built and discarded, a "batch
    conditions" row's subject is a MixSettings field, an "ingredient pH
    chemistry" row's subject is a raw product.chemistry record. Rather than
    inventing a getter per shape, `panels/ph_model.py`'s build_rows does the
    one read each row needs and hands back the already-formatted answer --
    `item`/`value`/`unit`/`basis`/`detail` are plain fields, not properties.
    `tone` defaults to "output" (a computed figure); build_rows sets
    "benchmark" for the handful of fixed physical/model constants (Davies
    A, HCO3_pKa, the nominal ionic-strength ceiling) so they read the same
    way Parameters' own benchmark cells do."""

    item: str = ""
    value: str = ""
    unit: str = ""
    basis: str = ""
    detail: str = ""
    tone: str = "output"
    annotation_key: str = ""


_BUCKET_TOTALS = {
    "quality": lambda result: result.quality,
    "nudge": lambda result: result.nudges,
    "shaper_internal": lambda result: result.shapers_internal,
    "shaper_external": lambda result: result.shapers_external,
}


# One-entry memo of the last breakdown list turned into a dict: every row
# reads it per cell per repaint. Holding the list itself keeps its id from
# being reused while it is the memoized one.
_terms_memo: tuple[list, dict[str, float]] | None = None


def _breakdown_terms(breakdown) -> dict[str, float] | None:
    global _terms_memo
    if breakdown is None:
        return None
    if _terms_memo is None or _terms_memo[0] is not breakdown:
        _terms_memo = (breakdown, dict(breakdown))
    return _terms_memo[1]


@dataclass
class BreakdownRow(_Row):
    """One entry of Result.breakdown (M6) -- a single scoring term, or (for
    the panel's own "Totals" section) one of the four bucket totals
    themselves, shown the same way so the panel needs only one row type.
    `key` is one of Result.breakdown's own dot-separated, bucket-prefixed
    strings ("quality.band.Ca", ...) for an itemized term, or a bare bucket
    name ("quality", "nudge", "shaper_internal", "shaper_external") for a
    totals row -- `bucket` handles both, since a bare bucket name has no "."
    to split on and `str.split(".", 1)` returns it unchanged.

    `value` is the figure stored when the row was built -- the fallback only.
    Every read goes through `live_value`, which takes the term from the
    current snapshot's own breakdown, so the numerator always comes from the
    same result as the bucket/score totals it is divided by (issue #189)."""

    key: str = ""
    value: float = 0.0

    @property
    def live_value(self) -> float:
        result = self.snapshot.result
        if "." not in self.key:  # a Totals row: the bucket itself
            getter = _BUCKET_TOTALS.get(self.key)
            return getter(result) if getter else self.value
        terms = _breakdown_terms(result.breakdown)
        return terms.get(self.key, self.value) if terms is not None else self.value

    @property
    def bucket(self) -> str:
        return self.key.split(".", 1)[0]

    @property
    def bucket_total(self) -> float:
        getter = _BUCKET_TOTALS.get(self.bucket)
        return getter(self.snapshot.result) if getter else 0.0

    @property
    def percent_of_bucket(self) -> float:
        total = self.bucket_total
        return self.live_value / total if total else 0.0

    @property
    def percent_of_score(self) -> float:
        score = self.snapshot.result.score
        return self.live_value / score if score else 0.0
