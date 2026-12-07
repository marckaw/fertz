"""
The formulation model: product proportions in, a score out.

This is a from-scratch Python reimplementation of the logic that used to
live on the workbook's TEST sheet (now a frozen legacy artifact, no longer
cross-checked against this module).

PIPELINE

    1. parameters   resolve defaults + override layers, including derived
                    floors and switching weights
    2. proportions  normalize the buffer and acid groups
    3. rates        each product's target concentration -- the ratio chain
    4. doses        target concentration -> physical quantity
    5. totals       ppm per nutrient under three water aggregations
    6. chemistry    proton demand -> acid volume
    7. score        Quality + Nudges + Shapers

Stages 3 and 5 are mutually dependent: a rate can reference a total that a
dose produced, so we iterate to a fixed point, which gives a stable answer
without hardcoding an order.

THE RATIO CHAIN

Rather than fixing every nutrient independently, most are anchored to others
along the ratios that matter agronomically:

    Fe  -> Mn           iron sets manganese
    Mn  -> Cu, Zn       manganese sets copper and zinc
    Fe  -> Cu, Zn       iron also bounds both
    Ca  -> B            calcium sets boron
    K   -> Na           potassium bounds sodium
    N   -> Ca, Mg, S    nitrogen sets the macronutrients

Iron and nitrogen are the free anchors; everything else follows. That is why
changing N_Abs moves the whole formulation coherently instead of breaking the
balance between nutrients.

WATER AGGREGATIONS

Every total is carried three ways -- low, average, high -- for the soft, mean
and hard ends of the base water supply. A formulation is judged against all
three so it stays valid across the range the water actually varies over.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from . import chemistry
from . import evidence
from . import proton_band
from . import reporting
from . import errors
from . import errors_batch
from . import expressions
from . import impurities
from . import ions
from . import paths
from . import store
from .parameters import ParameterSet

# --------------------------------------------------------------------------
# Unit conversions
# --------------------------------------------------------------------------

MG_PER_GALLON_TO_MG_PER_ML = 0.000264172
MG_PER_ML_TO_PPM = 1000.0
MG_PER_GALLON_TO_PPM = (MG_PER_GALLON_TO_MG_PER_ML
                        * MG_PER_ML_TO_PPM)
ML_PER_GALLON_TO_PPM = MG_PER_GALLON_TO_PPM * 1000
P2O5_TO_P = 0.4365                                    # oxide -> element
K2O_TO_K = 0.8301
GALLONS_TO_LITRES = 3.78541
QUARTS_TO_ML = 946.353

UNIT_CONSTANTS = {
    "P2O5_to_P": P2O5_TO_P,
    "K2O_to_K": K2O_TO_K,
    "mg_per_gal_to_ppm": MG_PER_GALLON_TO_PPM,
    "mL_per_gal_to_ppm": ML_PER_GALLON_TO_PPM,
    "gal_to_L": GALLONS_TO_LITRES,
}

# Supplementary water dosed on top of the fixed base batch, rather than
# making it up. Classification is Product.is_base_water/is_supplemental_water
# now (data-driven fields, issue #85) -- no name-set lives here any more.
# A water eligible for both roles (RO H2O today) expands into two Product
# instances at Formulation build time, see _build_water_variants below.
ACID_INCLUDE_SUPPLEMENTARY_WATER = "Acid_Include_Supplementary_Water"

# Sibling to the acid switch above (issue #108), independent of it: gates
# supplementary water's HCO3 out of the buffer/nutrient-band side of the
# math instead -- the HCO3 min/ideal/max band, the toxicity cap, and what
# the NaHCO3/KHCO3 buffer products are implicitly solved against, all of
# which read the shared totals/low/high dict _add_water populates below.
# Deliberately not named with an "On_"/"Buffer_"-prefix that would read as
# toggling On_Buffers (the unrelated buffer-group 100%-sum shaper gate).
BUFFER_INCLUDE_SUPPLEMENTARY_WATER = "Buffer_Include_Supplementary_Water"

# Python-only operational assumption: fraction of the carbonate inventory's
# approach from fresh-mix DIC to the finite atmospheric-CO2 endpoint.
CO2_EXCHANGE_FRACTION = "CO2_Exchange_Fraction"
# The #198 pH/acid band's CO2-exchange-progress range (reporting only).
CO2_EXCHANGE_FRACTION_LOW = "CO2_Exchange_Fraction_Low"
CO2_EXCHANGE_FRACTION_HIGH = "CO2_Exchange_Fraction_High"

# Distinguishes "not overridden, use raw's own value" from "overridden to
# None" in _build_product's keyword args -- both mean something different
# for e.g. static_parameter (a real product may have no Static_* name at
# all). Module-level so it's stable across calls, never constructed twice.
_UNSET = object()

# Chelated-iron minimum shaping (the "Meh Fe" diagnostic).
# Classification is Product.is_fe_chelate now (a data-driven field, so a
# future Python-only chelate product needs no code change here) -- this
# name constant is kept only for readability elsewhere (e.g. test_paths.py's
# test-data dict keys), not as the matching mechanism itself; see
# Product.is_fe_chelate's own docstring for the full reasoning, including
# why FeSO4.7H2O.Na4EDTA is deliberately not also named here.
# FE_CHELATE_MAX_PROPORTION is a bare literal ceiling with no named
# parameter of its own -- one global cap regardless of how many products
# are ever marked is_fe_chelate.
FE_CHELATE_PRODUCT = "FeNa-EDDHA"
FE_CHELATE_MAX_PROPORTION = 10.0

# HCO3-'s own acid/base chemistry, used for the base water's proton demand
# and for the post-acid toxicity check below.  HCO3_PKA is the one shared
# 25 C thermodynamic/infinite-dilution constant (6.35); its product records
# all reference that same source (no longer tracked in data/scalars.json --
# issue #112: a physical chemistry constant, not a recipe-tunable input, so
# it lives here rather than in data/defaults.json alongside settable knobs,
# the same way HCO3_MOLAR_MASS below never had a JSON representation).
# Molar mass is HCO3- itself (H 1.008 + C 12.011 + O3 47.997 = 61.02 g/mol),
# corrected Aug 2026 from a stale 48 (== O3 alone -- looked like a leftover
# copy/paste, not a deliberate figure) that had sat unnoticed on the tap water's
# row since before this project's own alignment work began.
HCO3_MOLAR_MASS = 61.02        # g/mol
HCO3_PKA_NAME = "HCO3_pKa"
HCO3_PKA = chemistry.CARBONATE_PKA1  # 25 C thermodynamic pKa
HCO3_PKA2 = chemistry.CARBONATE_PKA2 # carbonate's second 25 C thermodynamic pKa

# Physical/chemistry constants, alongside UNIT_CONSTANTS above: also
# Python-only, also never in data/defaults.json, but not themselves unit
# conversions -- kept a separate dict so each one's own comment stays next
# to its definition instead of being duplicated in a shared block.
MODEL_CONSTANTS = {
    HCO3_PKA_NAME: HCO3_PKA,
}

# Stock metadata is authoritative for formula-defined titrated acids.  Keep
# these deliberately fixed: issue #75's derivations must not silently change
# with a periodic-table package or a workbook display rounding edit.
ACID_STOCK_ATOMIC_WEIGHTS = {"H": 1.008, "O": 15.999, "Cl": 35.45,
                             "S": 32.06, "P": 30.974, "N": 14.007}


@dataclass(frozen=True)
class AcidStockProperties:
    """Derived, internally consistent properties of one titrated stock.

    ``element_mass_per_mole`` is grams of each element delivered per mole
    of the *primary* formula (the same quantity ``formula_mass *
    pure_element_fractions[element]`` always worked out to) -- for a blend
    (issue #161's "ph Down": H3PO4 plus a secondary species riding along at
    a fixed molar ratio, ``secondary_molar_ratio``), it also folds in the
    secondary's own elements, scaled by that ratio. Unset for every pure
    single-compound stock (``secondary_molar_ratio`` stays 0), so this is
    the one thing callers need read regardless of whether a stock is
    blended.
    """

    formula_mass: float
    molarity: float
    pure_element_fractions: dict[str, float]
    stock_element_fractions: dict[str, float]
    element_mass_per_mole: dict[str, float]
    secondary_molar_ratio: float = 0.0


def _validated_chelates(name, chelates) -> dict:
    """The record's `chelates` (issue #134), checked at load: a typo in an
    agent would otherwise silently drop the metal from the diagnostic."""
    if not chelates:
        return {}
    if not isinstance(chelates, dict):
        raise ValueError(f"{name}: chelates must be an object")
    for metal, entry in chelates.items():
        agent = entry.get("agent") if isinstance(entry, dict) else None
        ratio = entry.get("ligand_per_metal") if isinstance(entry, dict) else None
        if (metal not in ("Fe", "Mn", "Zn", "Cu", "Co")
                or agent not in ("EDTA", "DTPA", "EDDHA")
                or isinstance(ratio, bool) or not isinstance(ratio, (int, float))
                or not math.isfinite(ratio) or ratio <= 0):
            raise ValueError(
                f"{name}: chelates[{metal!r}] needs agent EDTA, DTPA or "
                "EDDHA and a positive ligand_per_metal")
    return deepcopy(chelates)


def _validated_stock_atoms(atoms) -> dict[str, float]:
    if (not isinstance(atoms, dict) or not atoms
            or any(element not in ACID_STOCK_ATOMIC_WEIGHTS
                   or isinstance(count, bool) or not isinstance(count, (int, float))
                   or count <= 0 or int(count) != count
                   for element, count in atoms.items())):
        raise ValueError("acid_stock atoms must be positive integer counts of supported elements")
    return atoms


def derive_acid_stock(stock: dict) -> AcidStockProperties:
    """Validate and derive a formula-defined acid stock.

    ``purity``/``composition`` are compatibility mirrors elsewhere in a
    product record, never alternate input sources for these values.

    An optional ``stock["secondary"]`` (issue #161) describes a second,
    independent species riding along in the same physical liquid at its own
    w/w assay -- ``ph Down``'s monoammonium phosphate alongside its
    phosphoric acid. It shares the primary's density (one physical stock)
    and is validated the same way as the primary's own ``atoms``/``assay``,
    minus ``identity``/``preparation``/``sources`` (those stay the primary
    record's own). ``secondary["nutrient_aliases"]`` (e.g. ``{"NH4": "N"}``)
    mirrors one already-computed element's mass onto another nutrient-
    tracking key that isn't a literal element -- MAP's nitrogen is entirely
    ammonium-form, and the model tracks NH4 as its own nutrient total
    alongside N, not derivable from ``atoms`` alone.
    """
    required = {"identity", "formula", "atoms", "assay", "density",
                "preparation", "sources"}
    missing = sorted(required - set(stock))
    if missing:
        raise ValueError(f"acid_stock missing required field(s): {', '.join(missing)}")
    atoms = _validated_stock_atoms(stock["atoms"])
    assay = stock["assay"]
    density = stock["density"]
    if not isinstance(assay, dict) or not isinstance(density, dict):
        raise ValueError("acid_stock assay and density must be objects")
    if assay.get("basis") != "w/w" or not isinstance(assay.get("fraction"), (int, float)) \
            or isinstance(assay.get("fraction"), bool) or not 0 < assay["fraction"] <= 1:
        raise ValueError("acid_stock assay must be a w/w fraction in (0, 1]")
    if (not isinstance(density.get("g_ml"), (int, float))
            or isinstance(density.get("g_ml"), bool) or density["g_ml"] <= 0
            or not isinstance(density.get("temperature_c"), (int, float))):
        raise ValueError("acid_stock density requires positive g_ml and temperature_c")
    if not isinstance(stock["sources"], list) or not stock["sources"]:
        raise ValueError("acid_stock sources must be a non-empty list")
    formula_mass = sum(ACID_STOCK_ATOMIC_WEIGHTS[element] * count
                       for element, count in atoms.items())
    pure = {element: ACID_STOCK_ATOMIC_WEIGHTS[element] * count / formula_mass
            for element, count in atoms.items()}
    molarity = assay["fraction"] * density["g_ml"] * 1000.0 / formula_mass
    element_mass_per_mole = {element: ACID_STOCK_ATOMIC_WEIGHTS[element] * count
                             for element, count in atoms.items()}

    secondary_molar_ratio = 0.0
    secondary = stock.get("secondary")
    if secondary:
        secondary_atoms = _validated_stock_atoms(secondary["atoms"])
        secondary_assay = secondary["assay"]
        if secondary_assay.get("basis") != "w/w" \
                or not isinstance(secondary_assay.get("fraction"), (int, float)) \
                or isinstance(secondary_assay.get("fraction"), bool) \
                or not 0 < secondary_assay["fraction"] <= 1:
            raise ValueError("acid_stock secondary assay must be a w/w fraction in (0, 1]")
        secondary_formula_mass = sum(ACID_STOCK_ATOMIC_WEIGHTS[element] * count
                                     for element, count in secondary_atoms.items())
        secondary_molarity = (secondary_assay["fraction"] * density["g_ml"]
                              * 1000.0 / secondary_formula_mass)
        secondary_molar_ratio = secondary_molarity / molarity
        secondary_mass_per_mole = {element: ACID_STOCK_ATOMIC_WEIGHTS[element] * count
                                   for element, count in secondary_atoms.items()}
        for alias, source in (secondary.get("nutrient_aliases") or {}).items():
            secondary_mass_per_mole[alias] = secondary_mass_per_mole[source]
        for element, mass in secondary_mass_per_mole.items():
            element_mass_per_mole[element] = (
                element_mass_per_mole.get(element, 0.0)
                + secondary_molar_ratio * mass)

    return AcidStockProperties(
        formula_mass=formula_mass,
        molarity=molarity,
        pure_element_fractions=pure,
        stock_element_fractions={element: assay["fraction"] * fraction
                                 for element, fraction in pure.items()},
        element_mass_per_mole=element_mass_per_mole,
        secondary_molar_ratio=secondary_molar_ratio,
    )
# `HCO3_Capacity` (`=10^(pH-HCO3_pKa)/(1+10^(pH-HCO3_pKa))`) is the
# Henderson-Hasselbalch fraction of bicarbonate that *survives* acidification
# to the working pH, i.e. the complement of the bicarbonate proton
# component's "fraction protonated" used for proton demand. Since the
# `4544e12` carbonate-balance rework it is no longer what HCO3 scoring
# compares against -- that's chemistry.PHBlock.hco3_residual
# (fertz/chemistry.py), a full two-pKa carbonate-speciation calculation with
# a CO2-exchange correction, which Formulation substitutes directly into
# scored_totals/low/high against HCO3_Min/HCO3_Ideal/HCO3_Max/HCO3_Toxic
# (plain residual-ppm values, not raw-divided-by-capacity thresholds).
# Since issue #179 only HCO3_Max's dormant ceiling is scored; the floor is 0
# and the ideal is informational. `HCO3_Capacity` today only feeds:
#
#   - Result.hco3_raw (this module): the raw delivered HCO3 before final-pH
#     speciation. (Result.hco3_residual is the chemistry.PHBlock residual
#     itself, the same object scoring reads -- not a Capacity estimate.)
#
# Everything else the model carries for HCO3 -- product compositions,
# totals/low/high, HCO3_Total/HCO3_Min_L -- is raw (pre-adjusted),
# deliberately: the acid dose is sized against the alkalinity it
# neutralizes, and nothing subtracts the neutralized part back out. See
# _live_baseline for why Python computes HCO3_Capacity per pass rather than
# reading data/scalars.json's frozen snapshot.
HCO3_CAPACITY = "HCO3_Capacity"
# Ppm of HCO3 that would cover the base the batch lacks to reach its target
# pH, counting everything except the bicarbonate buffers and the acids
# (chemistry.PHBlock.salt_free_base_deficit). Live, like HCO3_Capacity:
# injected through _live_baseline from the previous fixed-point pass, and
# read only by the buffers' dose ruler (HCO3_Dose_Reference, issue #179).
HCO3_BASE_DEMAND = "HCO3_Base_Demand"
# The post-acid toxicity cap (180 ppm residual HCO3) lives in
# data/nutrient_targets.json's HCO3.toxic, read the normal way via _target
# -- no separate constant here. Sourced 2026-09-21 (issue #3) to the
# moderate/severe boundary on general irrigation-water bicarbonate-severity
# guidance. The check is currently disabled the plain way: HCO3_Toxic_W is
# 0 in data/defaults.json, so cap_error's weight is 0 regardless of what
# actual/cap come out to.

# LIMITS/MINIMIZE stop escalating once quality and model are both "close
# enough" to the best seen with limits on: within PASS_FAIL_THRESHOLD_PERCENT
# of that reference, with an absolute floor so a near-zero reference doesn't
# demand a near-zero result. Lives here (not fertz/solver.py, its only
# consumer until issue #67) because Formulation.evaluate()'s own live refresh
# of Quality_PassFail/Model_PassFail/Quality_Threshold/Model_Threshold needs
# it too -- solver.py imports it back from here.
PASS_FAIL_THRESHOLD_PERCENT = 0.8
PASS_FAIL_THRESHOLD_FLOOR = 0.02


def pass_fail(value: float, ideal: float | None) -> bool:
    """
    Is `value` within tolerance of the best-known-with-limits reference?

    `ideal` unset never passes -- there is nothing to be close to yet.
    """
    if not ideal:
        return False
    threshold = max(ideal / PASS_FAIL_THRESHOLD_PERCENT, PASS_FAIL_THRESHOLD_FLOOR)
    return value <= threshold


def _is_numeric(value) -> bool:
    """
    Whether a resolved value is a usable number on either evaluation path.

    The scalar path's parameter table holds plain floats; the batched one
    holds numpy values (a bound with no per-individual dependence still comes
    back as a 0-d ndarray, not a float). A plain `isinstance(v, (int, float))`
    is therefore wrong in the batch path -- it reads a perfectly good bound as
    "missing" and skips the whole block. Bools are excluded deliberately:
    `True` is an int in Python, and a flag landing in a numeric slot is a bug
    to surface, not to score against.
    """
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float, np.number, np.ndarray))


def _record_purity(raw: dict) -> float:
    """A record's own purity. The purity column doubles as a label holder
    on the water rows ("Total", "Error"), so anything non-numeric means no
    derate."""
    return (float(raw["purity"])
            if isinstance(raw.get("purity"), (int, float)) and raw["purity"]
            else 1.0)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class Product:
    """One ingredient in the formulation."""

    name: str
    kind: str                        # product | buffer | acid | water |
                                      # buffer_total (issue #140 -- a
                                      # solver-only pseudo-ingredient, never
                                      # dosed; see Formulation.__init__)
    unit: str                        # mg | mL | qts
    composition: dict[str, float]    # mass fraction; ppm for water rows
    purity: float
    parameter: str | None            # the P_* proportion parameter
    enable_parameter: str | None     # the On_* flag parameter
    static: bool
    static_parameter: str | None     # the Static_* toggle parameter, if any
    minimize: bool
    minimize_parameter: str | None   # the Min_* toggle parameter, if any
    push: float
    push_parameter: str | None
    bounce: bool
    bounce_parameter: str | None
    rate_expression: dict | None = None
    rate_value: float | None = None
    rate_mode: str = "fixed"          # fixed | computed -- which of the two
                                       # above is actually active; the other
                                       # may still carry a real, preserved
                                       # value (issue #127)
    anchor: dict | None = None
    chemistry: dict = field(default_factory=dict)
    carbonate: dict | None = None
    acid_stock: dict | None = None
    composition_low: dict[str, float] | None = None
    composition_high: dict[str, float] | None = None
    is_trace: bool = False
    """
    Whether this product's dose is checked against the trace
    dispensable-minimum (0.01) rather than the ordinary one (0.4 mL / 50 mg)
    -- set directly per product by extract.py, not inferred. A product's
    nutrient count is not a reliable proxy: the four Na4EDTA chelates and
    the ammonium molybdate salt are genuinely trace despite carrying 3
    composition entries each (metal + S/N + Na), while some multi-nutrient
    blends are not. (Agsil 16H and Si Tech were incorrectly flagged as
    trace in the original extraction too; that was a data error, corrected
    alongside this.)
    """

    is_fe_chelate: bool = False
    """
    Whether this product counts as the "good" chelate for the Meh-Fe
    minimum-shaping diagnostic (see _fe_chelate_error below) -- NOT
    a general "is this product chemically chelated" fact. FeSO4.7H2O.Na4EDTA
    ("Ferrous Sulfate, EDTA-Chelated") is genuinely EDTA-chelated too, but
    the curated list still counts it as "meh" -- an agronomic call
    (EDDHA chelation holds up at this feed's pH; EDTA doesn't), not an
    oversight to "fix" by setting this true for it.

    Read from a curated name lookup by extract.py (FE_CHELATE_NAMES), not
    a per-product formula signal the way is_trace's classification is --
    chelate status was always one curated list, not something each
    product's own formula encoded, so there's no formula text to regex
    against here. A future Python-only chelate product (no workbook row at
    all, per CLAUDE.md's 2026-09-06 data-authority note) sets this directly
    in its own data/products/<slug>.json -- no fertz/model.py change needed.
    """

    density_g_ml: float | None = None
    """
    Documented liquid density (g/mL), when sourced -- corrects the 1 g/mL
    `_add_dosed`/`_add_dosed_batch` otherwise assume for every mL-dosed
    product, and was used to scale this product's own
    `blend_titration.moles_per_ml` species inventory (precomputed at that
    same 1 g/mL default). None for every liquid without a sourced figure
    (the math then falls back to the historical 1.0 g/mL treatment,
    unchanged) and for every non-liquid. Issue #153.
    """

    chelates: dict[str, dict] = field(default_factory=dict)
    """
    Metals this product carries chelated (issue #134):
    {metal: {"agent": "EDTA"|"DTPA"|"EDDHA", "ligand_per_metal": float,
    "source": str}}. Absent = every metal is a salt. Display diagnostic only
    (`fertz.chelation`); nothing in evaluation or scoring reads it.
    """

    edta_mg_per_salt_mg: float | None = None
    """
    A Na4EDTA stock vial's EDTA per mg of its metal salt as mixed (SOLNZ.xlsx
    column J / 1000, issue #134). None for every other product.
    """

    label_composition: dict[str, float] = field(default_factory=dict)
    """
    The record's own `composition` -- label / dry spec -- exactly as stored.
    `composition`, `composition_low/high`, `purity` and the blend titration
    inventory are the evidence-derived values (issue #198, fertz/evidence.py);
    for a product without `composition_evidence` they equal the record's.
    """

    range_provenance: dict[str, str] = field(default_factory=dict)
    """Per-nutrient text naming where the derived central/range came from.
    Empty without `composition_evidence`."""

    proton_band: dict = field(default_factory=dict)
    """
    Proton-band factors relative to the central inventory (issue #198):
    `titratable` {low, high} for formula products, `species` {name: {low,
    high, anchor, reference_bound_protons?}} for blends, `strength` {low,
    high} for an acid stock with `strength_range`. Empty when unsourced.
    Consumed by the phase-4 pH band; evaluation never reads it.
    """

    blend_ionic_per_unit: float = 0.0
    """
    A blend's ionic-strength term per dose unit (mol * z^2 per mL or mg),
    derived at load from its composition and blend-titration record
    (`chemistry.blend_ionic_per_gram`, issues #204 and #209). Zero for every
    product without a `blend_titration` record: formula products state their
    own `chemistry.ions`. Never stored in `data/products`.
    """

    blend_ion_species: dict = field(default_factory=dict)
    """
    The species behind `blend_ionic_per_unit` (mol per dose unit, by
    `ions.SPECIES` name, including the unlisted counter-ion pool): sum of
    c * z^2 over it equals `blend_ionic_per_unit` (issue #169).
    """

    blend_ionic_range: tuple[float, float] = (1.0, 1.0)
    """
    (low, high) factors on `blend_ionic_per_unit` for the #198 band (#209):
    low = the low composition with its unlisted counter-ion all monovalent,
    high = the high composition with it all divalent.
    """

    stock_parameter: str | None = None
    """The per-recipe Stock_* switch (record's `stock_name`) choosing whether
    the `composition_evidence.stock` layer applies -- FeNa-EDDHA can be made
    up as a stock or weighed as powder (default powder). A product with a
    stock layer and no switch is always a stock. See Formulation.is_stock."""

    is_stock: bool = False
    """Whether the stock layer is currently derived onto this Product."""

    impurities: impurities.ImpurityRecord | None = None
    """The record's `impurities` block (#216): trace-contaminant mg/kg for
    the display. Only `impurity_band_high` reaches evaluation."""

    impurity_band_high: dict[str, float] = field(default_factory=dict)
    """Zn / Mo mass fractions of an unlabelled impurity figure (#216): they
    enter the nutrient band's high end only; central, low, the ionic band and
    EC never see them (`impurities.band_high`)."""

    is_base_water: bool = False
    is_supplemental_water: bool = False
    """
    Which role *this* Product instance plays -- mutually exclusive per
    instance, even though a single water's JSON entry can declare itself
    eligible for both (issue #85). `Formulation._build_water_variants`
    reads the JSON's own `base_water`/`supplemental_water` capability
    flags and expands one water spec into one Product per role it's
    eligible for (both sharing the same composition/chemistry), tagging
    each with exactly one of these two set True. Everywhere downstream
    that used to test `product.name in BASE_WATER_PRODUCTS` or
    `EXTRA_WATER_PRODUCTS` reads one of these flags directly instead --
    same shape as is_trace/is_fe_chelate above: a plain data-driven field,
    so a future water needs no fertz/model.py change to support either
    role, or both at once.
    """

    @property
    def is_liquid(self) -> bool:
        return self.unit == "mL"

    @property
    def is_water(self) -> bool:
        return self.kind == "water"

    @property
    def blend_titration(self) -> dict:
        """This product's provisional titration record, if any.

        Not liquid-only: issue #154's estimates cover mg-dosed solids
        (Orchid Food) as well as mL-dosed liquids -- the record itself
        names the inventory basis (`moles_per_ml`/`moles_per_g`), so callers
        key off this dict's presence, not `is_liquid`.
        """
        return self.chemistry.get("blend_titration") or {}


@dataclass
class MixSettings:
    """
    Batch settings.

    The two volumes are not the same thing. `gallons` is the base batch.
    `total_gallons` adds supplementary water dosed on top of it. Acid
    contributions are scaled by the ratio, because the acid is measured
    against the base batch but ends up diluted into the whole.

    `extra_quarts` is populated each pass, in Formulation._dose, from Extra
    RO H2O/Rain's own solved doses -- non-circular, since those doses depend
    only on the fixed base quarts, not on total_gallons itself. Fixed Aug
    2026 (previously a known gap: this stayed at its 0.0 default always,
    making `dilution` a permanent, silent 1.0 no-op), so that a
    supplementary water row's contribution is linear in its proportion,
    exactly like the two base rows.
    """

    gallons: float = 6.0
    pH: float = 6.0
    extra_quarts: float = 0.0
    minimum_ml: float = 0.4
    minimum_mg: float = 50.0
    minimum_quarts: float = 0.25
    minimum_ml_trace: float = 0.01
    minimum_mg_trace: float = 0.01
    hard_limits: bool = False

    @property
    def quarts(self) -> float:
        return self.gallons * 4

    @property
    def total_gallons(self) -> float:
        return (self.extra_quarts + self.quarts) / 4

    @property
    def litres(self) -> float:
        return self.gallons * GALLONS_TO_LITRES

    @property
    def final_litres(self) -> float:
        """Final mixed volume, including supplementary water."""
        return self.total_gallons * GALLONS_TO_LITRES

    @property
    def dilution(self) -> float:
        """Base batch as a fraction of final volume."""
        total = self.total_gallons
        return self.gallons / total if total else 1.0


@dataclass(frozen=True)
class StressBreach:
    """One nutrient or ratio limit crossed by a carbonate stress case."""

    label: str
    kind: str                         # ratio | band | ceiling | toxic
    value: float
    bound: float
    side: str                         # below | above
    variant: str = ""                 # L:L ... H:H, empty for a nutrient
    text: str = ""                    # complete, contextual display string


@dataclass(frozen=True)
class CarbonateStressCase:
    """Consequences of one alternate source-carbon assumption.

    ``totals`` and ``deltas`` contain only nutrients changed by the active
    acid stocks (including a derived P2O5 sibling when P changes) and the
    source-water residual HCO3. ``ratios``
    retains every relevant bounded ratio as ``(A:A, worst-breach-or-None)``;
    the associated worst variant lives on the corresponding StressBreach.
    """

    demand: float
    doses: dict[str, float]
    totals: dict[str, float]
    deltas: dict[str, float]
    ratios: dict[str, tuple[float | None, float | None]]
    breaches: tuple[StressBreach, ...]
    notes: tuple[str, ...]
    hco3_residual: dict[str, float] = field(default_factory=dict)


@dataclass
class Result:
    """One evaluation."""

    doses: dict[str, float]
    ppm: dict[str, float]
    ppm_low: dict[str, float]
    ppm_high: dict[str, float]
    rates: dict[str, float]
    parameters: dict[str, float]
    quality: float
    nudges: float
    shapers_internal: float
    shapers_external: float
    # Final, post-normalization proportion per product name (buffers and
    # acids normalized within their group -- see Formulation._proportions).
    proportions: dict[str, float] = field(default_factory=dict)
    # Pre-normalization proportion per product name -- always populated
    # (cheap: _proportions() already computes it every call), unlike
    # breakdown/contributions below.
    raw_proportions: dict[str, float] = field(default_factory=dict)
    # Residual (post-acid) bicarbonate, {"low", "avg", "high"} -> ppm: the
    # chemistry.PHBlock.hco3_residual scoring substitutes into scored_totals
    # (a full carbonate-speciation calculation, not raw * HCO3_Capacity). It
    # exists because raw is the one basis the totals tables carry and
    # residual is the one the user's targets are written in (HCO3_Min/Ideal/Max),
    # so the number actually being judged is on screen. Populated on both the
    # scalar and the batched path.
    hco3_residual: dict[str, float] = field(default_factory=dict)
    # Raw delivered HCO3 before final-pH speciation. The public ppm tables
    # carry residual HCO3 so reporting and scoring share one physical basis.
    hco3_raw: dict[str, float] = field(default_factory=dict)
    # Issue #182: nutrients whose scaled floor a ceiling clipped, one dict
    # per nutrient (nutrient, scaled_min, ceiling); a warning, not a score
    # term. Scalar path only (the batched path leaves it empty).
    conflicts: list[dict] = field(default_factory=list)
    # Issue #182: reservoir top-off dump point (`reporting.dump_point`),
    # {basis: {liquid: {"T", "ion"}}}; None unless the layer sets
    # `Reservoir_Report` 1. Scalar path only.
    dump_point: dict | None = None

    # Both None unless evaluate(breakdown=True) was asked for -- see that
    # method's docstring. breakdown is a flat, ordered list rather than a
    # dict (squared-log sums are order-sensitive at the ULP, and summing
    # left to right is how the verification suite proves this recording
    # never perturbed the arithmetic it's recording); keys are dot-separated
    # and bucket-prefixed ("quality.band.Ca", "nudge.toxic.HCO3",
    # "shaper_internal.push.<product>", "shaper_external.acid_100") so a
    # reader can recover which of quality/nudges/shapers_internal/
    # shapers_external a term belongs to from the key alone.
    breakdown: list[tuple[str, float]] | None = None
    # {product name: {nutrient: ppm}} -- the real per-product accumulation
    # _add_water/_add_dosed/_add_acids do and normally discard, recorded at
    # the same sites that already compute it (see those methods). Average
    # water only (the same basis `ppm` above uses), P2O5/K2O included via
    # the same per-product oxide derivation _dose applies to the totals.
    contributions: dict[str, dict[str, float]] | None = None
    # Endpoint siblings of ``contributions``.  They are instrumentation
    # only: missing endpoint entries still use nominal composition in the
    # model, but their absence remains visible to the presentation layer.
    contributions_low: dict[str, dict[str, float]] | None = None
    contributions_high: dict[str, dict[str, float]] | None = None
    # Ionic strength of the final mix at the target pH (#207): the fixed
    # point of the pH block's final-state ion inventory (carbonate, phosphate,
    # ammonium, borate, silicate and excess-EDTA re-split at the target pH,
    # Ca/Mg pairs and the acids' anions included). The as-added strength
    # (every ion in its label state) is `PHBlock.ionic_strength_as_added`.
    # Temperature and exchange-endpoint effects stay with #78.
    ionic_strength: float = 0.0
    # Specific conductance (mS/cm at 77 F, #169) of the final mix for the
    # low-water, nominal ("avg") and high-water analyses; keys "low", "avg",
    # "high". Per-ion conductance with PHREEQC's ionic-strength correction
    # over the same final-state inventory as `ionic_strength`; the ends add
    # that water's ion differences to the nominal mix with the acid dose held
    # at nominal (`chemistry.block_conductance`).
    ec: dict[str, float] | None = None
    activity_model_in_range: bool = True
    # Signed proton balance (mol) and its non-negative floor --
    # chemistry.PHBlock.proton_total/.demand. Reporting only (issue
    # #101): nothing scores on these, they exist so the GUI's pH model tab
    # can show what actually sizes the acid dose instead of discarding it.
    proton_total: float = 0.0
    demand: float = 0.0
    fresh_demand: float = 0.0
    co2_exchange_fraction: float = 0.0
    co2_exchange_contribution: float = 0.0
    gamma: float = 1.0
    # Per-labelled-contributor proton balance (chemistry.PHBlock.
    # proton_sources), summing to proton_total. Scalar-path only, same scope
    # as `contributions` above -- evaluate_batch never populates this.
    proton_sources: dict[str, float] = field(default_factory=dict)
    carbonate_diagnostics: list[dict] = field(default_factory=list)
    carbonate_sensitivity: dict[str, dict[str, float]] = field(default_factory=dict)
    # Scalar reporting-only companion to carbonate_sensitivity: demand is
    # translated into the active acid products' doses and nutrient/ratio
    # consequences.  The batched solve path deliberately leaves it empty.
    carbonate_stress: dict[str, dict[str, CarbonateStressCase]] = field(
        default_factory=dict)
    co2_open_air_equilibrium_extra: float = 0.0
    co2_loss_limit_extra: float = 0.0
    co2_exchange_sensitivity: dict[str, float] = field(default_factory=dict)
    # Issue #154: not liquid-only -- an included/excluded blend titration
    # record can belong to a mg-dosed solid (Orchid Food) as well as an
    # mL-dosed liquid, so each entry below carries its own dose unit rather
    # than assuming "mL".
    inferred_titration: dict[str, dict] = field(default_factory=dict)
    uncharacterized_titration: dict[str, dict] = field(default_factory=dict)
    # Issue #198: what the pH/acid band reruns -- the scalar evaluation's own
    # PHBlock plus its acids and exchange range. Scalar path only (None on
    # BatchResult-derived and hand-built Results). The band itself is
    # computed on first read of `proton_band_report` (dozens of PHBlock
    # reruns), so the solver's per-generation evaluations never pay for it.
    proton_band_inputs: Any = field(default=None, repr=False, compare=False)

    @cached_property
    def proton_band_report(self):
        """The #198 pH/acid band (`fertz.proton_band.BandReport`), or None."""
        if self.proton_band_inputs is None:
            return None
        from . import proton_band
        return proton_band.compute(self.proton_band_inputs)

    @property
    def demand_band(self) -> dict[str, float]:
        """Acid demand (mol): central, worst_low/high, rss_low/high (#198)."""
        report = self.proton_band_report
        return report.demand_band if report else {}

    @property
    def acid_dose_band(self) -> dict[str, dict]:
        """Per active acid: dose band (mL) and per-dimension shares (#198)."""
        report = self.proton_band_report
        return report.acid_dose_band if report else {}

    @property
    def proton_source_bands(self) -> dict[str, dict]:
        """Per band dimension: ends, demand/dose deltas and shares (#198)."""
        report = self.proton_band_report
        return report.proton_source_bands if report else {}

    @property
    def acid_dose_stages(self) -> list[dict]:
        """Staged acid additions with predicted pH (#198)."""
        report = self.proton_band_report
        return report.acid_dose_stages if report else []

    @property
    def activity_warning(self) -> str | None:
        """A non-fatal Davies-range diagnostic for UI and CLI boundaries."""
        if self.activity_model_in_range:
            return None
        return ("Davies activity model is outside its nominal I <= 0.5 "
                f"range (I = {self.ionic_strength:.4g})")

    @property
    def target_pH_warning(self) -> str | None:
        """A non-fatal note when the target pH is outside the range the acid
        dose was checked against PHREEQC over (#78, docs/ph-model-envelope.md)."""
        return chemistry.target_pH_warning(self.parameters.get("pH"))

    @property
    def proton_balance_warning(self) -> str | None:
        """Unmet modeled base requirement; acid flooring cannot correct it."""
        if self.proton_total >= 0:
            return None
        return (f"Negative proton balance ({self.proton_total * 1000:.5g} meq): "
                f"the model requires {-self.proton_total * 1000:.5g} meq of base "
                "to reach the target pH. Acid demand is floored at zero; "
                "no corrective base is automatically dosed. "
                "The target pH is not established by this calculation.")

    @property
    def model(self) -> float:
        """Quality + Nudges + internal Shapers."""
        return self.quality + self.nudges + self.shapers_internal

    @property
    def score(self) -> float:
        """External Shapers + Model."""
        return self.shapers_external + self.model

    @property
    def error_value(self) -> float:
        """
        What the optimizer minimizes.

        Offset by 100 so the objective stays strictly positive, which
        Excel's Solver handled better back when this ran there. The offset
        cancels out of every comparison.
        """
        return 100.0 + self.score


@dataclass
class BatchResult:
    """
    Batched sibling of Result (issue #21) -- one Formulation.evaluate_batch()
    call scoring a whole population at once.

    Every field is an (N,) array (or a dict of them), not a single float --
    a dataclass of arrays, not a list of N Result objects, since
    materializing per-individual objects would reintroduce exactly the
    per-individual Python overhead evaluate_batch exists to eliminate.
    """

    doses: dict[str, np.ndarray]
    ppm: dict[str, np.ndarray]
    ppm_low: dict[str, np.ndarray]
    ppm_high: dict[str, np.ndarray]
    rates: dict[str, np.ndarray]
    parameters: dict
    quality: np.ndarray
    nudges: np.ndarray
    shapers_internal: np.ndarray
    shapers_external: np.ndarray
    ionic_strength: np.ndarray
    activity_model_in_range: np.ndarray
    proton_total: np.ndarray
    demand: np.ndarray
    ec: dict[str, np.ndarray] = field(default_factory=dict)
    proportions: dict[str, np.ndarray] = field(default_factory=dict)
    hco3_raw: dict[str, np.ndarray] = field(default_factory=dict)
    hco3_residual: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def target_pH_in_range(self) -> np.ndarray:
        """(N,) bool: each row's target pH is inside the checked envelope.
        ``row(i).target_pH_warning`` carries the text (#78)."""
        n = len(self.quality)
        return np.broadcast_to(
            chemistry.target_pH_in_range(self.parameters["pH"]), (n,))

    @property
    def model(self) -> np.ndarray:
        """Quality + Nudges + internal Shapers."""
        return self.quality + self.nudges + self.shapers_internal

    @property
    def score(self) -> np.ndarray:
        """External Shapers + Model."""
        return self.shapers_external + self.model

    @property
    def error_value(self) -> np.ndarray:
        """What the optimizer minimizes. See Result.error_value."""
        return 100.0 + self.score

    def row(self, i: int) -> Result:
        """
        Slice one individual out as an ordinary Result.

        Debug/equivalence-testing use only -- never call this from the hot
        path (pymoo's per-generation objective): materializing a
        per-individual dict here is exactly the per-individual overhead
        evaluate_batch exists to avoid. Its only real job is letting
        test_evaluate_batch.py compare one row of a batch call against a
        genuine evaluate() call field-by-field.
        """
        def _slice(mapping: dict) -> dict:
            sliced = {}
            for key, value in mapping.items():
                if value is None:
                    sliced[key] = None
                    continue
                array = np.asarray(value)
                sliced[key] = float(array[i]) if array.ndim else float(array)
            return sliced

        def _scalar(value) -> float:
            array = np.asarray(value)
            return float(array[i]) if array.ndim else float(array)

        return Result(
            doses=_slice(self.doses),
            ppm=_slice(self.ppm),
            ppm_low=_slice(self.ppm_low),
            ppm_high=_slice(self.ppm_high),
            rates=_slice(self.rates),
            parameters=_slice(self.parameters),
            quality=_scalar(self.quality),
            nudges=_scalar(self.nudges),
            shapers_internal=_scalar(self.shapers_internal),
            shapers_external=_scalar(self.shapers_external),
            ionic_strength=_scalar(self.ionic_strength),
            ec=_slice(self.ec),
            activity_model_in_range=bool(self.activity_model_in_range[i]),
            proportions=_slice(self.proportions),
            hco3_raw=_slice(self.hco3_raw),
            hco3_residual=_slice(self.hco3_residual),
            proton_total=_scalar(self.proton_total),
            demand=_scalar(self.demand),
        )


# --------------------------------------------------------------------------
# Formulation
# --------------------------------------------------------------------------


class Formulation:
    """A spec plus a parameter set. Call evaluate() to score a vector."""

    MAXIMUM_PASSES = 40
    TOLERANCE = 1e-12

    def __init__(self, spec: dict, parameters: ParameterSet,
                 settings: MixSettings | None = None):
        self.spec = spec
        self.parameter_set = parameters
        self.settings = settings or MixSettings()
        self.nutrients: list[str] = spec["nutrients"]

        self._hco3_chemistry = chemistry.resolve_chemistry({
            "molar_mass": HCO3_MOLAR_MASS,
            "fraction": 1.0,
            "proton_components": [{
                "pKa_name": HCO3_PKA_NAME,
                "count": 1,
                "deprotonated_charge": -1,
                "protonated_charge": 0,
                "reference_bound_protons": 0,
            }],
        }, MODEL_CONSTANTS)

        # Issue #198: the `priors` block of data/composition_priors.json,
        # consumed by evidence.derive for records that cite a prior. None for
        # a flat legacy spec or a tree without the generated file.
        self.composition_priors: dict | None = spec.get("composition_priors")
        # Issue #218: display caps for the Trace contaminants rows
        # (impurities.parse_caps); empty for a spec without the file.
        self.trace_caps = impurities.parse_caps(spec.get("trace_caps"))
        # Records whose stock layer follows a per-recipe Stock_* switch, kept
        # raw so _apply_settings_from_parameters can re-derive them.
        self._stock_switched: dict[str, dict] = {}
        self.products = []
        for raw in spec["products"]:
            if raw.get("helper"):
                continue
            if raw.get("kind") == "water":
                self.products.extend(self._build_water_variants(raw))
            else:
                self.products.append(self._build_product(raw))
        # Issue #140: P_Buffer_Total ("Total (HCO3)") is a free variable the
        # solver adjusts like any product -- bounded [0,2], separate from
        # each buffer's own raw split, gated by its own enable_parameter
        # (On_Buffers) the same way a product's On_* parameter gates it.
        # Represented here as a synthetic Product rather than a
        # parallel free-scalar mechanism so it rides free_products()/
        # bounds()/the baseline save-restore machinery already keyed by
        # product name (fertz/solver.py's _save_baseline/_load_baseline).
        # No data/products/*.json entry -- it isn't an ingredient, so it's
        # never built via _build_product, and is appended at the *end* of
        # self.products so no real product's bitmask() bit index shifts.
        # kind="buffer_total" keeps it out of every dosing/chemistry loop
        # (_dose skips it outright) and every buffer-group membership check
        # (kind == "buffer").
        self._buffer_total_product = Product(
            name="Total (HCO3)", kind="buffer_total", unit="mg",
            composition={}, purity=1.0, parameter="P_Buffer_Total",
            enable_parameter="On_Buffers", static=False,
            static_parameter=None, minimize=False, minimize_parameter=None,
            push=0.0, push_parameter=None, bounce=False,
            bounce_parameter=None, chemistry={})
        self.products.append(self._buffer_total_product)
        self.by_name = {p.name: p for p in self.products}
        self.targets = spec["nutrient_targets"]
        self.ratio_blocks = spec["ratio_blocks"]

        # Values computed on the fly rather than stored as raw input data.
        # They seed the parameter table and any override layer wins over them.
        self.baseline = {
            name: entry["value"] for name, entry in spec["scalars"].items()
            if (not entry.get("constant")
                and isinstance(entry.get("value"), (int, float, bool)))
        }
        self.baseline.update(UNIT_CONSTANTS)
        self.baseline.update(MODEL_CONSTANTS)

        self._raw_proportions: dict[str, float] = {}
        self._pH_block: chemistry.PHBlock | None = None
        self._pH_block_batch: chemistry.PHBlockBatch | None = None
        self._hco3_base_demand: float = 0.0
        self._hco3_base_demand_batch: np.ndarray | None = None
        self._apply_settings_from_parameters()

    # -- construction ------------------------------------------------------

    def _build_product(self, raw: dict, *, name=_UNSET,
                       parameter=_UNSET, enable_parameter=_UNSET,
                       static_override=_UNSET, static_parameter_override=_UNSET,
                       minimize_parameter_override=_UNSET,
                       push_parameter_override=_UNSET,
                       bounce_parameter_override=_UNSET,
                       is_base_water: bool = False,
                       is_supplemental_water: bool = False) -> Product:
        """Build one Product from one raw spec dict.

        The keyword-only overrides exist only for `_build_extra_water_variant`
        below: a water eligible for both roles reuses this same builder for
        its second (supplemental) instance, sharing composition/chemistry
        with the first but dosed through a different name/parameter set.
        Every ordinary (non-water, or single-role water) product just calls
        this with `raw` alone, unchanged from before issue #85.
        """
        # `static` is extract_products' cached-value read of the recipe's
        # Static? setting -- a snapshot of whichever recipe happened to be
        # live at extraction time, not a per-recipe input. A
        # supplemental-water instance (Rain, or any water's Extra <X>
        # variant, e.g. Extra RO H2O) is always pinned and never gets a
        # per-recipe Static_* name -- enforced below, not just trusted from
        # `raw`/the override kwargs, so a future re-extraction or hand-edit
        # can't silently turn one into a live decision variable with
        # nothing on the other side to match it (issue #48's 2026-09-14
        # hardening follow-up; deliberately keyed on is_supplemental_water
        # rather than a row-range check). Every other row's actual
        # static-ness is resolved per recipe through static_parameter --
        # see Formulation.is_static(). Issue #48.
        resolved_static = (bool(raw.get("static")) if static_override is _UNSET
                           else static_override)
        resolved_static_parameter = (raw.get("static_name")
                                     if static_parameter_override is _UNSET
                                     else static_parameter_override)
        if is_supplemental_water:
            if resolved_static_parameter:
                raise ValueError(
                    f"{raw.get('name')!r}: a supplemental-water instance may "
                    "not carry a Static_* name -- it's always pinned, never "
                    "a per-recipe decision (issue #48)")
            resolved_static = True
        raw_purity = raw.get("purity")
        if isinstance(raw_purity, (int, float)) and not isinstance(raw_purity, bool):
            if (not math.isfinite(raw_purity)
                    or not 0.0 < raw_purity <= 1.0):
                raise ValueError(
                    f"{raw.get('name')!r}: numeric purity must be finite "
                    "and in (0, 1]")
        # Issue #198: label composition stays as stored; evidence (assay,
        # prior, moisture, stock) is derived onto the Product here. Without
        # `composition_evidence` every derived field equals the record's.
        # A switched stock layer starts at its default (powder) and is
        # re-derived from the resolved Stock_* value in
        # _apply_settings_from_parameters.
        stock_parameter = raw.get("stock_name")
        if stock_parameter:
            if raw.get("kind") in ("water", "acid"):
                raise ValueError(f"{raw.get('name')!r}: stock_name is for "
                                 "weighed products, not waters or acids")
            self._stock_switched[raw["name"]] = raw
        derived = evidence.derive(raw, self.composition_priors,
                                  stock=not stock_parameter,
                                  purity=_record_purity(raw))
        impurity_record = impurities.parse(raw.get("name"), raw)
        product = Product(
            name=raw["name"] if name is _UNSET else name,
            kind=raw["kind"],
            unit=raw.get("unit") or "mg",
            composition=derived.composition,
            # `purity` is the assay derate: a less pure product needs more
            # physical material for the same nutrient delivery, so `_add_dosed`
            # divides the dose by it, and the pH block is handed the active
            # mass (dose * purity). `chemistry.fraction` is a different
            # statement -- the titratable-species share of that active mass
            # (a hydrate's, an SiO2 equivalent's), consumed only inside
            # chemistry.moles. A record states an assay in one of them, never
            # both (issues #186/#188).
            # A formula product's evidence enters here as effective purity
            # (_record_purity times its spec/prior and moisture factors).
            purity=derived.purity,
            parameter=raw.get("p_name") if parameter is _UNSET else parameter,
            enable_parameter=(raw.get("on_name") if enable_parameter is _UNSET
                              else enable_parameter),
            static=resolved_static,
            static_parameter=resolved_static_parameter,
            minimize=bool(raw.get("minimize")),
            minimize_parameter=(raw.get("min_name")
                                if minimize_parameter_override is _UNSET
                                else minimize_parameter_override),
            push=(float(raw["push"])
                  if isinstance(raw.get("push"), (int, float)) else 0.0),
            push_parameter=(raw.get("push_name")
                            if push_parameter_override is _UNSET
                            else push_parameter_override),
            bounce=bool(raw.get("bounce")),
            bounce_parameter=(raw.get("bounce_name")
                              if bounce_parameter_override is _UNSET
                              else bounce_parameter_override),
            rate_expression=raw.get("rate_expression"),
            rate_value=(raw.get("rate_value")
                        if isinstance(raw.get("rate_value"), (int, float))
                        else None),
            # Falls back to the pre-#127 truthiness inference only when the
            # field is genuinely absent -- every data/products/*.json file
            # carries it explicitly after the #127 backfill.
            rate_mode=(raw.get("rate_mode")
                       or ("computed" if raw.get("rate_expression")
                           else "fixed")),
            anchor=raw.get("anchor"),
            chemistry=chemistry.resolve_chemistry(
                derived.chemistry, MODEL_CONSTANTS),
            carbonate=deepcopy(
                raw.get("carbonate")
                if raw.get("carbonate") is not None
                else (raw.get("chemistry") or {}).get("carbonate")),
            acid_stock=raw.get("acid_stock"),
            composition_low=derived.composition_low,
            composition_high=derived.composition_high,
            label_composition={k: float(v)
                               for k, v in raw["composition"].items()},
            range_provenance=derived.range_provenance,
            proton_band=derived.proton_band,
            stock_parameter=stock_parameter,
            is_stock=bool((raw.get("composition_evidence") or {}).get("stock")
                          and not stock_parameter),
            is_trace=bool(raw.get("is_trace")),
            is_fe_chelate=bool(raw.get("is_fe_chelate")),
            chelates=_validated_chelates(raw.get("name"), raw.get("chelates")),
            edta_mg_per_salt_mg=(
                float(raw["edta_mg_per_salt_mg"])
                if isinstance(raw.get("edta_mg_per_salt_mg"), (int, float))
                else None),
            density_g_ml=(float(raw["density_g_ml"])
                         if isinstance(raw.get("density_g_ml"), (int, float))
                         else None),
            impurities=impurity_record,
            impurity_band_high=impurities.band_high(
                impurity_record, raw["composition"]),
            is_base_water=is_base_water,
            is_supplemental_water=is_supplemental_water,
        )
        self._derive_blend_ions(product)
        if product.acid_stock is not None:
            if (product.composition_low is not None
                    or product.composition_high is not None):
                raise ValueError(
                    f"{product.name}: composition ranges are not supported "
                    "for formula-derived acid stocks")
            if product.kind != "acid":
                raise ValueError(f"{product.name}: acid_stock requires kind='acid'")
            if product.chemistry.get("molar_mass") is not None:
                raise ValueError(
                    f"{product.name}: acid_stock products may not carry "
                    "chemistry.molar_mass")
            stock = derive_acid_stock(product.acid_stock)
            if product.acid_stock.get("strength_range") is not None:
                low, high = evidence.validate_strength_range(
                    product.name, product.acid_stock["strength_range"])
                product.proton_band = {"strength": {"low": low, "high": high}}
            assay = product.acid_stock["assay"]["fraction"]
            if not math.isclose(product.purity, assay, rel_tol=0.0,
                                abs_tol=1e-12):
                raise ValueError(f"{product.name}: purity must mirror "
                                 "acid_stock's own (primary-species) assay")
            if product.acid_stock.get("secondary"):
                # Blended stock (issue #161): "composition" is meaningful
                # here as the whole as-sold stock's own fraction (both
                # species combined), not one pure titrated compound's --
                # there is no single pure substance a blend's composition
                # could otherwise mirror the way the check below assumes.
                for element, mass_per_mole in stock.element_mass_per_mole.items():
                    if element not in self.nutrients:
                        continue
                    as_sold_fraction = (mass_per_mole * assay
                                        / stock.formula_mass)
                    if not math.isclose(product.composition.get(element, 0.0),
                                        as_sold_fraction, rel_tol=0.0,
                                        abs_tol=1e-9):
                        raise ValueError(
                            f"{product.name}: composition.{element} must "
                            "mirror the blended acid_stock's as-sold fraction")
            else:
                for element, fraction in stock.pure_element_fractions.items():
                    if element in self.nutrients and not math.isclose(
                            product.composition.get(element, 0.0), fraction,
                            rel_tol=0.0, abs_tol=1e-9):
                        raise ValueError(
                            f"{product.name}: composition.{element} must mirror "
                            "the acid_stock formula fraction")
        return product

    @staticmethod
    def _derive_blend_ions(product: Product) -> None:
        """Set `Product.blend_ionic_per_unit` from the derived composition
        (issue #204). The mL basis uses the same density `_add_dosed` does."""
        product.blend_ionic_per_unit = 0.0
        product.blend_ion_species = {}
        product.blend_ionic_range = (1.0, 1.0)
        if not product.blend_titration:
            return
        density = (product.density_g_ml or 1.0) if product.is_liquid else None
        grams_per_unit = density if product.is_liquid else 1.0e-3

        def term(table: dict | None, fill: float) -> float:
            # A nutrient a range omits sits at its central value.
            return chemistry.blend_ionic_per_gram(
                {**product.composition, **(table or {})},
                product.blend_titration, density, fill)

        central = term(None, chemistry.UNLISTED_ION_FILL)
        product.blend_ionic_per_unit = grams_per_unit * central
        product.blend_ion_species = ions.scaled(
            chemistry.blend_species_per_gram(
                product.composition, product.blend_titration, density,
                chemistry.UNLISTED_ION_FILL), grams_per_unit)
        if central:
            low = term(product.composition_low, chemistry.UNLISTED_ION_FILL_LOW)
            high = term(product.composition_high,
                        chemistry.UNLISTED_ION_FILL_HIGH)
            product.blend_ionic_range = (min(low, central) / central,
                                         max(high, central) / central)

    def _build_water_variants(self, raw: dict) -> list[Product]:
        """Expand one water spec into the 1-2 Products it's eligible to be
        (issue #85): `raw`'s own `base_water`/`supplemental_water` booleans
        say which role(s) it plays, replacing the old hardcoded
        BASE_WATER_PRODUCTS/EXTRA_WATER_PRODUCTS name-set membership. A
        water eligible for only one role builds exactly one Product, using
        its own on_name/p_name/static_name unchanged. A water eligible for
        both (RO H2O today) also gets a second, supplemental-role Product
        from _build_extra_water_variant, sharing this same composition/
        chemistry but dosed through its own extra_on_name/extra_p_name."""
        base_water = bool(raw.get("base_water"))
        supplemental_water = bool(raw.get("supplemental_water"))
        if not base_water and not supplemental_water:
            raise ValueError(
                f"{raw['name']}: a water product must set base_water and/or "
                "supplemental_water true (issue #85)")
        variants = [self._build_product(
            raw, is_base_water=base_water,
            is_supplemental_water=supplemental_water and not base_water)]
        if base_water and supplemental_water:
            variants.append(self._build_extra_water_variant(raw))
        return variants

    def _build_extra_water_variant(self, raw: dict) -> Product:
        """The supplemental-water slot for a water also eligible as base
        water -- one more Product sharing `raw`'s own composition/
        chemistry, dosed through its own extra_on_name/extra_p_name pair.
        Located by name, deliberately: worksheet coordinates never entered
        Product or its source data.
        Always static with no Static_* name of its own, like Rain; neither
        is a candidate RunTheSolver's own free-variable loop ever sees,
        issue #48."""
        extra_p_name = raw.get("extra_p_name")
        extra_on_name = raw.get("extra_on_name")
        if not extra_p_name or not extra_on_name:
            raise ValueError(
                f"{raw['name']}: supplemental_water requires extra_p_name "
                "and extra_on_name")
        return self._build_product(
            raw,
            name=f"Extra {raw['name']}",
            parameter=extra_p_name,
            enable_parameter=extra_on_name,
            static_override=True,
            static_parameter_override=None,
            minimize_parameter_override=None,
            push_parameter_override=None,
            bounce_parameter_override=None,
            is_base_water=False,
            is_supplemental_water=True,
        )

    def _apply_settings_from_parameters(self) -> None:
        """Batch settings are parameters like any other; mirror them across."""
        current = self.parameters()
        self._apply_stock_switches(current)
        for name, attribute in (("Gallons", "gallons"), ("pH", "pH"),
                                ("Min_ml", "minimum_ml"),
                                ("Min_mg", "minimum_mg"),
                                ("Min_qt", "minimum_quarts")):
            value = current.get(name)
            if isinstance(value, (int, float)):
                setattr(self.settings, attribute, float(value))

    def is_stock(self, product: Product, parameters: dict) -> bool:
        """Whether a product's stock layer applies under this recipe: its
        Stock_* switch when it has one (FeNa-EDDHA, default powder), else
        whether its evidence carries a stock layer at all. Issue #198."""
        if product.stock_parameter:
            return bool(parameters.get(product.stock_parameter, False))
        return product.is_stock

    def _apply_stock_switches(self, parameters: dict) -> None:
        """Re-derive any product whose resolved Stock_* switch differs from
        the layer currently on it, in place (the Product object, and so every
        reference to it, is kept). The switch is a recipe-level input like
        Static_*, but it changes derived composition, so it is honoured at
        load and on `apply()`; a `ParameterSet.pin` after that is not."""
        for product in self.products:
            if not product.stock_parameter:
                continue
            wanted = self.is_stock(product, parameters)
            if wanted == product.is_stock:
                continue
            raw = self._stock_switched[product.name]
            derived = evidence.derive(raw, self.composition_priors,
                                      stock=wanted,
                                      purity=_record_purity(raw))
            product.composition = derived.composition
            product.composition_low = derived.composition_low
            product.composition_high = derived.composition_high
            product.purity = derived.purity
            product.chemistry = chemistry.resolve_chemistry(
                derived.chemistry, MODEL_CONSTANTS)
            product.range_provenance = derived.range_provenance
            product.proton_band = derived.proton_band
            product.is_stock = wanted
            self._derive_blend_ions(product)

    @classmethod
    def load(cls, directory: str | Path | None = None,
             settings: MixSettings | None = None,
             overrides: tuple[str, ...] = (),
             product_patch: dict[str, dict] | None = None) -> "Formulation":
        """
        Load spec and parameters, optionally applying override layers.

            Formulation.load(overrides=("SUCCZ", "ACIDZ", "LOW_FE"))

        `directory` None resolves the data folder through `fertz.paths.data_dir()`.

        `product_patch`, keyed by product name, shallow-merges fields into
        the matching product dict before products are built -- the fertz_gui
        ingredient-editing scratch layer (Session.product_edits) applies
        pending purity/push/bounce/minimize/composition/... edits this way,
        the same "rebuild fresh from source plus an overlay" principle
        Session.edits already uses for parameters, rather than mutating a
        built Product afterwards (see Session._rebuild_with_edits's
        docstring for why: a fresh Formulation is rebuilt on every change
        regardless, so patching here is the one place that reapplication
        can never be forgotten). None (the default) is a byte-identical
        no-op.
        """
        directory = paths.data_dir(directory)
        spec = store.load_spec(directory)
        if product_patch:
            spec = dict(spec, products=[
                dict(p, **product_patch[p["name"]]) if p["name"] in product_patch
                else p
                for p in spec["products"]])
        parameters = ParameterSet.load(directory)
        if overrides:
            parameters.apply(*overrides)
        formulation = cls(spec, parameters, settings)
        # issue #63: settings must mirror the resolved Gallons/pH/Min_ml/
        # Min_mg/Min_qt, or the dosing math (which reads settings.gallons
        # directly, not the resolved parameter table) runs at MixSettings()'s
        # bare dataclass defaults (6.0/6.0/...) regardless of what `overrides`
        # resolved those parameters to. __init__ now does this itself; the
        # explicit call is an idempotent re-sync kept so load() never depends
        # on that.
        formulation._apply_settings_from_parameters()
        return formulation

    def apply(self, *overrides: str) -> "Formulation":
        """Chain further override layers onto a loaded formulation."""
        self.parameter_set.apply(*overrides)
        self._apply_settings_from_parameters()
        return self

    # -- parameters --------------------------------------------------------

    @staticmethod
    def _ppm_hco3(moles_base, volume_l):
        """Moles of base as the HCO3 ppm that would supply it (HCO3_Base_Demand)."""
        volume = np.asarray(volume_l, dtype=float)
        safe = np.where(volume != 0, volume, 1.0)
        value = np.where(volume != 0,
                         moles_base * HCO3_MOLAR_MASS * 1000.0 / safe, 0.0)
        return float(value) if np.ndim(value) == 0 else value

    def _live_baseline(self,
                       hco3_base_demand: float | np.ndarray = 0.0) -> dict:
        """
        `baseline` with `HCO3_Capacity` recomputed for this batch's pH.

        `HCO3_Capacity` is flagged `"derived": true` in data/scalars.json, so
        `baseline` carries whatever the extraction-time snapshot evaluated
        to (0.442688..., the pH-6.0 value). But the real quantity is a
        *live function* of pH -- `=10^(pH-HCO3_pKa)/(1+10^(pH-HCO3_pKa))`
        -- so it tracks `pH`, and the frozen snapshot did not. That mattered,
        because unlike the other ~65 frozen "derived" scalars this one is
        genuinely consumed by
        scoring and dosing math (at the time): `HCO3_Min`/`HCO3_Ideal`/
        `HCO3_Max` were all `<residual intent>/HCO3_Capacity` expressions in
        data/defaults.json, and HCO3_Ideal was both bicarbonate buffers'
        rate_expression (since issue #179 the buffers' ruler is raw ppm,
        HCO3_Dose_Reference = max(HCO3_NH4_Acidity, HCO3_Base_Demand)). Editing
        `pH` therefore moved _nudges' own inline copy of this same fraction
        while leaving every threshold pinned at its pH-6.0 value.
        (docs/issues/67's "confirmed display-only" finding does not cover
        this name -- its grep looked in *.py only and missed the
        `"parameter": "HCO3_Capacity"` references in the data tree.)

        `HCO3_Base_Demand` (issue #179) rides the same route: it comes from
        the previous fixed-point pass's PHBlock (`salt_free_base_deficit`),
        which no data expression can see, so evaluate()/evaluate_batch()
        pass it in and it lands in `base` before any derivation runs.

        `HCO3_Capacity`'s escape hatch here is a last resort, not the first
        one to reach for: 11 other "derived" scalars.json entries that are
        genuinely consumed downstream (`RO_H2O_Max`, `S_Min`, every
        `<Nutrient>_Min`, ...) recompute live the *ordinary* way instead --
        each also carries a same-named `"expression"` entry in
        data/defaults.json, so ParameterSet.resolve()'s own fixed-point loop
        (see that method) refreshes them every pass with no Python
        involved at all. `Quarts` (issue #116) turned out to belong there,
        not here: `Quarts = Gallons * 4` is an ordinary product of a
        parameter and a constant, exactly the shape data/defaults.json's
        expression DSL (fertz/expressions.py) already handles, so it now has
        its own defaults.json expression entry rather than a hand-computed
        override here. `HCO3_Capacity` is the one name that can't take that
        route: `1/(1+10^(pKa-pH))` needs a real power function, and
        fertz/expressions.py's terms-of-factors DSL has no exponentiation
        (only products, with optional division) -- so it's computed in
        Python and injected here, the only name that actually needs to be.
        Before adding a third name to this dict, check whether it can be
        expressed as a data/defaults.json expression like `Quarts` first --
        it almost certainly can be.

        Injected into `base` rather than patched afterwards the way
        `<Nutrient>_Min_Norm` is: ParameterSet.resolve()'s expression fixed
        point runs *inside* that call, so a post-hoc overwrite would land
        after HCO3_Min/HCO3_Ideal/HCO3_Max had already been evaluated against
        the stale value.
        """
        return {**self.baseline,
                HCO3_CAPACITY: 1.0 / (1.0 + 10 ** (HCO3_PKA
                                                   - self.settings.pH)),
                HCO3_BASE_DEMAND: hco3_base_demand}

    def parameters(self, totals: dict | None = None,
                   aggregates: dict | None = None,
                   hco3_base_demand: float = 0.0) -> dict:
        """
        The flat parameter table for one evaluation pass.

        Derived floors and switching weights depend on the running totals, so
        this resolves per pass rather than once at load.
        """
        resolved = self.parameter_set.resolve(
            totals or {n: 0.0 for n in self.nutrients},
            aggregates or {},
            base=self._live_baseline(hco3_base_demand),
        )

        # <Nutrient>_Min_Norm is referenced by name directly inside
        # several products' own rate expressions -- Ca Prills, Mg Prills,
        # Na2B4O7.10H2O and others all anchor off it, translated verbatim
        # from the original formulas. Nothing stores a per-recipe value for
        # these names (they are not a per-recipe input; see extract.py's
        # comment above extract_nutrient_targets' `rows`), so whatever
        # extract_scalars saw at extraction time became one frozen number
        # every recipe shared regardless of its own N_Abs. Overwrite
        # with the live value (_normalized_minimum, driven by this
        # resolved dict's own N_Abs/N_Min) so a rate expression sees what
        # this recipe's own Min_Norm would actually be, not whichever
        # recipe happened to be loaded when extract.py last ran.
        for nutrient, target in self.targets.items():
            name = target.get("min_norm", {}).get("name")
            if name:
                resolved[name] = self._normalized_minimum(nutrient, resolved)
        # The min-weight switches threshold on exactly these live floors, so
        # they are re-resolved now rather than left on resolve()'s
        # extraction-time snapshot (issue #179).
        self.parameter_set.resolve_weight_rules(
            resolved, totals or {n: 0.0 for n in self.nutrients},
            aggregates or {})

        # Limits_W_0 is itself always Limits_W_Max / Limits_W_0_Divisor --
        # _shapers_external already recomputes it live from those two names
        # rather than ever reading its own frozen value (see the comment
        # above that computation), so nothing in scoring/dosing math depends
        # on this overwrite. It exists purely so the Parameters grid's own
        # "Limits_W_0" row shows the same number the solver is actually using
        # instead of data/scalars.json's extraction-time snapshot (issue #67).
        resolved["Limits_W_0"] = (
            (resolved.get("Limits_W_Max", 0.0) or 0.0)
            / (resolved.get("Limits_W_0_Divisor", 0.0) or 100.0))

        return resolved

    def is_enabled(self, product: Product, parameters: dict) -> bool:
        """
        Whether a product is available.

        The On_* names do not follow the product labels -- the ammonium
        molybdate row is switched by On_NaMo -- so the flag is resolved
        through the product's own enable_parameter name rather than
        derived from the label.
        """
        if not product.enable_parameter:
            return False
        return bool(parameters.get(product.enable_parameter, False))

    def is_static(self, product: Product, parameters: dict) -> bool:
        """
        Whether a product is pinned (the solver may not vary its dose).

        Mirrors is_enabled's shape and reasoning: `Static_H2SO4` etc. are
        per-recipe boolean *inputs*, sitting in the resolved override chain
        exactly like `On_H2SO4`/`P_H2SO4` do -- not something derivable from
        `Product.static` alone, which is a single value frozen at extraction
        time from whichever recipe happened to be loaded then (see
        Product.static's docstring). `Static_H2SO4` is False under the ACID
        family and True everywhere else; `Static_RO_H2O` is True in every
        current recipe despite `Product.static` reading False -- exactly the
        divergence issue #48 tracked.

        `product.static` is the fallback for rows with no named Static_*
        scalar at all -- Rain, and any water's supplemental instance
        (Extra RO H2O today; see _build_extra_water_variant, issue #85).
        """
        if product.static_parameter:
            return bool(parameters.get(product.static_parameter,
                                       product.static))
        return product.static

    def on_states(self, parameters: dict | None = None) -> dict[str, bool]:
        """
        {product name: is_enabled} for every product with an On_* switch.

        This is the recipe's own designated candidate set, sourced from
        its resolved override chain (or a caller-supplied `parameters`) --
        NOT anything derived from a solve's doses. VBA's ZeroItems only
        pins a product on/off while a solve is running (issue #13); a
        saved recipe's own On_* checkboxes are never permanently changed
        by solving it, only its P_* doses are. Callers pushing a solved
        recipe's proportions to Excel should pair them with *this*, so the
        pushed doses (computed under this same on/off gating -- see
        is_enabled) don't land against whichever On_* state happens to
        already be live in the target sheet. See issue #6.
        """
        parameters = parameters if parameters is not None else self.parameters()
        return {p.name: self.is_enabled(p, parameters)
                for p in self.products if p.enable_parameter}

    def static_states(self, parameters: dict | None = None) -> dict[str, bool]:
        """
        {product name: is_static} for every product with a named Static_*
        scalar -- the sibling of on_states(), for the same reason: a pushed
        recipe's doses were solved under this exact static/free gating (see
        free_products()/is_static()), so a caller writing P_*/On_* to Excel
        should write this alongside them rather than leave whatever
        Static_* happens to already be live on the target sheet -- the same
        class of mismatch issue #6 fixed for On_*. See issue #48.
        """
        parameters = parameters if parameters is not None else self.parameters()
        return {p.name: self.is_static(p, parameters)
                for p in self.products if p.static_parameter}

    def is_minimized(self, product: Product, parameters: dict) -> bool:
        """
        Whether a product is currently subject to minimize pressure (issue
        #132).

        Mirrors is_static's shape and reasoning exactly: `Min_H2SO4` etc.
        are per-recipe boolean *inputs* sitting in the resolved override
        chain the same way `Static_H2SO4`/`On_H2SO4` do -- not something
        derivable from `Product.minimize` alone, which is a single value
        frozen at extraction time. `ACID.json` sets `Min_H2SO4` true; every
        other saved recipe leaves it at `data/defaults.json`'s `false`.

        `product.minimize` is the fallback for the ~40 products with no
        named `Min_*` parameter at all -- the original workbook carried a
        per-row minimize cell for those too, but nothing ever overrode one
        away from its extracted default, so treating it as static here is
        behaviorally identical either way.
        """
        if product.minimize_parameter:
            return bool(parameters.get(product.minimize_parameter,
                                       product.minimize))
        return product.minimize

    def minimize_states(self, parameters: dict | None = None) -> dict[str, bool]:
        """
        {product name: is_minimized} for every product with a named Min_*
        scalar -- the sibling of static_states()/on_states(), for the same
        reason: a pushed recipe's doses were solved under this exact
        minimize gating, so a caller writing P_*/On_*/Static_* to Excel
        should write this alongside them too. See issue #132.
        """
        parameters = parameters if parameters is not None else self.parameters()
        return {p.name: self.is_minimized(p, parameters)
                for p in self.products if p.minimize_parameter}

    def push_value(self, product: Product, parameters: dict) -> float:
        """Resolved Push input, with the raw product value as legacy fallback."""
        value = parameters.get(product.push_parameter, product.push)
        return float(value) if isinstance(value, (int, float)) else product.push

    def is_bouncing(self, product: Product, parameters: dict) -> bool:
        """Resolved Bounce input, with the raw product flag as fallback."""
        return bool(parameters.get(product.bounce_parameter, product.bounce))

    def push_states(self, parameters: dict | None = None) -> dict[str, float]:
        parameters = parameters if parameters is not None else self.parameters()
        return {p.name: self.push_value(p, parameters)
                for p in self.products if p.push_parameter}

    def bounce_states(self, parameters: dict | None = None) -> dict[str, bool]:
        parameters = parameters if parameters is not None else self.parameters()
        return {p.name: self.is_bouncing(p, parameters)
                for p in self.products if p.bounce_parameter}

    # -- decision vector ---------------------------------------------------

    @property
    def buffer_total_product(self) -> Product:
        """The synthetic P_Buffer_Total pseudo-product (issue #140) --
        exposed so callers outside this class (Driver._commit_zero_items'
        ZeroItems-parity branch) can identify it without reaching into the
        underscore-prefixed instance attribute directly."""
        return self._buffer_total_product

    def free_products(self, parameters: dict | None = None) -> list[Product]:
        """Products the optimizer controls, in a stable order."""
        parameters = parameters if parameters is not None else self.parameters()
        return [p for p in self.products
                if p.parameter and not self.is_static(p, parameters)
                and self.is_enabled(p, parameters)]

    def initial_vector(self) -> list[float]:
        parameters = self.parameters()
        return [float(parameters.get(p.parameter, 0.0) or 0.0)
                for p in self.free_products(parameters)]

    def bounds(self, parameters: dict | None = None) -> list[tuple[float, float]]:
        """
        Per-variable bounds for the free products.

        The two base-water rows (Tap/RO H2O) are capped at 1: once
        issue #49's remainder normalization went in, a free base water's
        share depends only on its raw value relative to the other *free*
        waters (the static ones are held out separately), so the group is
        genuinely scale-invariant and [0,2] would just double the reachable
        range over the same simplex for no reason. Every
        other free product, including every supplementary water row
        (kind == "water" but not is_base_water, and not reachable by this
        bound before #49 either) is capped at 2, letting the search
        overshoot a target concentration by up to double before the bound
        bites.
        """
        return [(0.0, 1.0) if p.is_base_water else (0.0, 2.0)
                for p in self.free_products(parameters)]

    # -- evaluation --------------------------------------------------------

    def evaluate(self, vector: list[float], breakdown: bool = False) -> Result:
        """
        Score one vector.

        `breakdown=True` is opt-in instrumentation (M6): it threads a
        per-term error list and a per-product/nutrient contribution table
        through the same accumulation sites this already computes and
        discards, at the cost of two extra dict/list allocations and a
        handful of `is not None` checks per call -- everything it records
        was already being computed either way, nothing here changes what
        gets added or in what order. Left False (the default, and every
        call site in the solver's own per-generation hot path,
        `_search`/`evaluate_batch`) it costs exactly those branch checks.
        See Result.breakdown/contributions for the shape.
        """
        parameters = self.parameters()
        proportions = self._proportions(vector, parameters)

        rates: dict[str, float] = {}
        totals = {n: 0.0 for n in self.nutrients}
        low = dict(totals)
        high = dict(totals)
        doses: dict[str, float] = {}
        meh_fe_ppm = 0.0
        contributions: dict[str, dict[str, float]] | None = None

        # Fixed point over the rate/total coupling. The chain is acyclic, so
        # this settles in a few passes; the loop exists so the chain can be
        # extended without reordering anything. The first pass reuses the
        # `parameters` already computed above instead of recomputing it --
        # totals/low/high are still the all-zero dicts built just above at
        # that point, so self.parameters(totals, {"low": low, "high": high})
        # would return a dict identical down to the value, verified directly
        # (Formulation.parameters()'s profiling note) -- every later pass
        # still recomputes fresh, since totals genuinely change from there.
        for pass_number in range(self.MAXIMUM_PASSES):
            if pass_number > 0:
                parameters = self.parameters(
                    totals, {"low": low, "high": high},
                    hco3_base_demand=self._hco3_base_demand)
            new_rates = self._rates(parameters, totals)
            if rates and all(
                abs(new_rates[name] - rates.get(name, 0.0)) <= self.TOLERANCE
                for name in new_rates
            ):
                break
            rates = new_rates
            (doses, totals, low, high, meh_fe_ppm, contributions,
             contributions_low, contributions_high) = self._dose(
                proportions, rates, parameters, totals, breakdown=breakdown)

        parameters = self.parameters(totals, {"low": low, "high": high},
                                     hco3_base_demand=self._hco3_base_demand)
        # Issue #140: parameters() resolves from the frozen override chain,
        # not this call's own searched vector -- overwrite with whatever
        # _proportions just read for the pseudo-product (the searched value
        # when free, or this same frozen value again when not, since
        # raw.setdefault falls back to it) so Result.parameters -- and
        # anything downstream that saves it back out, like recipes.py's
        # post-solve residual -- sees what was actually searched, not the
        # pre-solve constant.
        parameters["P_Buffer_Total"] = self._raw_proportions.get(
            self._buffer_total_product.name, parameters.get("P_Buffer_Total", 0.0))

        raw_hco3 = {"low": low.get("HCO3", 0.0),
                    "avg": totals.get("HCO3", 0.0),
                    "high": high.get("HCO3", 0.0)}
        hco3_residual = self._pH_block.hco3_residual
        scored_totals = dict(totals, HCO3=hco3_residual["avg"])
        scored_low = dict(low, HCO3=hco3_residual["low"])
        scored_high = dict(high, HCO3=hco3_residual["high"])

        terms: list[tuple[str, float]] | None = [] if breakdown else None
        ec = self._pH_block.conductance
        quality = self._quality(scored_totals, scored_low, scored_high,
                                parameters, proportions,
                                meh_fe_ppm, terms=terms, ec=ec)
        nudges = self._nudges(scored_totals, scored_low, scored_high,
                              parameters, terms=terms)
        shapers_internal = self._shapers_internal(proportions, parameters,
                                                  terms=terms)
        shapers_external = self._shapers_external(proportions, doses,
                                                   parameters, terms=terms)

        # Issue #67: refresh the ~59 remaining "derived": true scalars that
        # Formulation.baseline seeded once from data/scalars.json's frozen
        # extraction-time snapshot and nothing since has ever overwritten,
        # confirmed display-only (nothing in scoring/dosing math reads these
        # names -- everything above already used its own live source
        # directly, e.g. scored_totals/rates/doses). Lives here rather than
        # in parameters() because every name below depends on doses/totals/
        # meh_fe_ppm/proportions, none of which exist yet during that
        # method's own dose-less resolve pass; parameters() itself only
        # gained the one exception that doesn't need them (Limits_W_0).
        # Guarded by `name in parameters` throughout so this only refreshes
        # names data/scalars.json already defines, never injects new keys
        # the grid never showed before.
        model_value = quality + nudges + shapers_internal
        score_value = shapers_external + model_value
        for name, value in (
            ("Quality", quality),
            ("Model", model_value),
            ("Score", score_value),
            ("ErrorValue", 100.0 + score_value),
            ("ScoreAbs", abs(score_value)),
            ("ModelAbs", abs(model_value)),
        ):
            if name in parameters:
                parameters[name] = value

        for nutrient in self.nutrients:
            for suffix, source in ((f"{nutrient}_Total", scored_totals),
                                    (f"{nutrient}_Min_L", scored_low)):
                if suffix in parameters and nutrient in source:
                    parameters[suffix] = source[nutrient]

        # <Nutrient>_Rate: unlike _Total/_Min_L, `rates` is keyed by product
        # name, not nutrient -- these six each name one specific carrier
        # product's own computed rate (the same products the GUI's
        # _EXTRA_INGREDIENT_PARAMETERS table already singles out for its
        # Push_* aliases, fertz_gui/panels/parameters.py). Confirmed against
        # Fe_Rate/Mo_Rate: both use a single-factor rate_expression with no
        # ratio-block term (just {"parameter": "Fe_Min_Norm"}/"Mo_Min_Norm"),
        # so they're recipe-independent constants, and both matched their
        # frozen data/scalars.json snapshot exactly. B/Cu/Mn/Zn use a
        # multi-term `max(...)` expression pulling in other nutrients'
        # current totals, so their frozen snapshot no longer matches -- not a
        # wrong mapping, just staleness from formula changes since
        # extraction (the ratio-block fixes, issues #68/#69). HCO3_Rate is
        # the analogous alias for NaHCO3: repository history identifies that
        # name with NaHCO3's rate cell, rather than KHCO3 or an aggregate
        # bicarbonate measure. The two buffer products currently share an
        # expression, but NaHCO3 remains the canonical source for this name.
        for nutrient, product_name in (
            ("B", "Na2B4O7.10H2O"),
            ("Cu", "CuSO4.5H2O.Na4EDTA"),
            ("Fe", "FeSO4.7H2O.Na4EDTA"),
            ("HCO3", "NaHCO3"),
            ("Mn", "MnSO4.H2O.Na4EDTA"),
            ("Mo", "(NH4)6Mo7O24.4H2O"),
            ("Zn", "ZnSO4.7H2O.Na4EDTA"),
        ):
            name = f"{nutrient}_Rate"
            if name in parameters and product_name in rates:
                parameters[name] = rates[product_name]

        if "Total_Count" in parameters:
            parameters["Total_Count"] = self.count_active(doses)
        if "Limits_Count" in parameters:
            parameters["Limits_Count"] = self.limits_shortfall_count(doses)
        if "Minimize_Count" in parameters:
            parameters["Minimize_Count"] = sum(
                1 for product in self.free_products(parameters)
                if self.is_minimized(product, parameters)
                and doses.get(product.name, 0.0) > 0)
        if "Minimize_Sqz" in parameters:
            parameters["Minimize_Sqz"] = self._minimize_squeeze(
                proportions, parameters)
        if "Fe_Meh_Percent" in parameters:
            fe_min_norm = parameters.get("Fe_Min_Norm", 0.0)
            parameters["Fe_Meh_Percent"] = (
                meh_fe_ppm / fe_min_norm if fe_min_norm else 0.0)
        if "Gallons_Total" in parameters:
            parameters["Gallons_Total"] = self.settings.total_gallons
        if "Water_Weight_Sum" in parameters:
            parameters["Water_Weight_Sum"] = sum(
                self._raw_proportions.get(p.name, 0.0)
                for p in self.products if p.is_base_water)

        # These six are always null in data/scalars.json, so
        # Formulation.baseline never seeds them at all (its seeding
        # condition requires an int/float/bool value) -- guard against
        # `self.spec["scalars"]` (are they a recognized name at all) rather
        # than `in parameters` (did baseline manage to seed one), or this
        # refresh would never fire.
        known_scalars = self.spec.get("scalars", {})
        quality_ideal = parameters.get("Quality_Ideal")
        model_ideal = parameters.get("Model_Ideal")
        quality_ideal_limits = parameters.get("Quality_Ideal_Limits")
        model_ideal_limits = parameters.get("Model_Ideal_Limits")
        if "Quality_PassFail" in known_scalars:
            parameters["Quality_PassFail"] = pass_fail(
                quality, quality_ideal_limits)
        if "Model_PassFail" in known_scalars:
            parameters["Model_PassFail"] = pass_fail(
                model_value, model_ideal_limits)
        if "Quality_Percent" in known_scalars:
            parameters["Quality_Percent"] = (
                quality_ideal / quality * 100
                if quality_ideal and quality else 0.0)
        if "Model_Percent" in known_scalars:
            parameters["Model_Percent"] = (
                model_ideal / model_value * 100
                if model_ideal and model_value else 0.0)
        if "Quality_Threshold" in known_scalars:
            parameters["Quality_Threshold"] = (
                max(quality_ideal_limits / PASS_FAIL_THRESHOLD_PERCENT,
                    PASS_FAIL_THRESHOLD_FLOOR)
                if quality_ideal_limits else None)
        if "Model_Threshold" in known_scalars:
            parameters["Model_Threshold"] = (
                max(model_ideal_limits / PASS_FAIL_THRESHOLD_PERCENT,
                    PASS_FAIL_THRESHOLD_FLOOR)
                if model_ideal_limits else None)

        carbonate_sensitivity = self._pH_block.carbonate_sensitivity
        carbonate_stress = self._carbonate_stress(
            self._pH_block, doses, scored_totals, scored_low, scored_high,
            proportions, parameters)
        assert self._pH_block is not None   # set by every _dose pass
        band_inputs = proton_band.BandInputs(
            pH_block=self._pH_block, products=list(self.products),
            acids=[(product, proportions[product.name])
                   for product in self._active_acids(proportions, parameters)],
            exchange_range=(parameters.get(CO2_EXCHANGE_FRACTION_LOW),
                            parameters.get(CO2_EXCHANGE_FRACTION_HIGH)),
            pH=self.settings.pH)

        return Result(
            doses=doses,
            ppm=scored_totals,
            ppm_low=scored_low,
            ppm_high=scored_high,
            rates=rates,
            parameters=parameters,
            quality=quality,
            nudges=nudges,
            shapers_internal=shapers_internal,
            shapers_external=shapers_external,
            proportions=dict(proportions),
            raw_proportions=dict(self._raw_proportions),
            hco3_residual=hco3_residual,
            hco3_raw=raw_hco3,
            conflicts=self._conflicts(parameters),
            dump_point=self._dump_point(
                scored_totals, scored_high, proportions, parameters),
            breakdown=terms,
            contributions=contributions,
            contributions_low=contributions_low,
            contributions_high=contributions_high,
            ionic_strength=self._pH_block.ionic_strength,
            ec=dict(ec),
            activity_model_in_range=bool(chemistry.activity_model_in_range(
                self._pH_block.ionic_strength)),
            proton_total=self._pH_block.proton_total,
            demand=self._pH_block.demand,
            fresh_demand=self._pH_block.fresh_demand,
            co2_exchange_fraction=self._pH_block.co2_exchange_fraction,
            co2_exchange_contribution=self._pH_block.co2_exchange_contribution,
            gamma=self._pH_block.gamma,
            proton_sources=self._pH_block.proton_sources,
            carbonate_diagnostics=self._pH_block.carbonate_diagnostics,
            carbonate_sensitivity=carbonate_sensitivity,
            carbonate_stress=carbonate_stress,
            co2_open_air_equilibrium_extra=(
                self._pH_block.co2_open_air_equilibrium_extra),
            co2_loss_limit_extra=self._pH_block.co2_loss_limit_extra,
            co2_exchange_sensitivity=(
                self._pH_block.co2_exchange_sensitivity),
            proton_band_inputs=band_inputs,
            # Issue #154: keyed off each product's own `blend_titration`
            # record (present or not), never `is_liquid` -- Orchid Food is a
            # mg-dosed solid with an included record, and every other
            # untitrated solid (KNO3, K2SO4, ...) simply has no record at
            # all, so it never shows up in either dict below.
            inferred_titration={
                product.name: {
                    "dose": doses.get(product.name, 0.0),
                    "unit": product.unit,
                    # `meq_per_unit` matches the record's own inventory
                    # basis (mol/mL for a liquid, mol/g for a solid), not
                    # the raw mg dosing unit -- a mg dose is on the gram
                    # basis `basis_unit` names, so it converts here too.
                    "basis_unit": "mL" if product.is_liquid else "g",
                    "total_mol": self._pH_block.proton_sources.get(product.name, 0.0),
                    "meq_per_unit": (
                        self._pH_block.proton_sources.get(product.name, 0.0)
                        * 1000.0 / (doses[product.name] if product.is_liquid
                                    else doses[product.name] / 1000.0)),
                    "basis": product.blend_titration.get(
                        "basis", "provisional inference"),
                    "in_range": chemistry.blend_titration_in_range(
                        product.blend_titration, self.settings.pH),
                    "valid_target_pH": product.blend_titration.get(
                        "valid_target_pH"),
                }
                for product in self.products
                if product.kind != "acid"
                and product.blend_titration.get("included")
                and doses.get(product.name, 0.0) > 0
            },
            uncharacterized_titration={
                product.name: {
                    "dose": doses.get(product.name, 0.0),
                    "unit": product.unit,
                    "reason": product.blend_titration.get("reason"),
                }
                for product in self.products
                if product.kind != "acid"
                and product.blend_titration
                and not product.blend_titration.get("included", False)
            },
        )

    # -- stage 2: proportions ---------------------------------------------

    def _static_remainder_shares(self, raw: dict[str, float], members: list,
                                 parameters: dict,
                                 target: float) -> dict[str, float]:
        """
        Split `target` among `members`' raw values, honoring is_static/
        is_enabled the way issue #49 gave base water: an enabled static
        member takes its raw value as an absolute share of `target`, and
        the enabled non-static members split whatever's left over, in
        proportion to their own raw weights. A disabled member gets 0
        regardless of kind. `scale` keeps the static members' own total at
        min(static_total, target) -- clamped down if they overallocate on
        their own, renormalized up if there's no free member enabled to
        take the slack -- so the group's shares sum to exactly `target`
        whenever an enabled member carries a nonzero raw weight. When every
        enabled member is static at raw 0 the shares sum to 0, not
        `target` (the defaults-only chain did this to the acid group until
        `P_H2SO4` was set to 1).

        This generalizes #49 (which only ever used target=1) to any target,
        which is what lets buffers (target=P_Buffer_Total) and acids
        (target=1) reuse it too (issue #50): with no static member enabled,
        it collapses to plain raw/sum*target -- today's acid/buffer
        normalization exactly -- so wiring a group that has never had a
        static member before changes nothing until one is actually set.
        """
        statics = [p for p in members if self.is_enabled(p, parameters)
                  and self.is_static(p, parameters)]
        frees = [p for p in members if self.is_enabled(p, parameters)
                and not self.is_static(p, parameters)]
        static_total = sum(raw[p.name] for p in statics)
        free_total = sum(raw[p.name] for p in frees)
        if not static_total:
            scale = 0.0
        elif free_total:
            scale = min(1.0, target / static_total)
        else:
            scale = target / static_total
        remainder = target - static_total * scale
        out = {}
        for product in members:
            if product in statics:
                out[product.name] = raw[product.name] * scale
            elif product in frees:
                out[product.name] = (remainder * raw[product.name] / free_total
                                     if free_total else 0.0)
            else:
                out[product.name] = 0.0
        return out

    def _proportions(self, vector: list[float],
                     parameters: dict) -> dict[str, float]:
        """
        Map the decision vector onto per-product proportions.

        Buffers, acids and base water are each normalized within their
        group, via the same static/free/remainder rule
        (`_static_remainder_shares`, issues #48/#49/#50), differing only in
        their target total:

          * buffers share a total set by P_Buffer_Total, so the solver picks
            only the split between bicarbonates;
          * acids are normalized to sum to one because their absolute
            quantity is not free at all -- it is fixed by the proton
            demand the rest of the batch creates;
          * base water (Tap/RO H2O) also sums to one.

        Any group member can be static (issue #48): an enabled static
        member takes its raw value as an absolute share of the group's
        target, and the enabled non-static members split whatever's left in
        proportion to their own raw weights -- a static member's raw value
        means "this fraction (or, for buffers, this much) of the batch", not
        a relative weight. Issue #28 already looked at the base-water
        group's own sum-equals-1 check and judged it non-discriminating by
        construction, for a reason that still holds here: this rule keeps
        the same "always sums to target" identity the plain normalize
        already gave each group, so that check
        stays exactly as inert as it was -- not a new gap this change opens.
        With no static member enabled in a group, the rule collapses to the
        same relative-weight normalization all three groups always used (2/3/1
        normalizes to 2/6, 3/6, 1/6 exactly like 20/30/10 would) -- which is
        why wiring a Static toggle onto a product that never had one changes
        nothing about any existing recipe until that toggle is actually set
        (issue #50).

        All three groups exclude a disabled member (On_* false) from the sum
        as well as forcing it to zero, so a stray nonzero P_* left over on a
        member nobody enabled can't dilute the enabled members' shares --
        water was fixed first (the case that motivated this, see issue #18),
        buffers/acids followed once #19 flagged the same latent hazard there.

        Each group therefore consumes one degree of freedom fewer than it has
        members (one fewer still per enabled static member), which is why
        the solver cannot simply add acid to fix a pH miss.
        """
        raw = {p.name: v for p, v
               in zip(self.free_products(parameters), vector)}
        for product in self.products:
            raw.setdefault(
                product.name,
                float(parameters.get(product.parameter, 0.0) or 0.0)
                if product.parameter else 0.0)

        self._raw_proportions = dict(raw)
        out = dict(raw)

        buffers = [p for p in self.products if p.kind == "buffer"]
        # Issue #140: P_Buffer_Total is searched (raw[...]), not frozen --
        # raw already resolves to the free/searched value when On_Buffers
        # is enabled, and falls back to the resolved parameter otherwise
        # (raw.setdefault above), so this one lookup covers both cases.
        out.update(self._static_remainder_shares(
            raw, buffers, parameters,
            raw.get(self._buffer_total_product.name,
                   parameters.get("P_Buffer_Total", 0.0))))

        acids = [p for p in self.products if p.kind == "acid"]
        out.update(self._static_remainder_shares(raw, acids, parameters, 1.0))

        base_waters = [p for p in self.products if p.is_base_water]
        out.update(self._static_remainder_shares(raw, base_waters, parameters, 1.0))

        return out

    def _buffer_total_hint(self, product: Product) -> str:
        """A sentence fragment appended to a `solve_share` rejection for a
        buffer member, naming the one thing that would actually unblock it.

        The acid and base-water groups' `target` is always exactly `1.0`
        (100% of the acid mix, 100% of the water) -- there is nothing to
        "raise" there, so a bare `product.kind == "buffer"` guard, not a
        generic "change the group's total" promise, is what keeps those two
        groups' rejections from pointing at a control that doesn't exist.

        A buffer member's `target` is `P_Buffer_Total` instead -- a
        resolved parameter like any other, with its own editable cell
        already sitting in the Parameters panel's "Ingredient proportions"
        section (it isn't `derived`, so `ParameterRow`/`_set_value` there
        already accept a typed override; see `fertz_gui/panels/
        parameters.py`). Nothing in the Ingredients grid surfaces that
        today, so a rejection that just says "change the group's total"
        left no way to discover *how* -- this spells it out instead of
        requiring a second trip through the docs or the code to find it."""
        if product.kind != "buffer":
            return ""
        return (" P_Buffer_Total (the buffer group's total, currently "
                "editable in the Parameters panel's \"Ingredient "
                "proportions\" section) is what to raise.")

    def solve_share(self, product: Product, target_share: float,
                    parameters: dict) -> dict[str, float]:
        """
        GUI-editing convenience: the algebraic inverse of
        `_static_remainder_shares`/`_proportions` for whichever group
        `product` belongs to -- given the *displayed* share the user wants
        `product` to end up at, returns the `{parameter: value}` edit(s)
        that make `_proportions` place it there, given the group's other
        current members. Lets the Ingredients grid's "%" column be a true
        WYSIWYG editor for a buffer/acid/base-water member instead of the
        raw dial it used to write directly (which only coincidentally
        matched the displayed, group-normalized share).

        Almost always one entry, `product.parameter` -> the raw weight. The
        one two-entry answer is a lone buffer member whose target lies
        strictly between 0 and the group's remainder: its share is then
        reachable only through `P_Buffer_Total` (see below), so that is
        returned alongside the member's own dial.

        Changes no scoring/solving behavior -- `_proportions`/
        `_static_remainder_shares` themselves are untouched, this just
        picks a better input for the existing parameter edit.

        A product outside all three normalized groups (buffer/acid/base
        water) is already 1:1 WYSIWYG (`Formulation._proportions` leaves
        it as its own raw value), so this is a no-op passthrough for it --
        callers may call this unconditionally rather than checking
        `product.kind`/`is_base_water` themselves first.

        `product`'s own raw weight is deliberately excluded from every
        sibling total below (`other_static_total`/`other_free_total`) --
        it's the very thing being solved for, so folding its current,
        about-to-be-replaced value into a sibling sum would make the
        answer depend on what the cell happened to hold before the edit.

        The regime is chosen exactly the way `_static_remainder_shares`
        chooses it: by whether the *raw weight* of the other free members
        sums to more than zero (`free_total` there), not by whether any
        free sibling is merely enabled -- an enabled free sibling dialled
        to 0 hands out no remainder, so (issue #185) a static next to one
        scales up to the whole target, and a free member next to one is a
        "lone" free member whose share jumps from 0 (raw 0) straight to the
        whole remainder (any positive raw).

        Raises `ValueError` (message meant to be shown to the user as-is)
        for a negative target, an ordinary product above its 200% solver
        bound, or a target the normalized group's current structure cannot
        produce.  Acid/base-water groups have a fixed 100% target; a buffer
        group instead uses its current `P_Buffer_Total`.
        """
        if target_share < 0.0:
            raise ValueError(
                f"{product.name}: a share cannot be negative "
                f"(got {target_share:.1%}).")

        if (product.kind != "buffer" and product.kind != "acid"
                and not product.is_base_water):
            if target_share > 2.0:
                raise ValueError(
                    f"{product.name}: a share must be between 0% and 200% "
                    f"(got {target_share:.1%}).")
            # already 1:1 WYSIWYG -- see docstring
            return {product.parameter: target_share}

        if product.kind == "buffer":
            members = [p for p in self.products if p.kind == "buffer"]
            target = float(parameters.get("P_Buffer_Total", 0.0) or 0.0)
        elif product.kind == "acid":
            members = [p for p in self.products if p.kind == "acid"]
            target = 1.0
        elif product.is_base_water:
            members = [p for p in self.products if p.is_base_water]
            target = 1.0

        siblings = [p for p in members
                   if p.name != product.name and self.is_enabled(p, parameters)]
        other_statics = [p for p in siblings if self.is_static(p, parameters)]
        other_frees = [p for p in siblings if not self.is_static(p, parameters)]
        other_static_total = sum(
            float(parameters.get(p.parameter, 0.0) or 0.0) for p in other_statics)
        other_free_total = sum(
            float(parameters.get(p.parameter, 0.0) or 0.0) for p in other_frees)
        name = product.parameter
        current = float(parameters.get(name, 0.0) or 0.0)

        if target_share == 0.0:
            # Raw 0 gives a share of 0 in every regime, including the group
            # emptying out completely (issue #195 scores that as free).
            return {name: 0.0}

        if self.is_static(product, parameters):
            # Mirrors _static_remainder_shares' static branch, where
            # `scale` depends on the *whole* static pool including
            # `product`'s own (currently-unknown) raw -- so unlike the free
            # branch below, this one genuinely has two regimes rather than
            # one formula:
            #
            #  * with free weight around to soak up whatever's left
            #    (other_free_total > 0), the static pool is capped at
            #    `target` (scale = min(1, target/static_total)); if
            #    `product`'s own raw, added to `other_static_total`,
            #    wouldn't even reach that cap, scale is just 1 and
            #    `product`'s share is its own raw weight, *unscaled* -- i.e.
            #    raw == target_share directly, no algebra needed. That's
            #    true whenever `target_share` is within the "headroom"
            #    `target - other_static_total` left after the other
            #    statics.
            #  * once `target_share` would push the static pool past that
            #    headroom (or there's no free weight to leave any
            #    unclaimed, so the pool always renormalizes to consume all
            #    of `target` regardless of size -- scale = target /
            #    static_total, uncapped), the capped-share equation below
            #    holds instead. Solving `target_share = raw * target /
            #    (other_static_total + raw)` for `raw` gives the same
            #    formula either way, so one branch covers both.
            #
            # Only the "sole weight-carrying member" degenerate case (no
            # other static weight, no free weight to trade against at all)
            # needs its own check up front.
            if other_static_total == 0.0 and other_free_total == 0.0:
                if abs(target_share - target) < 1e-9:
                    return {name: target_share}
                raise ValueError(
                    f"{product.name} is the only enabled member of its "
                    f"group with any weight -- its share is fixed at "
                    f"{target:.1%} regardless of its own weight; give "
                    "another member a nonzero weight to move it."
                    f"{self._buffer_total_hint(product)}")
            if target_share >= target:
                raise ValueError(
                    f"{product.name}: {target_share:.1%} isn't reachable -- "
                    f"the group's other static member(s) already claim "
                    f"{other_static_total:.4g} of a target of {target:.4g}."
                    f"{self._buffer_total_hint(product)}")
            if (other_free_total > 0.0
                    and target_share <= target - other_static_total):
                return {name: target_share}
            return {name: target_share * other_static_total
                    / (target - target_share)}

        # `product` is a free (non-static) member. Unlike the static branch
        # above, `remainder` -- what's left of `target` for the free side
        # after the *other* statics take their (possibly clamped) share --
        # doesn't depend on `product`'s own raw once any free weight is
        # present, so there's no chicken-and-egg regime to resolve there.
        # `scale` clamps the statics to `target` whenever free weight exists
        # (_static_remainder_shares' own `elif free_total:` check).
        scale = 0.0 if not other_static_total else min(
            1.0, target / other_static_total)
        remainder = target - other_static_total * scale

        if other_free_total > 0.0:
            if target_share >= remainder:
                raise ValueError(
                    f"{product.name}: {target_share:.1%} isn't reachable -- "
                    f"only {remainder:.1%} of the group is left for its "
                    "free member(s) once the other statics take their share."
                    f"{self._buffer_total_hint(product)}")
            return {name: target_share * other_free_total
                    / (remainder - target_share)}

        # Lone free member (no other free weight): any positive raw takes
        # the whole `remainder` and raw 0 takes none (target 0 returned
        # above), so only a target equal to `remainder` is reachable through
        # the dial. A buffer group has one more control -- its total -- and
        # reaches an in-between target through that: the new total is the
        # target plus the statics' share, which is the statics' full raw
        # weight once the total is no longer the binding cap.
        if abs(target_share - remainder) < 1e-9:
            return {name: current if current > 0.0 else 1.0}
        if product.kind == "buffer":
            result = {"P_Buffer_Total": target_share + other_static_total}
            if current <= 0.0:
                result[name] = 1.0
            return result
        raise ValueError(
            f"{product.name} is the only enabled free member of its "
            f"group with any weight -- its share is fixed at "
            f"{remainder:.1%} (or 0% to empty it) regardless of its own "
            "weight; give another free member a nonzero weight or use "
            "Static to change it.")

    # -- stage 3: rates ----------------------------------------------------

    def _rates(self, parameters: dict,
               totals: dict[str, float]) -> dict[str, float]:
        """Each product's target concentration -- the ratio chain (column Z)."""
        return {
            product.name: (
                expressions.evaluate(product.rate_expression, parameters,
                                     totals)
                if product.rate_mode == "computed"
                else float(product.rate_value or 0.0)
            )
            for product in self.products
        }

    # -- stages 4-6: doses, totals, chemistry ------------------------------

    def _dose(self, proportions, rates, parameters, previous_totals,
             breakdown: bool = False):
        settings = self.settings

        # Extra water doses as a fraction of the fixed base batch, so --
        # unlike total_gallons, which depends on it -- its own quantity
        # doesn't depend on knowing the final diluted volume. Populate it
        # before the main loop below, so `dilution`
        # reflects this pass's real split for every water row it touches,
        # these two included, rather than staying at its stale default.
        settings.extra_quarts = sum(
            proportions.get(p.name, 0.0) * settings.quarts
            for p in self.products
            if p.is_supplemental_water
            and self.is_enabled(p, parameters)
            and proportions.get(p.name, 0.0)
        )

        doses: dict[str, float] = {}
        totals = {n: 0.0 for n in self.nutrients}
        low = dict(totals)
        high = dict(totals)
        # Endpoint contribution maps mirror the three total tables.  They
        # are breakdown-only instrumentation, so the hot solve path keeps
        # its old allocation behaviour.
        contributions = ({"avg": {}, "low": {}, "high": {}}
                         if breakdown else None)

        # Proton quantities stay extensive, but equilibrium concentrations
        # belong to the freshly prepared final mix, not its base concentrate.
        pH_block = chemistry.PHBlock(
            settings.final_litres, settings.pH,
            co2_exchange_fraction=float(parameters.get(CO2_EXCHANGE_FRACTION, 0.0)))
        acids: list[Product] = []
        chelate_fe_ppm = 0.0

        for product in self.products:
            proportion = proportions.get(product.name, 0.0)

            # Acids are dosed from the proton demand everything else creates,
            # so they wait until the rest of the batch is in.
            if product.kind == "acid":
                acids.append(product)
                doses[product.name] = 0.0
                continue

            # Issue #140: the searched P_Buffer_Total pseudo-product is
            # never dispensed -- no dose entry at all (not even 0.0), so
            # count_active()/bitmask()/straddling_products(), all keyed off
            # `doses`, stay unaware of it for free.
            if product.kind == "buffer_total":
                continue

            if not self.is_enabled(product, parameters) or proportion == 0:
                doses[product.name] = 0.0
                continue

            if product.is_water:
                self._add_water(product, proportion, doses, totals, low,
                                high, pH_block, parameters,
                                contributions=contributions)
            else:
                fe_before = totals.get("Fe", 0.0)
                self._add_dosed(product, proportion, rates, parameters,
                                previous_totals, doses, totals, low, high,
                                pH_block, contributions=contributions)
                if product.is_fe_chelate:
                    chelate_fe_ppm += totals.get("Fe", 0.0) - fe_before

        # Ca, Mg, sulfate and phosphate of everything but the acids, for the
        # ion pairs (#205).
        pH_block.add_pair_ions(**self._pair_ion_moles(totals, pH_block.volume_l))
        self._pH_block = pH_block
        # Before the acids join the balance (they are sized to cancel it).
        self._hco3_base_demand = float(self._ppm_hco3(
            pH_block.salt_free_base_deficit, pH_block.volume_l))
        self._add_acids(acids, proportions, parameters, pH_block,
                        doses, totals, low, high, contributions=contributions)

        # Oxide and elemental forms are two views of one nutrient, and each
        # product declares whichever its label uses: KNO3 states elemental K,
        # the NPK liquids state K2O. Deriving the oxide after summation keeps
        # them consistent however a product was entered.
        for oxide, element, factor in (("P2O5", "P", P2O5_TO_P),
                                       ("K2O", "K", K2O_TO_K)):
            for table in (totals, low, high):
                table[oxide] = table.get(element, 0.0) / factor

        if contributions is not None:
            # Same derivation, applied per product instead of once across
            # the batch -- mirrors the totals-level step above exactly,
            # oxide overwrite semantics included, so a product's own P2O5/
            # K2O contribution is never a second, independently-reasoned
            # implementation.
            for endpoint in contributions.values():
                for per_nutrient in endpoint.values():
                    for oxide, element, factor in (("P2O5", "P", P2O5_TO_P),
                                                   ("K2O", "K", K2O_TO_K)):
                        per_nutrient[oxide] = (per_nutrient.get(element, 0.0)
                                               / factor)

        # Meh Fe: every Fe source except the chelate itself. Feeds
        # _fe_chelate_error's minimum-shaping term.
        meh_fe_ppm = totals.get("Fe", 0.0) - chelate_fe_ppm

        if contributions is None:
            return doses, totals, low, high, meh_fe_ppm, None, None, None
        return (doses, totals, low, high, meh_fe_ppm, contributions["avg"],
                contributions["low"], contributions["high"])

    @staticmethod
    def _record_contribution(contributions, product_name: str, nutrient: str,
                             average: float, low: float, high: float) -> None:
        """Record one already-computed contribution in each breakdown map."""
        if contributions is None:
            return
        for endpoint, value in (("avg", average), ("low", low),
                                ("high", high)):
            contributions[endpoint].setdefault(product_name, {})[nutrient] = value

    @staticmethod
    def _pair_ion_moles(totals, volume_l) -> dict:
        """Final-mix moles of the ion-pair partners from ppm totals; scalar
        or (N,). `chemistry.PAIR_ION_NUTRIENTS` names them."""
        return {
            argument: totals[nutrient] / 1000.0 / molar_mass * volume_l
            for argument, (nutrient, molar_mass)
            in chemistry.PAIR_ION_NUTRIENTS.items() if nutrient in totals}

    @staticmethod
    def _acid_pair_ions(stock: AcidStockProperties, moles) -> dict:
        """Sulfate and phosphate moles one acid's dose brings (#205)."""
        return {
            argument: moles * stock.element_mass_per_mole[nutrient] / molar_mass
            for argument, (nutrient, molar_mass)
            in chemistry.PAIR_ION_NUTRIENTS.items()
            if nutrient in stock.element_mass_per_mole}

    def _add_water(self, product, proportion, doses, totals, low, high,
                   pH_block, parameters, contributions=None):
        """
        Base water contributes ppm directly and doses a volume, not a mass.

        This is where the three aggregations diverge: a source gives its soft
        analysis to the low total and its hard analysis to the high, so the
        formulation is judged across the supply's range.

        Every water row here -- the base batch (Tap H2O, RO H2O) and
        supplementary water dosed on top of it (Extra RO H2O,
        Rain) alike -- is measured against the base batch's own volume, then
        diluted through the full total once any supplementary water is
        actually dosed (`dilution` below). Every water row shares
        the same formula because a supplementary row's own proportion is
        linear here, matching the base rows, once it isn't double-applied --
        see MixSettings' docstring.
        """
        quarts = proportion * self.settings.quarts
        doses[product.name] = quarts
        share = quarts / self.settings.quarts if self.settings.quarts else 0.0
        dilution = self.settings.dilution

        low_composition = product.composition_low or product.composition
        high_composition = product.composition_high or product.composition

        for nutrient in totals:
            average = product.composition.get(nutrient, 0.0)
            # A nutrient the analysis knows only at the average -- because the
            # lab did not report a range, or the original data only ever
            # carried one figure -- maps its low and high onto that average.
            # The alternative, treating the missing ends as zero, would invent a
            # spread nobody measured and drag the worst-case ratio checks
            # toward it. Mapping instead makes those checks neutral for that
            # nutrient: it contributes the same at all three aggregations, so
            # the worst case is decided by nutrients that were actually
            # characterised across a range.
            if (nutrient == "HCO3" and product.is_supplemental_water
                    and not parameters.get(
                        BUFFER_INCLUDE_SUPPLEMENTARY_WATER, False)):
                # Issue #108: a second, independent opt-in from the acid
                # switch below -- that one never reached this totals loop at
                # all, so supplementary water's HCO3 used to count toward the
                # band/ratio-block/toxicity math regardless of its state.
                contribution = 0.0
                low_contribution = 0.0
                high_contribution = 0.0
            else:
                # NO3 in a water record is the nitrate ion; the totals carry
                # nitrate-N like every product (issue #187).
                basis = (chemistry.NITRATE_N_PER_NITRATE_ION
                         if nutrient == "NO3" else 1.0)
                contribution = average * share * dilution * basis
                low_contribution = (low_composition.get(nutrient, average)
                                    * share * dilution * basis)
                high_contribution = (high_composition.get(nutrient, average)
                                     * share * dilution * basis)
            totals[nutrient] += contribution
            low[nutrient] += low_contribution
            high[nutrient] += high_contribution
            self._record_contribution(contributions, product.name, nutrient,
                                      contribution, low_contribution,
                                      high_contribution)

        # Public nutrient accounting above always includes every water (HCO3
        # from supplementary water excepted above, per the buffer switch).
        # Acid accounting is deliberately separate: it needs the source's actual
        # HCO3 mass (source ppm * source share * base litres), never a
        # final-diluted concentration multiplied by the old base volume.
        # Base water always reaches the proton block; supplementary water is
        # opt-in through the recipe parameter.
        include_in_acid = (product.is_base_water
                           or bool(parameters.get(
                               ACID_INCLUDE_SUPPLEMENTARY_WATER, False)))
        include_in_buffer = (product.is_base_water or bool(parameters.get(
            BUFFER_INCLUDE_SUPPLEMENTARY_WATER, False)))
        if pH_block is not None and "HCO3" in totals:
            source_hco3_ppm = product.composition.get("HCO3", 0.0)
            # Every ion the analysis reports, not bicarbonate alone (issue
            # #84). Sits outside the hco3_mg guard below because a water with
            # dissolved ions but no bicarbonate still raises ionic strength,
            # and it is deliberately inside `include_in_acid`: ionic strength
            # only matters here through the activity coefficients the proton
            # balance uses, so a water excluded from that balance has nothing
            # to contribute to it either.
            if include_in_acid:
                pH_block.add_ionic(
                    chemistry.water_ionic_contribution(
                        product.composition, share * dilution),
                    label=product.name,
                    endpoints={
                        "low": chemistry.water_ionic_contribution(
                            low_composition, share * dilution),
                        "high": chemistry.water_ionic_contribution(
                            high_composition, share * dilution)},
                    species=chemistry.water_species_inventory(
                        product.composition, share * dilution),
                    endpoint_species={
                        "low": chemistry.water_species_inventory(
                            low_composition, share * dilution),
                        "high": chemistry.water_species_inventory(
                            high_composition, share * dilution)})
            analyses = {
                "low": low_composition,
                "avg": product.composition,
                "high": high_composition,
            }
            pH_block.add_water_carbon(
                hco3_ppm={key: table.get("HCO3", source_hco3_ppm)
                          for key, table in analyses.items()},
                delivered_litres=share * self.settings.litres,
                carbonate=product.carbonate,
                source_strength={
                    key: chemistry.ionic_strength(
                        chemistry.water_ionic_contribution(table, 1.0))
                    for key, table in analyses.items()
                },
                label=product.name,
                include_in_acid=include_in_acid,
                include_in_buffer=include_in_buffer,
            )

    def _add_dosed(self, product, proportion, rates, parameters,
                   previous_totals, doses, totals, low, high, pH_block,
                   contributions=None):
        # `or 1.0`: unchanged historical treatment for every liquid without
        # a sourced density -- see Product.density_g_ml. Issue #153.
        factor = (ML_PER_GALLON_TO_PPM * (product.density_g_ml or 1.0)
                  if product.is_liquid else MG_PER_GALLON_TO_PPM)
        anchor = self._anchor_fraction(product, rates.get(product.name, 0.0),
                                       parameters, previous_totals)
        if not anchor:
            doses[product.name] = 0.0
            return

        # Reference dose: how much of this product delivers the target
        # concentration of its anchor nutrient, per gallon.
        reference = rates.get(product.name, 0.0) / (factor * anchor)

        # Physical quantity. Sized against total_gallons, not the base
        # batch alone. This is what makes the ppm contribution below
        # correct as a volume-independent figure: it assumes the physical
        # dose scales up to cover however much total volume actually
        # exists, the same way more of a product is needed to hit an
        # unchanged ppm target in a bigger batch. Found live (Aug 2026) via
        # the 100%-extra-water synthetic case -- using `gallons` here left
        # every ordinary dose (and therefore the pH block's proton demand
        # from solids) exactly unchanged by supplementary water, a bug that
        # had gone unnoticed while extra_quarts was stuck at 0. Purity
        # divides here but not in the ppm contribution below, and the
        # asymmetry is correct: a less pure product needs more material to
        # deliver the same nutrient.
        quantity = (reference * proportion * self.settings.total_gallons
                    / (product.purity or 1.0))
        doses[product.name] = self._apply_minimum(product, quantity)
        # A dose the dispensing floor zeroed supplies no nutrient, the same
        # rule _acid_stock_consequence applies to acids.
        floored = quantity > 0 and doses[product.name] == 0

        # The pH block counts moles of the *titratable species*, so it is
        # handed the active mass -- the physical dose derated by the assay
        # (`purity`), exactly the factor `quantity` above divided out.
        # `chemistry.fraction` then only converts that active mass to the
        # species (a hydrate's or a partly-neutralised salt's share), which
        # is why the two fields must never state the same thing (issue
        # #186). Blend titration records are per physical mL or g, so they
        # keep the physical dose (every blend has purity 1 anyway).
        active_mass = doses[product.name] * (product.purity or 1.0)

        # Fully characterised solids enter directly. A deliberately narrow
        # subset of blends -- liquid or, since issue #154, mg-dosed solid --
        # carries a separate provisional titration record; every other
        # blend remains explicit diagnostic unknown.
        if product.blend_titration:
            pH_block.add_blend_titration(
                doses[product.name], product.blend_titration, product.unit,
                label=product.name)
            # The blend's label ions (#204): a titration record carries
            # only the weak species, never the spectator salts.
            if doses[product.name] and product.blend_ionic_per_unit:
                pH_block.add_ionic(
                    chemistry.molarity(
                        doses[product.name] * product.blend_ionic_per_unit,
                        pH_block.volume_l),
                    label=product.name,
                    species=ions.scaled(
                        product.blend_ion_species,
                        chemistry.molarity(doses[product.name],
                                           pH_block.volume_l)))
        elif product.chemistry.get("carbonate"):
            pH_block.add_carbonate_salt(
                active_mass, product.chemistry, label=product.name)
        else:
            pH_block.add(active_mass, product.chemistry,
                         label=product.name)

        low_composition = product.composition_low or product.composition
        high_composition = product.composition_high or product.composition
        for nutrient in totals:
            fraction = product.composition.get(nutrient, 0.0)
            low_fraction = low_composition.get(nutrient, fraction)
            high_fraction = max(
                high_composition.get(nutrient, fraction),
                product.impurity_band_high.get(nutrient, 0.0)
                / (product.purity or 1.0))   # #216: mg/kg as dosed
            supplied = 0.0 if floored else reference * factor * proportion
            contribution = supplied * fraction
            low_contribution = supplied * low_fraction
            high_contribution = supplied * high_fraction
            totals[nutrient] += contribution
            low[nutrient] += low_contribution
            high[nutrient] += high_contribution
            self._record_contribution(contributions, product.name, nutrient,
                                      contribution, low_contribution,
                                      high_contribution)

    def _add_acids(self, acids, proportions, parameters, pH_block,
                   doses, totals, low, high, contributions=None):
        """
        Acid volumes follow from the proton demand, not from a free variable.

        The solver chooses only the split between acids; the total is
        whatever brings the batch to the target pH. Because sulfuric carries
        sulfur and phosphoric carries phosphorus, that split is a nutritional
        decision as much as a pH one -- which is the reason it is exposed to
        the optimizer at all.
        """
        # One extra pass for the acids' own ions (#204): size every acid at
        # the pre-acid ionic strength, add the ions those doses leave in the
        # mix, then size once more at the resulting ionic strength. The ions
        # stay those of the first pass; there is no further iteration. The
        # acids' sulfate and phosphate join the ion-pair balance in the same
        # pass (#205).
        # Sizing reads the block's final-state ionic strength and ion pairs
        # (#207); the as-added ions record their anion state at the as-added
        # strength, and the block re-splits the families at its own fixed
        # point, so the anion follows the final strength.
        demand = pH_block.demand
        strength = pH_block.ionic_strength_as_added
        acid_ions: list[tuple[str, float, dict]] = []
        acid_pair_ions: list[tuple[str, dict]] = []
        for product in acids:
            proportion = proportions.get(product.name, 0.0)
            if (not demand or not product.acid_stock or proportion == 0
                    or not self.is_enabled(product, parameters)):
                continue
            dose, _ = self._acid_stock_consequence(
                product, demand, proportion, pH_block)
            stock = derive_acid_stock(product.acid_stock)
            moles = dose * stock.molarity / 1000.0
            acid_ions.append((product.name, chemistry.molarity(
                moles * chemistry.acid_ionic_per_mole(
                    self.settings.pH, strength, product.chemistry),
                pH_block.volume_l), ions.scaled(
                chemistry.acid_species_per_mole(
                    self.settings.pH, strength, product.chemistry),
                chemistry.molarity(moles, pH_block.volume_l))))
            acid_pair_ions.append(
                (product.name, self._acid_pair_ions(stock, moles)))
        for name, contribution, species in acid_ions:
            if contribution:
                pH_block.add_ionic(contribution, label=name, species=species)
        for name, pair_ions in acid_pair_ions:
            if any(pair_ions.values()):
                pH_block.add_pair_ions(**pair_ions, label=name)

        demand = pH_block.demand
        for product in acids:
            proportion = proportions.get(product.name, 0.0)
            if not self.is_enabled(product, parameters) or proportion == 0:
                continue
            if not product.acid_stock:
                continue

            dose, acid_ppm = self._acid_stock_consequence(
                product, demand, proportion, pH_block)
            doses[product.name] = dose
            for element, contribution in acid_ppm.items():
                totals[element] += contribution
                low[element] += contribution
                high[element] += contribution
                self._record_contribution(contributions, product.name,
                                          element, contribution,
                                          contribution, contribution)
            # #216: an unlabelled Zn / Mo impurity widens the high end only.
            for element, ppm in self._acid_impurity_ppm(product, dose).items():
                high[element] += ppm
                self._record_contribution(contributions, product.name,
                                          element, 0.0, 0.0, ppm)

    def _acid_impurity_ppm(self, product: Product, dose,
                           final_litres=None) -> dict:
        """An acid stock's Zn / Mo impurity ppm (high end only, #216) at an
        authoritative dose: stock mass (dose x `acid_stock.density`) times the
        mass fraction, over the final volume. `dose` and `final_litres` may be
        arrays (the batch path)."""
        if not product.impurity_band_high:
            return {}
        litres = (self.settings.final_litres if final_litres is None
                  else final_litres)
        mass_mg = dose * product.acid_stock["density"]["g_ml"] * 1000.0
        return {element: mass_mg * fraction / litres
                for element, fraction in product.impurity_band_high.items()
                if element in self.nutrients}

    def _acid_stock_ppm(self, stock: AcidStockProperties,
                        dose: float) -> dict[str, float]:
        """One acid stock's elemental ppm at an already-authoritative dose."""
        allocated_moles = dose * stock.molarity / 1000.0
        return {
            element: (allocated_moles * mass_per_mole * 1000.0
                      / self.settings.final_litres)
            for element, mass_per_mole in stock.element_mass_per_mole.items()
            if element in self.nutrients
        }

    def _acid_stock_consequence(self, product: Product, demand: float,
                                proportion: float, pH_block) -> tuple[
                                    float, dict[str, float]]:
        """Size one acid stock and return its post-floor dose and ppm.

        This is the one scalar demand -> dose -> elemental-ppm path used by
        normal dosing and carbonate-stress reporting.  Keeping the dispensing
        floor here is important: its recorded dose is authoritative, so a
        counterfactual dose that floors to zero supplies no nutrient either.
        """
        stock = derive_acid_stock(product.acid_stock)
        allocated_moles = (chemistry.acid_required_moles(
            demand, product.chemistry, self.settings.pH,
            pH_block.ionic_strength, pH_block.ion_pairs) * proportion)
        raw_dose = allocated_moles / stock.molarity * 1000.0
        dose = self._apply_minimum(product, raw_dose)
        return dose, self._acid_stock_ppm(stock, dose)

    def _active_acids(self, proportions, parameters) -> list[Product]:
        """Enabled acid stocks with a positive share -- the ones dosed."""
        return [
            product for product in self.products
            if (product.kind == "acid" and product.acid_stock
                and self.is_enabled(product, parameters)
                and proportions.get(product.name, 0.0) > 0)
        ]

    @staticmethod
    def _stress_distance(value: float, bound: float) -> float:
        """Comparable severity for a direct (unweighted) range breach."""
        if value <= 0 or bound <= 0:
            return math.inf
        return abs(math.log(value / bound))

    def _carbonate_stress(self, pH_block, doses, totals, low, high,
                          proportions, parameters) -> dict[
                              str, dict[str, CarbonateStressCase]]:
        """Translate water-carbon stress demands into recipe consequences.

        The water physics remains owned by ``PHBlock.carbonate_sensitivity``.
        This method swaps the production acid contribution and residual
        HCO3 for each counterfactual, then applies existing nutrient/ratio bound
        helpers without touching any weighted scoring function.
        """
        active_acids = self._active_acids(proportions, parameters)
        baseline_ppm: dict[str, float] = {}
        for product in active_acids:
            assert product.acid_stock   # _active_acids requires one
            stock = derive_acid_stock(product.acid_stock)
            for nutrient, value in self._acid_stock_ppm(
                    stock, doses.get(product.name, 0.0)).items():
                baseline_ppm[nutrient] = baseline_ppm.get(nutrient, 0.0) + value

        out: dict[str, dict[str, CarbonateStressCase]] = {}
        for source, cases in pH_block.carbonate_stress_states.items():
            source_cases: dict[str, CarbonateStressCase] = {}
            for case_label, carbon_state in cases.items():
                demand = carbon_state["demand"]
                case_doses: dict[str, float] = {}
                counterfactual_ppm: dict[str, float] = {}
                for product in active_acids:
                    dose, product_ppm = self._acid_stock_consequence(
                        product, demand, proportions[product.name], pH_block)
                    case_doses[product.name] = dose
                    for nutrient, value in product_ppm.items():
                        counterfactual_ppm[nutrient] = (
                            counterfactual_ppm.get(nutrient, 0.0) + value)

                changed = set(baseline_ppm) | set(counterfactual_ppm)
                deltas = {
                    nutrient: (counterfactual_ppm.get(nutrient, 0.0)
                               - baseline_ppm.get(nutrient, 0.0))
                    for nutrient in changed
                }
                shifted = {"low": dict(low), "avg": dict(totals),
                           "high": dict(high)}
                for table in shifted.values():
                    for nutrient, delta in deltas.items():
                        table[nutrient] = table.get(nutrient, 0.0) + delta

                    # Exactly the same post-summation oxide representation
                    # as _dose(): a phosphoric counterfactual must update
                    # N:P2O5 alongside elemental P.
                    for oxide, element, factor in (("P2O5", "P", P2O5_TO_P),
                                                   ("K2O", "K", K2O_TO_K)):
                        table[oxide] = table.get(element, 0.0) / factor
                if "P" in changed:
                    changed.add("P2O5")
                    deltas["P2O5"] = (shifted["avg"]["P2O5"]
                                      - totals.get("P2O5", 0.0))
                if "K" in changed:
                    changed.add("K2O")
                    deltas["K2O"] = (shifted["avg"]["K2O"]
                                     - totals.get("K2O", 0.0))

                residual = carbon_state["hco3_residual"]
                for key, table in shifted.items():
                    table["HCO3"] = residual[key]
                changed.add("HCO3")
                deltas["HCO3"] = residual["avg"] - totals.get("HCO3", 0.0)

                breaches: list[StressBreach] = []
                for nutrient in sorted(changed):
                    target = self.targets.get(nutrient, {})
                    minimum = self._normalized_minimum(nutrient, parameters)
                    maximum = self._ceiling(nutrient, parameters)
                    if maximum == 0:
                        maximum = parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR)
                    low_value = shifted["low"].get(nutrient, 0.0)
                    high_value = shifted["high"].get(nutrient, 0.0)
                    if (target.get("min", {}).get("applicable", False)
                            and _is_numeric(minimum) and low_value < minimum):
                        breaches.append(StressBreach(
                            nutrient, "band", low_value, minimum, "below",
                            text=(f"{source}: {case_label}: {nutrient} "
                                  f"low {low_value:.4g} ppm is below its "
                                  f"minimum {minimum:.4g} ppm")))
                    if (target.get("v_max", {}).get("applicable", False)
                            and maximum is not None and _is_numeric(maximum)
                            and high_value > maximum):
                        breaches.append(StressBreach(
                            nutrient, "ceiling", high_value, maximum, "above",
                            text=(f"{source}: {case_label}: {nutrient} "
                                  f"high {high_value:.4g} ppm exceeds its "
                                  f"ceiling {maximum:.4g} ppm")))
                    toxic = self._target(nutrient, "toxic", parameters)
                    if toxic == 0:
                        toxic = parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR)
                    toxic_value = self._toxic_actual(
                        nutrient, shifted["high"], parameters)
                    if (target.get("toxic", {}).get("applicable", False)
                            and toxic is not None and _is_numeric(toxic)
                            and toxic_value > toxic):
                        breaches.append(StressBreach(
                            nutrient, "toxic", toxic_value, toxic, "above",
                            text=(f"{source}: {case_label}: {nutrient} "
                                  f"toxic basis {toxic_value:.4g} ppm exceeds "
                                  f"its cap {toxic:.4g} ppm")))

                ratios: dict[str, tuple[float | None, float | None]] = {}
                for block in self.ratio_blocks:
                    keys = ({block["nutrient"]} if block["kind"] == "nutrient"
                            else set(block["numerator"]) | set(block["denominator"]))
                    if not keys & changed:
                        continue
                    minimum = self._block_bound(block, "min", parameters)
                    maximum = self._block_bound(block, "max", parameters)
                    if not (_is_numeric(minimum) and _is_numeric(maximum)):
                        continue
                    denominator = block.get("denominator", ())
                    denominator = ([denominator] if isinstance(denominator, str)
                                   else denominator)
                    if (block.get("skip_if_average_denominator_zero")
                            and not sum(shifted["avg"].get(key, 0.0)
                                        for key in denominator)):
                        continue
                    average = None
                    worst_value = None
                    worst_variant = ""
                    worst_side = ""
                    worst_bound = 0.0
                    worst_distance = -1.0
                    for variant in block["variants"]:
                        actual = self._block_value(block, variant, shifted)
                        if variant["label"] == "A:A":
                            average = actual
                        if actual is None:
                            continue
                        side = ""
                        bound = 0.0
                        if actual < minimum:
                            side, bound = "below", minimum
                        elif actual > maximum:
                            side, bound = "above", maximum
                        if side:
                            distance = self._stress_distance(actual, bound)
                            if distance > worst_distance:
                                worst_value = actual
                                worst_variant = variant["label"]
                                worst_side = side
                                worst_bound = bound
                                worst_distance = distance
                    ratios[block["label"]] = (average, worst_value)
                    if worst_value is not None:
                        breaches.append(StressBreach(
                            block["label"], "ratio", worst_value,
                            worst_bound, worst_side, worst_variant,
                            text=(f"{source}: {case_label}: {block['label']} "
                                  f"{worst_variant} {worst_value:.4g} is "
                                  f"{worst_side} its range "
                                  f"{minimum:.4g}–{maximum:.4g}")))

                notes = ["Residual HCO3 uses the counterfactual source DIC and "
                         "selected exchange/water switches at production ionic "
                         "strength; other source-water nutrients are held fixed."]
                if demand > 0 and not active_acids:
                    notes.append("No active titrated acid share is available; "
                                 "dose and nutrient consequences are not modeled.")
                source_cases[case_label] = CarbonateStressCase(
                    demand=demand,
                    doses=case_doses,
                    totals={nutrient: shifted["avg"].get(nutrient, 0.0)
                            for nutrient in sorted(changed)},
                    deltas={nutrient: deltas.get(nutrient, 0.0)
                            for nutrient in sorted(changed)},
                    ratios=ratios,
                    breaches=tuple(breaches),
                    notes=tuple(notes),
                    hco3_residual=residual)
            out[source] = source_cases
        return out

    def _anchor_fraction(self, product: Product, rate: float,
                         parameters: dict, totals: dict) -> float:
        """
        The composition fraction the reference dose divides by.

        Read from each product's stored anchor data rather than inferred.
        Most rows name one nutrient -- the boron source (Sodium Tetraborate
        Decahydrate, "Borax") anchors on boron, K2SO4 on potassium, the NPK
        liquids on nitrogen. Two choose conditionally, and both are
        genuine one-offs: (NH4)2S2O3 anchors on nitrogen or sulfur, and NaCl
        on chloride or sodium, depending on which target is binding. Both are
        meaningful sources of either nutrient, so which one drives the dose
        depends on what the formulation is short of.

        Purity never enters the anchor (issue #188 removed the dormant
        `uses_purity` flag): `_add_dosed` divides the physical quantity by
        purity once, and applying it here too would count it twice.
        """
        anchor = product.anchor
        if not anchor:
            return 0.0

        if anchor["kind"] == "fixed":
            fraction = product.composition.get(anchor["nutrient"], 0.0)
        elif anchor["kind"] == "conditional":
            fraction = 0.0
            for case in anchor["cases"]:
                if not case.get("when"):
                    continue
                candidate = expressions.evaluate(case["when"], parameters,
                                                 totals)
                if abs(candidate - rate) <= 1e-12 * max(1.0, abs(rate)):
                    fraction = product.composition.get(case["nutrient"], 0.0)
                    break
        else:
            return 0.0

        return fraction

    def _minimum_floor(self, product: Product) -> float:
        """The dispensable minimum for one product."""
        settings = self.settings
        if product.is_water:
            return settings.minimum_quarts
        if product.is_liquid:
            # Every acid row happens to cite the trace threshold too,
            # but that's now read from is_trace directly rather than assumed
            # from kind, in case a future non-acid liquid is genuinely trace.
            return (settings.minimum_ml_trace if product.is_trace
                    else settings.minimum_ml)
        return (settings.minimum_mg_trace if product.is_trace
                else settings.minimum_mg)

    def _apply_minimum(self, product: Product, quantity: float) -> float:
        """
        Drop a dose below the dispensable minimum to zero.

        Applied only in hard-limits mode. In soft mode the sub-minimum
        value is kept and penalized through the L-0 and L-Max terms instead,
        letting the search approach a boundary smoothly rather than hitting a
        cliff. The solver switches modes between phases for that reason: it
        explores in soft mode and commits in hard mode.
        """
        if not self.settings.hard_limits or quantity <= 0:
            return quantity
        return 0.0 if quantity < self._minimum_floor(product) else quantity

    def minimum_floor(self, product: Product) -> float:
        """Public wrapper around _minimum_floor, for callers outside
        Formulation that need one product's dispensing floor without
        rescanning the whole vector (Driver's LIMITS threshold-snap
        injection, _ThresholdSnapInjection)."""
        return self._minimum_floor(product)

    def straddling_products(self, doses: dict[str, float]) -> list[Product]:
        """
        Free products currently straddling their dispensable minimum -- the
        same set limits_shortfall_count counts, returned as products rather
        than a count so a caller (Driver's LIMITS threshold-snap injection)
        can act on which ones, not just how many.
        """
        return [product for product in self.free_products()
                if 0 < doses.get(product.name, 0.0) < self._minimum_floor(product)]

    def limits_shortfall_count(self, doses: dict[str, float]) -> int:
        """
        Products still straddling their dispensable minimum -- the quantity
        `Limits_count` tracks.

        A product counts here only while its dose is positive but under the
        floor -- the state the L-0/L-Max soft-limit terms are penalizing.
        Once it clears the floor, or is dropped to zero, it stops counting.
        The LIMITS ladder escalates for as long as this is nonzero.
        """
        return len(self.straddling_products(doses))

    def limits_thresholds_configured(self) -> bool:
        """
        Whether any dispensing-floor threshold is configured at all --
        RunTheSolver's n=2 setup checks `Min_ml<>0 Or Min_ml_trace<>0 Or
        Min_mg<>0 Or Min_mg_trace<>0 Or Min_qt<>0` *before* ever turning on
        Limits_On_0/Limits_On_max or recalculating, distinct from
        limits_shortfall_count (which asks "is anything currently short of
        its floor", not "does a floor exist at all"). Every product's own
        floor comes from exactly one of these five settings via
        _minimum_floor, so "none configured" is equivalent to "all five are
        zero" -- checked directly here rather than by scanning products,
        since it doesn't depend on the current vector (issue #62).
        """
        settings = self.settings
        return any(value != 0 for value in (
            settings.minimum_ml, settings.minimum_ml_trace,
            settings.minimum_mg, settings.minimum_mg_trace,
            settings.minimum_quarts))

    # -- stage 7: scoring --------------------------------------------------

    @overload
    def _target(self, nutrient: str,
                key: Literal["min", "weight", "min_weight", "toxic_weight"],
                parameters: dict, default: float = 0.0) -> float: ...

    @overload
    def _target(self, nutrient: str, key: str, parameters: dict,
                default: float | None = None) -> float | None: ...

    def _target(self, nutrient: str, key: str, parameters: dict,
                default: float | None = None) -> float | None:
        """Resolve a target; missing maxima/toxic caps stay None.

        Named parameters override stored targets, including a literal null
        that removes a cap. Weights and lower bounds keep their zero default.
        """
        nullable = key in ("v_max", "toxic")
        if default is None and not nullable:
            default = 0.0
        entry = self.targets.get(nutrient, {}).get(key)
        if not entry or not entry.get("applicable", True):
            return default
        name = entry.get("name")
        if name and name in parameters:
            value = parameters[name]
            if value is None and nullable:
                return default
            if isinstance(value, (int, float)):
                return float(value)
        value = entry.get("value")
        return float(value) if isinstance(value, (int, float)) else default

    def _feed_strength_scale(self, parameters: dict) -> float:
        """
        The scale factor every nutrient's floor multiplies by -- one
        shared factor, N_Abs / N_Min, applied uniformly across every
        nutrient.

        N_Min (100) is the fixed reference standard the whole target table
        is calibrated against; N_Abs is the actual absolute nitrogen target
        a given recipe pins itself to (see _quality's separate absolute
        term). A weaker feed (N_Abs below N_Min, e.g. 60 for a succulent
        recipe) should pull every other nutrient's floor down with it in the
        same proportion, not just nitrogen's -- that is what "changing
        N_Abs moves the whole formulation coherently" (top of this file)
        actually means. N's own floor reduces to N_Abs exactly: its
        baseline *is* N_Min, so N_Min * (N_Abs / N_Min) cancels to N_Abs.
        """
        n_min = parameters.get("N_Min")
        if not n_min:
            return 1.0
        return parameters.get("N_Abs", n_min) / n_min

    def _scaled_minimum(self, nutrient: str, parameters: dict) -> float:
        """The floor before any ceiling clamp: the target's baseline
        times the shared feed-strength scale. Used both by
        _normalized_minimum (after clamping) and by `_conflicts`, which needs
        the pre-clamp value specifically to notice when the clamp actually
        bit."""
        return (self._target(nutrient, "min", parameters)
                * self._feed_strength_scale(parameters))

    def _ceiling(self, nutrient: str, parameters: dict) -> float | None:
        """
        The nutrient-band ceiling actually used, or None if absent.

        Resolve the authoritative target first, including a nullable layer
        override; Na/Cl then scale their maximum by the drainage fraction.
        """
        ceiling = self._target(nutrient, "v_max", parameters)
        drain = parameters.get("Drain")
        form = self.targets.get(nutrient, {}).get("normalized_minimum_form")
        if drain and form == "drain" and ceiling is not None:
            return drain * ceiling
        return ceiling

    def _normalized_minimum(self, nutrient: str, parameters: dict) -> float:
        """
        The floor actually used.

        Three forms appear, and the differences are deliberate rather than
        accidental. Which one a nutrient uses is the target's
        `normalized_minimum_form` tag in data/nutrient_targets.json.

        clamp_scaled -- the default. The scaled floor, capped by the toxicity
            ceiling: you can never be required to supply more of a nutrient
            than is safe. When the cap bites, requirement and safety limit
            are in conflict, which `_conflicts` reports (a result warning,
            not a score term; #182).

        drain -- chloride and sodium. Both are mobile ions that leach with
            every irrigation rather than being held by the medium, so their
            requirement tracks the drainage fraction instead of the global
            feed-strength scale. They are also the two the model tolerates
            rather than wants, which is why they get no ceiling clamp.

        raw -- bicarbonate. It is a pH buffer, not a nutrient, so it does not
            scale with feed strength at all; the amount needed depends on the
            water's own alkalinity and nothing else.

        "scaled" here always means the target's baseline times the shared
        feed-strength scale (_feed_strength_scale) -- computed live, not the
        cached number extraction froze in at whatever recipe happened
        to be loaded when extract.py last ran. That cached
        number is only ever right by coincidence (when this recipe's N_Abs
        happens to match the one extraction was run against); every other
        recipe silently got every nutrient's floor scaled by the wrong
        recipe's feed strength.
        """
        form = (self.targets.get(nutrient, {}).get("normalized_minimum_form")
                or "clamp_scaled")

        if form == "drain":
            return (self._target(nutrient, "min", parameters)
                    * parameters.get("Drain", 1.0))

        if form == "raw":
            return self._target(nutrient, "min", parameters)

        scaled = self._scaled_minimum(nutrient, parameters)
        ceiling = self._ceiling(nutrient, parameters)
        return ceiling if ceiling is not None and scaled > ceiling else scaled

    def _conflicts(self, parameters: dict) -> list[dict]:
        """
        Nutrients whose scaled floor a ceiling has clipped (issue #182).

        Replaces the score's conflict nudge (`nudge.conflict.*`): the
        condition depends only on parameters, never on a dose vector, so as a
        score term it was a flat penalty that steered nothing. Reported on
        `Result.conflicts` instead. Only the `clamp_scaled` form can clip
        (`drain` and `raw` floors are not scaled by feed strength).
        """
        out = []
        for nutrient in self.nutrients:
            form = (self.targets.get(nutrient, {}).get("normalized_minimum_form")
                    or "clamp_scaled")
            if form != "clamp_scaled":
                continue
            scaled = self._scaled_minimum(nutrient, parameters)
            floor = self._normalized_minimum(nutrient, parameters)
            if scaled > floor:
                out.append({"nutrient": nutrient, "scaled_min": scaled,
                            "ceiling": self._ceiling(nutrient, parameters)})
        return out

    def _active_ro(self, proportions: dict) -> "Product | None":
        """The RO base-water product the recipe draws on: the `RO H2O*`
        base water with the largest final proportion (the first listed when
        none is used)."""
        candidates = [p for p in self.products
                      if p.is_base_water and p.name.startswith("RO H2O")]
        if not candidates:
            return None
        return max(candidates, key=lambda p: proportions.get(p.name, 0.0))

    def _dump_point(self, ppm: dict, ppm_high: dict, proportions: dict,
                    parameters: dict) -> dict | None:
        """`reporting.dump_point` for this recipe (issue #182): reservoir
        volumes of RO or half-strength-feed top-off before the root-zone Na
        or Cl maximum. None when the layer set no `Reservoir_Report` or the
        recipe has no RO product."""
        if not parameters.get("Reservoir_Report"):
            return None
        ro = self._active_ro(proportions)
        if ro is None:
            return None
        maxima = {ion: self._target(ion, "v_max", parameters)
                  for ion in reporting.ION_LIMITS}
        return reporting.dump_point(
            ppm, ppm_high, ro.composition, ro.composition_high or ro.composition,
            maxima)

    def _quality(self, totals, low, high, parameters, proportions,
                meh_fe_ppm, terms: list | None = None,
                ec: dict | None = None) -> float:
        """
        The dominant term: nutrient bands plus every ratio constraint.

        The targets are sourced from Purdue, Michigan State and the label
        analyses of Foliage Pro and FloraNova Grow -- calcium, for
        instance, is annotated "MSU: 50% of N, Purdue: 80-140ppm".

        `terms`, if given (M6's opt-in breakdown -- see evaluate()'s
        docstring), gets one ("quality.<...>", value) tuple appended per
        term as it's computed, in the same order it's added to `total` --
        purely additional bookkeeping, `total` itself is built exactly as
        before.
        """
        total = 0.0

        # Two-sided nutrient bands, the bulk of Quality. The
        # low-water total is checked against the floor and the high-water
        # total against the ceiling, so a formulation must be adequate at its
        # weakest and safe at its strongest.
        for nutrient in self.nutrients:
            value = errors.band_error(
                low_total=low.get(nutrient, 0.0),
                high_total=high.get(nutrient, 0.0),
                minimum=self._normalized_minimum(nutrient, parameters),
                maximum=self._ceiling(nutrient, parameters),
                weight=self._target(nutrient, "weight", parameters),
                floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))
            if terms is not None:
                terms.append((f"quality.band.{nutrient}", value))
            total += value

        # Absolute nitrogen target. Nitrogen is a free anchor, so it is
        # pinned directly rather than derived from anything else.
        value = errors.target_error(totals.get("N", 0.0),
                                    parameters.get("N_Abs", 0.0),
                                    parameters.get("N_Abs_W", 0.0))
        if terms is not None:
            terms.append(("quality.target.n_abs", value))
        total += value

        # Predicted EC band (#169): the low-water mix against EC_Min, the
        # high-water mix against EC_Max (null = no floor / no ceiling).
        if ec is not None:
            value = errors.band_error(
                low_total=ec["low"], high_total=ec["high"],
                minimum=parameters.get("EC_Min") or 0.0,
                maximum=parameters.get("EC_Max"),
                weight=parameters.get("EC_W") or 0.0)
            if terms is not None:
                terms.append(("quality.band.EC", value))
            total += value

        total += self._ratio_block_errors(totals, low, high, parameters,
                                          terms=terms)
        total += self._fe_chelate_error(meh_fe_ppm, proportions, parameters,
                                        terms=terms)
        return total

    def _fe_chelate_error(self, meh_fe_ppm, proportions, parameters,
                          terms: list | None = None) -> float:
        """
        Chelated-iron minimum shaping (the "Meh Fe" block).

        Not one of `ratio_blocks`: those are all nutrient:nutrient ratios,
        and this compares a single product's own proportion against a
        threshold, so extract_ratio_blocks never picks it up.

        Every Fe source but the chelate(s) (Product.is_fe_chelate --
        FeNa-EDDHA today) counts as "meh" here -- cheap, but not reliably
        plant-available at the pH this feed runs at. This turns how much
        of the Fe minimum that meh coverage already covers into a
        percentage; that percentage shapes down how large a share of the
        recipe's Fe the chelate itself must still supply -- 100% required
        when nothing else covers any Fe, shrinking as meh coverage grows,
        floored at 50% so the chelate is never shaped out entirely. The
        chelate's actual proportion (summed across every is_fe_chelate
        product, so a future second one adds in rather than replacing
        this) is then penalized for falling below that shaped minimum, or
        above a generous, shared ceiling (FE_CHELATE_MAX_PROPORTION, one
        cap regardless of how many chelates count) -- the same range_error
        shape as every ratio block, just against a minimum that moves with
        the recipe instead of a fixed one.
        """
        min_norm = parameters.get("Fe_Min_Norm", 0.0)
        meh_percent = meh_fe_ppm / min_norm if min_norm else 0.0
        minimum = max(1.0 - meh_percent / 2.0, 0.5)
        actual = sum(proportions.get(p.name, 0.0)
                    for p in self.products if p.is_fe_chelate)
        weight = parameters.get("FeNa_EDDHA_W", 0.0)
        value = errors.range_error(actual, minimum,
                                   FE_CHELATE_MAX_PROPORTION, weight,
                                   floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))
        if terms is not None:
            terms.append(("quality.fe_chelate", value))
        return value

    def _ratio_block_errors(self, totals, low, high, parameters,
                            terms: list | None = None) -> float:
        """
        Every ratio and nutrient band, scored across water aggregations.

        Each block is evaluated under all nine combinations of low, average
        and high water for its numerator and denominator, and the worst is
        the one that counts. A formulation therefore has to hold its ratios
        across the whole range the supply varies over, not merely on paper at
        the average.

        Five wide blocks (Ca:N, K:Ca, Mg:N, K:Mg, Ca:Mg) were already scored
        this way. The remaining ratios were scored on the average alone,
        which meant a mix could pass Fe:Mn on average water and fail it on
        hard water with nothing in the score to show it. They are all
        handled the same way now, and the nine combinations are a superset
        of every hand-picked variant set that existed before, so the
        result is at least as conservative everywhere it differs.

        The ideal term still applies only to the average-over-average case: an
        ideal expresses a preference about the typical mix, not a constraint
        the extremes must also satisfy.

        Weights resolve from the live `parameters` table by name (issue #68)
        -- `block["range_weight"]`/`["ideal_weight"]` are `data/ratio_blocks
        .json`'s cache, frozen at whatever moment `extract.py` last ran, and
        silently go stale the moment a later `data/defaults.json`/override
        edit changes the same-named weight (confirmed live: the five wide
        blocks' `*_Ideal_Ratio_W` had all moved 0.0 -> 0.01 in
        `data/defaults.json` with no matching refresh here, understating
        Quality/Model/Score by a small but real amount in every solve since).
        The cached value is kept only as the fallback for a block with no
        `_name` at all.
        """
        aggregations = {"low": low, "avg": totals, "high": high}
        total = 0.0

        for block in self.ratio_blocks:
            minimum = self._block_bound(block, "min", parameters)
            maximum = self._block_bound(block, "max", parameters)
            ideal = self._block_bound(block, "ideal", parameters)
            range_weight = parameters.get(
                block.get("range_weight_name"), block.get("range_weight")) or 0.0
            ideal_weight = parameters.get(
                block.get("ideal_weight_name"), block.get("ideal_weight")) or 0.0
            target_mode = block.get("ideal_mode") == "target"
            if (not target_mode
                    and (not _is_numeric(minimum) or not _is_numeric(maximum))):
                continue
            if (block.get("skip_if_average_denominator_zero")
                    and not sum(totals.get(k, 0.0) for k in block.get("denominator", ()) )):
                continue

            worst = 0.0
            for variant in block["variants"]:
                actual = self._block_value(block, variant, aggregations)
                if actual is None:
                    continue

                if range_weight and _is_numeric(minimum) and _is_numeric(maximum):
                    worst = max(worst, errors.range_error(
                        actual, minimum, maximum, range_weight,
                        floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR)))

                if (variant.get("carries_ideal") and ideal_weight
                        and _is_numeric(ideal)):
                    value = (errors.target_error(actual, ideal, ideal_weight)
                             if target_mode else errors.ideal_error(
                                 actual, ideal, minimum, maximum, ideal_weight))
                    if terms is not None:
                        terms.append((f"quality.ratio.{block['label']}.ideal",
                                     value))
                    total += value
            prefix = block.get("term_prefix", "ratio")
            if terms is not None and range_weight:
                terms.append((f"quality.{prefix}.{block['label']}.worst", worst))
            total += worst

        return total

    @staticmethod
    def _block_bound(block, key: str, parameters: dict):
        """
        One of a block's three bounds (min/ideal/max), live-resolved.

        Same rule the two weights already follow (issue #68): a bound that
        names a parameter reads it from the live table, and `block[key]` is
        only the fallback for a bound with no name -- a hand-entered constant
        like Ca:N's 0.6, or any block extracted before the name was recorded.

        Every block names its bounds now; HCO3 was the first to need it:
        min/ideal/max are looked up by name (HCO3_Min/HCO3_Ideal/HCO3_Max) so they track
        whatever data/defaults.json (or an override layer) currently says,
        rather than the frozen literal cached in data/ratio_blocks.json.
        Pre-`4544e12` these were raw values divided by HCO3_Capacity so a
        raw batch total could be compared against a residual intent; that
        scheme is gone -- scoring now substitutes chemistry.py's own
        carbonate-equilibrium residual directly, and the thresholds are
        plain residual ppm (15/37/60 as of 2026-09-21). The named lookup
        still matters because the cached ratio_blocks.json numbers go stale
        the moment defaults.json's values change, exactly the way #68's
        weights did.
        """
        name = block.get(f"{key}_name")
        if name:
            value = parameters.get(name)
            if _is_numeric(value):
                return value
        return block.get(key)

    @staticmethod
    def _block_value(block, variant, aggregations):
        """
        The quantity a block constrains, under one aggregation variant.

        A ratio block divides its numerator nutrient by its denominator. A
        nutrient block is a bare concentration, so only the numerator
        aggregation applies to it and the denominator half of the variant is
        ignored -- which makes the nine variants collapse to three distinct
        values, exactly the low/average/high check such a band wants.
        """
        numerator_table = aggregations[variant["numerator_aggregation"]]

        if block["kind"] == "nutrient":
            return numerator_table.get(block["nutrient"], 0.0)

        denominator_table = aggregations[variant["denominator_aggregation"]]
        denominator = block["denominator"]
        numerator = block["numerator"]
        denominator = [denominator] if isinstance(denominator, str) else denominator
        numerator = [numerator] if isinstance(numerator, str) else numerator
        divisor = sum(denominator_table.get(key, 0.0) for key in denominator)
        if not divisor:
            return 0.0
        return sum(numerator_table.get(key, 0.0) for key in numerator) / divisor


    def _shapers_internal(self, proportions, parameters,
                          terms: list | None = None) -> float:
        """
        Push terms: bias the search toward or away from particular
        products without changing what counts as a good result.

        This is where preferences the chemistry does not capture live --
        cost, shelf life, how unpleasant something is to handle.
        """
        total = 0.0
        discourage = bool(parameters.get("Discourage_On", False))
        for product in self.products:
            push = self.push_value(product, parameters)
            if push and (discourage or self.is_bouncing(product, parameters)):
                value = proportions.get(product.name, 0.0) * push
                if terms is not None:
                    terms.append((f"shaper_internal.push.{product.name}", value))
                total += value
        return total

    def _minimize_squeeze(self, proportions: dict, parameters: dict) -> float:
        """
        Minimize_Sqz: the squeeze-sum denominator of the minimize-pressure
        shaper term below. Factored out so this and Formulation.evaluate()'s
        own live parameter refresh (issue #67) share one implementation
        rather than recomputing the same comprehension twice.
        """
        return sum(
            abs((1 - proportions.get(product.name, 0.0) / 2) ** 2)
            for product in self.products
            if self.is_minimized(product, parameters) and product.parameter
            and self.is_enabled(product, parameters))

    def _shapers_external(self, proportions, doses, parameters,
                          terms: list | None = None) -> float:
        """
        Constraint violations kept outside the Model figure.

        Excluded from Model so Model stays a clean measure of nutritional
        quality: these terms are about the mechanics of mixing, and folding
        them in would make two formulations incomparable.
        """
        total = 0.0
        weight = parameters.get("Acid_100_W", 0.0)

        # Both groups are held at 100% of their computed total. The solver
        # picks the split within each; these keep a split from drifting away
        # from a full allocation. The buffer term reads the raw proportions
        # rather than the normalized ones, because normalizing would make the
        # sum unity by construction and the shaper meaningless.
        for kind, flag, source in (
            ("acid", None, proportions),
            ("buffer", "On_Buffers", self._raw_proportions),
        ):
            if flag and not parameters.get(flag):
                continue
            group_sum = sum(source.get(p.name, 0.0) for p in self.products
                            if p.kind == kind and doses.get(p.name, 0.0) != 0)
            if weight:
                # An intentionally empty group (every member's raw dial is 0,
                # read from the unmasked raw dials for both kinds -- the
                # acid group's `proportions` are post-normalization) costs
                # nothing, issue #195. The solver legitimately drops every
                # buffer once nothing rewards HCO3 (#179), and the old
                # constant errors.BIG for that state hid every real Score
                # movement. A 0.0 entry is still recorded so the breakdown's
                # key set doesn't change when a group empties.
                #
                # Otherwise, if nothing in the group is currently active (the
                # dose-masked sum is exactly 0), fall back to the group's
                # plain unmasked raw-proportion sum instead of jumping
                # straight to the fixed big-penalty -- only when that
                # unmasked sum is itself non-positive does the big-penalty
                # fallback (errors.BIG here) apply.
                if all(self._raw_proportions.get(p.name, 0.0) == 0
                       for p in self.products if p.kind == kind):
                    value = 0.0
                else:
                    denom = group_sum if group_sum != 0 else sum(
                        source.get(p.name, 0.0) for p in self.products
                        if p.kind == kind)
                    value = (weight * math.log(1 / denom) ** 2
                            if denom > 0 else errors.BIG)
                if terms is not None:
                    terms.append((f"shaper_external.{kind}_100", value))
                total += value

        # LIMITS' two opposing soft-limit terms. Every straddling product
        # (0 < dose < its dispensing floor, the same set straddling_products/
        # limits_shortfall_count already track) gets two independent
        # power-law penalties: L-Max pulls it up toward the floor (biggest
        # near dose=0, zero at the floor), L-0 pulls it down toward zero
        # (the mirror image) -- the user tunes their weights, and separately
        # their exponents (Limits_W_Max_Power/Limits_W_0_Power, currently 2
        # and 1, i.e. L-Max is quadratic, L-0 linear), independently of each
        # other. Where a straddling dose actually settles is the balance
        # point between the two curves. Limits_W_0 is itself always
        # Limits_W_Max / Limits_W_0_Divisor -- RunTheSolver only ever
        # escalates Limits_W_Max directly (see Driver._limits_step/
        # limits_weight), never Limits_W_0 itself, so it's computed here
        # rather than read as its own parameter: spec.json only ever holds
        # Limits_W_0's frozen extraction-time value (flagged "derived"
        # precisely because nothing recomputes it -- see extract_scalars),
        # which would silently stay 0 through the whole ladder instead of
        # tracking Limits_W_Max. _apply_minimum's own docstring already
        # described this as the soft-mode alternative to hard-limits'
        # zero-cliff; this had never actually been implemented until found
        # 2026-09-02 (issue #27) -- Formulation._shapers_external previously
        # had no such term at all, so escalating Limits_W_Max never touched
        # the objective.
        on_max = bool(parameters.get("Limits_On_Max", False))
        on_0 = bool(parameters.get("Limits_On_0", False))
        if on_max or on_0:
            w_max = parameters.get("Limits_W_Max", 0.0) or 0.0
            divisor = parameters.get("Limits_W_0_Divisor", 0.0) or 100.0
            w_0 = w_max / divisor
            power_max = parameters.get("Limits_W_Max_Power", 0.0) or 0.0
            power_0 = parameters.get("Limits_W_0_Power", 0.0) or 0.0
            ao_sum = aq_sum = 0.0
            for product in self.straddling_products(doses):
                floor = self._minimum_floor(product)
                dose = doses[product.name]
                if on_max:
                    ao_sum += ((floor - dose) / floor) ** power_max
                if on_0:
                    aq_sum += (dose / floor) ** power_0
            limits_max_value = w_max * ao_sum
            limits_0_value = w_0 * aq_sum
            if terms is not None:
                if on_max:
                    terms.append(("shaper_external.limits_max", limits_max_value))
                if on_0:
                    terms.append(("shaper_external.limits_0", limits_0_value))
            # Single addition, exactly as before splitting the two terms out
            # for recording -- w_max*ao_sum + w_0*aq_sum is one expression in
            # the original, and floating addition isn't associative, so this
            # must stay one `total +=` rather than two sequential ones.
            total += limits_max_value + limits_0_value

        count = self.count_active(doses)

        # The minimize pressure: how hard the solver is currently pushing to
        # use fewer products. Raised in steps by the MINIMIZE phase rather
        # than set once, so the search can find out what dropping a product
        # actually costs before committing to it.
        #
        # count_active's own equivalent count, divided by a squeeze sum
        # (the same ABS((1-x/2)^2) shape per candidate, exponent 2) and
        # weighted by Minimize_W -- count DIVIDED BY squeeze. This was
        # inverted here (squeeze/count instead of count/squeeze) until
        # fixed: a real-numbers check showed this was a sign-reversing bug,
        # not just a scale difference -- dropping a genuinely marginal
        # product (Expert Plant Food, LEAFY-100-ACID) should decrease
        # count/squeeze, but the previously-inverted term instead
        # increased, i.e. the port was actively penalizing exactly the
        # kind of easy drop it's supposed to reward. Issue #41.
        minimize_weight = parameters.get("Minimize_W", 0.0)
        if minimize_weight:
            squeeze = self._minimize_squeeze(proportions, parameters)
            value = (count / squeeze if squeeze else 0.0) * minimize_weight
            if terms is not None:
                terms.append(("shaper_external.minimize", value))
            total += value

        # Bounce: penalizes the active-product count against a
        # mode-dependent bound, scaled by Weight*LN(Max/count)^2 once
        # triggered. Driver is the only thing that ever moves
        # Bounce_Mode/Bounce_Max (mirroring a legacy ratchet mechanism,
        # driven from Driver._minimize_react/_minimize_step) and turns
        # Bounce_W on -- 1,000,000 starting at MINIMIZE (not at the BOUNCE
        # phase itself, as an earlier reading of this project assumed).
        # Mode 1 (the default) is a ceiling -- penalizes count exceeding
        # Bounce_Max; Mode 2, set the instant a trial's product set
        # changes, tightens that to strict equality until the next
        # accepted step resets it; Mode 0 is a floor, unused by Driver
        # today but supported for completeness. Without this term nothing
        # stops MINIMIZE's search from wandering to a *higher*
        # active-product count than it has already ratcheted down to --
        # confirmed live 2026-09-02 (N climbing 17->19->20 through
        # PRE-MIN/MINIMIZE with no push back).
        bounce_weight = parameters.get("Bounce_W", 0.0)
        maximum = parameters.get("Bounce_Max")
        mode = parameters.get("Bounce_Mode")
        if bounce_weight and maximum and count > 0:
            triggered = (
                (mode == 2 and count != maximum)
                or (mode == 1 and count > maximum)
                or (mode == 0 and count < maximum)
            )
            if triggered:
                try:
                    value = bounce_weight * math.log(maximum / count) ** 2
                except ValueError:
                    pass  # IFERROR(...,0): a non-positive ratio contributes nothing
                else:
                    if terms is not None:
                        terms.append(("shaper_external.bounce", value))
                    total += value

        return total

    # -- batched evaluation (issue #21) -------------------------------------
    #
    # evaluate_batch() and everything below it are additive: evaluate()
    # above is completely unchanged, and nothing here is called from it.
    # Same five-stage structure, same fixed-point loop over the rate/total
    # coupling as evaluate() -- but every product/nutrient/ratio-block loop
    # below runs ONCE across a whole population (N individuals) instead of
    # once per individual, with each iteration's leaf values now (N,) numpy
    # arrays instead of Python floats. See docs/issues/
    # 21-evaluate-vectorization-candidate.md and CLAUDE.md's issue #21.
    #
    # A recurring theme below, worth stating once: most of the branching in
    # evaluate()'s call graph is on a STATIC per-nutrient/per-product tag
    # (normalized_minimum_form, a product's kind/is_water/anchor["kind"],
    # a weight parameter name) that's identical for every individual in a
    # population -- those branches stay ordinary Python `if`/dispatch,
    # evaluated once per call, exactly like evaluate()'s own loops. Only a
    # genuinely per-individual condition (an anchor's conditional-case
    # match, a straddling-floor check, a zero-total guard) becomes an
    # np.where/boolean-mask. Confirmed empirically for every branch below
    # via the fuzz-equivalence harness (test_evaluate_batch.py), not just
    # by inspection.
    #
    # Also recurring: several scalar `if <divisor>:` guards exist purely to
    # avoid a crash (ZeroDivisionError/math domain error) on a value that
    # would otherwise make the *whole* per-vector evaluate() call fail --
    # in batch, that same value is (N,) and only SOME rows may be zero, so
    # the guard becomes "substitute a safe placeholder before dividing/
    # logging, then np.where the real branch back in for the rows where it
    # applies" (see errors_batch.py's module docstring for why substituting
    # inputs, not zeroing outputs, is the only safe way to do this).

    def _broadcast(self, value, n: int) -> np.ndarray:
        """
        Force a per-individual quantity to a genuine (n,) array.

        Several helpers below can legitimately produce a population-
        invariant result (e.g. a nutrient target sourced from a plain
        stored number, never touched by the ratio chain) -- broadcasting
        it explicitly here, rather than leaving it a 0-d array/bare float,
        keeps every downstream comparison/np.where shape-unambiguous. A
        small constant-factor cost, paid once per call site, for a much
        smaller chance of a silent shape bug.
        """
        array = np.asarray(value, dtype=float)
        if array.shape == (n,):
            return array
        return np.broadcast_to(array, (n,)).copy()

    def parameters_batch(self, n: int, totals: dict | None = None,
                         aggregates: dict | None = None,
                         hco3_base_demand: float | np.ndarray | None = 0.0
                         ) -> dict:
        """Batched sibling of parameters()."""
        resolved = self.parameter_set.resolve_batch(
            totals or {nutrient: np.zeros(n) for nutrient in self.nutrients},
            aggregates or {},
            base=self._live_baseline(self._broadcast(
                0.0 if hco3_base_demand is None else hco3_base_demand, n)),
        )
        for nutrient, target in self.targets.items():
            name = target.get("min_norm", {}).get("name")
            if name:
                resolved[name] = self._normalized_minimum_batch(
                    nutrient, resolved, n)
        self.parameter_set.resolve_weight_rules_batch(
            resolved,
            totals or {nutrient: np.zeros(n) for nutrient in self.nutrients},
            aggregates or {})
        return resolved

    def evaluate_batch(self, vectors) -> "BatchResult":
        """
        Batched sibling of evaluate(): scores a whole population at once.

        `vectors` is (N, n_var) -- N individuals, each the same length/
        order as evaluate()'s own `vector` (Formulation.free_products()).
        Returns a BatchResult: a dataclass of (N,)-shaped arrays mirroring
        Result's fields, not a list of N Result objects -- materializing
        per-individual dicts/objects would reintroduce exactly the
        per-individual Python overhead this exists to eliminate.

        Convergence: like evaluate(), breaks once new_rates is within
        TOLERANCE of the previous pass -- but here that requires EVERY
        individual's every rate to have converged simultaneously, so the
        batch runs as many passes as its slowest-converging individual
        needs. Extra passes for an already-converged row are harmless: once
        a row's rates stop changing, parameters()/doses for that row don't
        change either, so re-running the loop body for it again is an
        idempotent no-op, not a source of drift.
        """
        vectors = np.asarray(vectors, dtype=float)
        n = vectors.shape[0]
        parameters = self.parameters_batch(n)
        proportions, raw_proportions = self._proportions_batch(
            vectors, parameters, n)

        rates: dict[str, np.ndarray] = {}
        totals = {nutrient: np.zeros(n) for nutrient in self.nutrients}
        low = {nutrient: np.zeros(n) for nutrient in self.nutrients}
        high = {nutrient: np.zeros(n) for nutrient in self.nutrients}
        doses: dict[str, np.ndarray] = {}
        meh_fe_ppm = np.zeros(n)
        dilution = np.ones(n)
        ionic_strength = np.zeros(n)
        hco3_residual = {key: np.zeros(n) for key in ("low", "avg", "high")}
        proton_total = np.zeros(n)
        demand = np.zeros(n)

        for pass_number in range(self.MAXIMUM_PASSES):
            if pass_number > 0:
                parameters = self.parameters_batch(
                    n, totals, {"low": low, "high": high},
                    hco3_base_demand=self._hco3_base_demand_batch)
            new_rates = self._rates_batch(parameters, totals, n)
            if rates and all(
                np.all(np.abs(new_rates[name]
                             - rates.get(name, np.zeros(n))) <= self.TOLERANCE)
                for name in new_rates
            ):
                break
            rates = new_rates
            (doses, totals, low, high, meh_fe_ppm, dilution,
             ionic_strength, hco3_residual, proton_total, demand) = self._dose_batch(
                 proportions, rates, parameters, totals, n)

        parameters = self.parameters_batch(
            n, totals, {"low": low, "high": high},
            hco3_base_demand=self._hco3_base_demand_batch)

        ec = self.pH_block_batch.conductance
        raw_hco3 = {"low": low.get("HCO3", np.zeros(n)),
                    "avg": totals.get("HCO3", np.zeros(n)),
                    "high": high.get("HCO3", np.zeros(n))}
        scored_totals = dict(totals, HCO3=hco3_residual["avg"])
        scored_low = dict(low, HCO3=hco3_residual["low"])
        scored_high = dict(high, HCO3=hco3_residual["high"])

        return BatchResult(
            doses=doses,
            ppm=scored_totals,
            ppm_low=scored_low,
            ppm_high=scored_high,
            rates=rates,
            parameters=parameters,
            quality=self._quality_batch(scored_totals, scored_low, scored_high,
                                        parameters,
                                        proportions, meh_fe_ppm, n, ec=ec),
            nudges=self._nudges_batch(scored_totals, scored_low, scored_high,
                                      parameters,
                                      dilution, n),
            shapers_internal=self._shapers_internal_batch(
                proportions, parameters, n),
            shapers_external=self._shapers_external_batch(
                proportions, doses, parameters, raw_proportions, n),
            ionic_strength=ionic_strength,
            ec=dict(ec),
            activity_model_in_range=chemistry.activity_model_in_range(
                ionic_strength),
            proportions=dict(proportions),
            hco3_raw=raw_hco3,
            hco3_residual=hco3_residual,
            proton_total=proton_total,
            demand=demand,
        )

    # -- batched stage 2: proportions ---------------------------------------

    def _static_remainder_shares_batch(self, raw: dict[str, np.ndarray],
                                       members: list, parameters: dict,
                                       target, n: int) -> dict[str, np.ndarray]:
        """
        Numpy sibling of _static_remainder_shares -- same rule (issues
        #48/#49/#50), vectorized over a batch of n individuals. is_enabled/
        is_static are per-recipe flags, not batch-varying (see
        _proportions_batch's own docstring), so the static/free grouping
        itself is scalar; only the raw values (and the derived
        totals/scale/remainder) are arrays. `target` may be a plain scalar
        (broadcast here) or an already-batched array.
        """
        statics = [p for p in members if self.is_enabled(p, parameters)
                  and self.is_static(p, parameters)]
        frees = [p for p in members if self.is_enabled(p, parameters)
                and not self.is_static(p, parameters)]
        target = self._broadcast(target, n)
        static_total = sum((raw[p.name] for p in statics), np.zeros(n))
        free_total = sum((raw[p.name] for p in frees), np.zeros(n))
        nonzero_static = static_total != 0
        nonzero_free = free_total != 0
        safe_static_total = np.where(nonzero_static, static_total, 1.0)
        safe_free_total = np.where(nonzero_free, free_total, 1.0)
        scale = np.where(
            nonzero_static,
            np.where(nonzero_free,
                    np.minimum(1.0, target / safe_static_total),
                    target / safe_static_total),
            0.0)
        remainder = target - static_total * scale
        out = {}
        for product in members:
            if product in statics:
                out[product.name] = raw[product.name] * scale
            elif product in frees:
                out[product.name] = np.where(
                    nonzero_free,
                    remainder * raw[product.name] / safe_free_total, 0.0)
            else:
                out[product.name] = np.zeros(n)
        return out

    def _proportions_batch(self, vectors: np.ndarray, parameters: dict,
                           n: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Batched sibling of _proportions(). Returns (normalized, raw) --
        unlike the scalar version, which stashes `raw` on `self.
        _raw_proportions` as a side effect (read later by
        _shapers_external), the batch path returns it explicitly instead of
        writing instance state: this method can run interleaved with
        ordinary evaluate() calls on the same Formulation (e.g. once
        solver.py's Phase 2 wiring lands, ConvergenceMonitor's scalar
        evaluate() and the batched objective both run against one Driver's
        Formulation within the same search), and instance-attribute
        mutation would let one clobber the other's state.
        """
        free = self.free_products(parameters)
        raw = {p.name: vectors[:, i] for i, p in enumerate(free)}
        for product in self.products:
            if product.name in raw:
                continue
            if product.parameter:
                value = parameters.get(product.parameter, 0.0)
                raw[product.name] = self._broadcast(value, n)
            else:
                raw[product.name] = np.zeros(n)

        out = dict(raw)

        buffers = [p for p in self.products if p.kind == "buffer"]
        # Issue #140: same raw-vs-frozen swap as the scalar _proportions.
        out.update(self._static_remainder_shares_batch(
            raw, buffers, parameters,
            raw.get(self._buffer_total_product.name,
                   parameters.get("P_Buffer_Total", 0.0)), n))

        acids = [p for p in self.products if p.kind == "acid"]
        out.update(self._static_remainder_shares_batch(
            raw, acids, parameters, 1.0, n))

        # Static/free split -- see _proportions' docstring (issues #48/#49).
        base_waters = [p for p in self.products if p.is_base_water]
        out.update(self._static_remainder_shares_batch(
            raw, base_waters, parameters, 1.0, n))

        return out, raw

    # -- batched stage 3: rates ----------------------------------------------

    def _rates_batch(self, parameters: dict, totals: dict[str, np.ndarray],
                     n: int) -> dict[str, np.ndarray]:
        """Batched sibling of _rates()."""
        result = {}
        for product in self.products:
            if product.rate_mode == "computed":
                value = expressions.evaluate_batch(
                    product.rate_expression, parameters, totals)
            else:
                value = float(product.rate_value or 0.0)
            result[product.name] = self._broadcast(value, n)
        return result

    # -- batched stages 4-6: doses, totals, chemistry ------------------------

    def _batch_volumes(self, extra_quarts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        (total_gallons, dilution) as (N,) arrays -- the batched analogue of
        MixSettings.total_gallons/dilution.

        The scalar path mutates self.settings.extra_quarts as a side
        effect, then reads settings.total_gallons/dilution (properties
        derived from it) elsewhere in the same call. settings is one
        shared, instance-level MixSettings -- it cannot hold a population
        of extra_quarts values at once, so the batch path never mutates it
        and instead threads total_gallons/dilution through explicitly as
        local arrays, computed functionally from a local `extra_quarts`.
        """
        settings = self.settings
        total_gallons = (extra_quarts + settings.quarts) / 4.0
        nonzero = total_gallons != 0
        safe_total = np.where(nonzero, total_gallons, 1.0)
        dilution = np.where(nonzero, settings.gallons / safe_total, 1.0)
        return total_gallons, dilution

    def _dose_batch(self, proportions, rates, parameters, previous_totals,
                    n: int):
        """Batched sibling of _dose(). Returns (doses, totals, low, high,
        meh_fe_ppm, dilution, ionic_strength, hco3_residual, proton_total,
        demand) -- `dilution` is returned explicitly (see
        _batch_volumes) since _nudges_batch needs the same per-individual
        value _add_water_batch/_add_acids_batch just used."""
        settings = self.settings

        extra_quarts = np.zeros(n)
        for product in self.products:
            if not product.is_supplemental_water:
                continue
            if not self.is_enabled(product, parameters):
                continue
            extra_quarts = extra_quarts + (
                proportions.get(product.name, np.zeros(n)) * settings.quarts)
        total_gallons, dilution = self._batch_volumes(extra_quarts)

        doses: dict[str, np.ndarray] = {}
        totals = {nutrient: np.zeros(n) for nutrient in self.nutrients}
        low = {nutrient: np.zeros(n) for nutrient in self.nutrients}
        high = {nutrient: np.zeros(n) for nutrient in self.nutrients}

        final_litres = total_gallons * GALLONS_TO_LITRES
        pH_block = chemistry.PHBlockBatch(
            final_litres, settings.pH, n,
            co2_exchange_fraction=float(parameters.get(CO2_EXCHANGE_FRACTION, 0.0)))
        self._pH_block_batch = pH_block
        acids: list[Product] = []
        chelate_fe_ppm = np.zeros(n)

        for product in self.products:
            proportion = proportions.get(product.name, np.zeros(n))

            if product.kind == "acid":
                acids.append(product)
                doses[product.name] = np.zeros(n)
                continue

            # Scalar parity (issue #140): the P_Buffer_Total pseudo-product
            # is never dispensed -- no dose entry at all.
            if product.kind == "buffer_total":
                continue

            if not self.is_enabled(product, parameters):
                doses[product.name] = np.zeros(n)
                continue

            if product.is_water:
                self._add_water_batch(product, proportion, doses, totals,
                                      low, high, pH_block, parameters,
                                      dilution, n)
            else:
                fe_before = totals.get("Fe", np.zeros(n))
                self._add_dosed_batch(product, proportion, rates, parameters,
                                      previous_totals, doses, totals, low,
                                      high, pH_block, total_gallons, n)
                if product.is_fe_chelate:
                    chelate_fe_ppm = chelate_fe_ppm + (
                        totals.get("Fe", np.zeros(n)) - fe_before)

        pH_block.add_pair_ions(**self._pair_ion_moles(totals, pH_block.volume_l))
        self._hco3_base_demand_batch = np.asarray(self._ppm_hco3(
            pH_block.salt_free_base_deficit, pH_block.volume_l), dtype=float)
        proton_total = self._add_acids_batch(
            acids, proportions, parameters, pH_block, doses, totals, low,
            high, dilution, n)

        for oxide, element, factor in (("P2O5", "P", P2O5_TO_P),
                                       ("K2O", "K", K2O_TO_K)):
            for table in (totals, low, high):
                table[oxide] = table.get(element, np.zeros(n)) / factor

        meh_fe_ppm = totals.get("Fe", np.zeros(n)) - chelate_fe_ppm

        return (doses, totals, low, high, meh_fe_ppm, dilution,
                pH_block.ionic_strength, pH_block.hco3_residual,
                proton_total, np.maximum(proton_total, 0.0))

    def _add_water_batch(self, product, proportion, doses, totals, low,
                         high, pH_block, parameters, dilution,
                         n: int) -> None:
        quarts_static = self.settings.quarts
        quarts = proportion * quarts_static
        doses[product.name] = quarts
        share = quarts / quarts_static if quarts_static else np.zeros(n)

        low_composition = product.composition_low or product.composition
        high_composition = product.composition_high or product.composition

        for nutrient in totals:
            average = product.composition.get(nutrient, 0.0)
            if (nutrient == "HCO3" and product.is_supplemental_water
                    and not parameters.get(
                        BUFFER_INCLUDE_SUPPLEMENTARY_WATER, False)):
                # Issue #108, matching _add_water's scalar sibling above.
                continue
            # Nitrate ion -> nitrate-N, matching _add_water (issue #187).
            basis = (chemistry.NITRATE_N_PER_NITRATE_ION
                     if nutrient == "NO3" else 1.0)
            totals[nutrient] = totals[nutrient] + average * share * dilution * basis
            low[nutrient] = low[nutrient] + (
                low_composition.get(nutrient, average) * share * dilution * basis)
            high[nutrient] = high[nutrient] + (
                high_composition.get(nutrient, average) * share * dilution * basis)

        source_hco3_ppm = product.composition.get("HCO3", 0.0)
        include_in_acid = (product.is_base_water
                           or bool(parameters.get(
                               ACID_INCLUDE_SUPPLEMENTARY_WATER, False)))
        include_in_buffer = (product.is_base_water or bool(parameters.get(
            BUFFER_INCLUDE_SUPPLEMENTARY_WATER, False)))
        if pH_block is not None and "HCO3" in totals:
            # Multi-ion ionic strength, matching _add_water (issue #84).
            if include_in_acid:
                pH_block.add_ionic(
                    chemistry.water_ionic_contribution(
                        product.composition, share * dilution),
                    species=chemistry.water_species_inventory(
                        product.composition, share * dilution),
                    endpoint_species={
                        "low": chemistry.water_species_inventory(
                            low_composition, share * dilution),
                        "high": chemistry.water_species_inventory(
                            high_composition, share * dilution)})
            analyses = {
                "low": low_composition,
                "avg": product.composition,
                "high": high_composition,
            }
            pH_block.add_water_carbon(
                hco3_ppm={key: table.get("HCO3", source_hco3_ppm)
                          for key, table in analyses.items()},
                delivered_litres=share * self.settings.litres,
                carbonate=product.carbonate,
                source_strength={
                    key: chemistry.ionic_strength(
                        chemistry.water_ionic_contribution(table, 1.0))
                    for key, table in analyses.items()
                },
                include_in_acid=include_in_acid,
                include_in_buffer=include_in_buffer,
            )

    def _add_dosed_batch(self, product, proportion, rates, parameters,
                         previous_totals, doses, totals, low, high, pH_block,
                         total_gallons, n: int) -> None:
        # `or 1.0`: unchanged historical treatment for every liquid without
        # a sourced density -- see Product.density_g_ml. Issue #153.
        factor = (ML_PER_GALLON_TO_PPM * (product.density_g_ml or 1.0)
                  if product.is_liquid else MG_PER_GALLON_TO_PPM)
        rate = rates.get(product.name, np.zeros(n))
        anchor = self._anchor_fraction_batch(product, rate, parameters,
                                             previous_totals, n)

        # scalar: `if not anchor: doses[name] = 0.0; return`. anchor is
        # population-varying for a conditional-kind anchor (which case
        # matches depends on this row's own `rate`), so "not anchor"
        # becomes a per-row mask -- everything below naturally degrades to
        # 0 for a masked-out row (reference is forced to 0 there), matching
        # the scalar early return without a separate branch.
        nonzero_anchor = anchor != 0
        safe_anchor = np.where(nonzero_anchor, anchor, 1.0)
        reference = np.where(nonzero_anchor, rate / (factor * safe_anchor), 0.0)

        quantity = reference * proportion * total_gallons / (product.purity or 1.0)
        doses[product.name] = self._apply_minimum_batch(product, quantity, n)
        # Scalar parity: a dose the dispensing floor zeroed supplies no
        # nutrient (`floored` in _add_dosed).
        supplied_mask = (doses[product.name] != 0) | (quantity <= 0)
        reference = reference * supplied_mask

        # Active mass for the species-moles paths -- see _add_dosed (#186).
        active_mass = doses[product.name] * (product.purity or 1.0)
        if product.blend_titration:
            pH_block.add_blend_titration(
                doses[product.name], product.blend_titration, product.unit)
            # Blend label ions, matching _add_dosed (#204).
            if product.blend_ionic_per_unit:
                pH_block.add_ionic(
                    chemistry.molarity(
                        doses[product.name] * product.blend_ionic_per_unit,
                        pH_block.volume_l),
                    species=ions.scaled(
                        product.blend_ion_species,
                        chemistry.molarity(doses[product.name],
                                           pH_block.volume_l)))
        elif product.chemistry.get("carbonate"):
            pH_block.add_carbonate_salt(active_mass, product.chemistry)
        else:
            pH_block.add(active_mass, product.chemistry)

        low_composition = product.composition_low or product.composition
        high_composition = product.composition_high or product.composition
        for nutrient in totals:
            fraction = product.composition.get(nutrient, 0.0)
            low_fraction = low_composition.get(nutrient, fraction)
            high_fraction = max(
                high_composition.get(nutrient, fraction),
                product.impurity_band_high.get(nutrient, 0.0)
                / (product.purity or 1.0))   # #216: mg/kg as dosed
            contribution = reference * factor * fraction * proportion
            totals[nutrient] = totals[nutrient] + contribution
            low[nutrient] = low[nutrient] + (
                reference * factor * low_fraction * proportion)
            high[nutrient] = high[nutrient] + (
                reference * factor * high_fraction * proportion)

    def _add_acids_batch(self, acids, proportions, parameters, pH_block,
                         doses, totals, low, high, dilution,
                         n: int) -> np.ndarray:
        """Size and add the acids. Returns the block's final signed proton
        total (with the acid ions in), so _dose_batch need not recompute it."""
        # The acids' own ions in one extra pass, matching _add_acids (#204),
        # with their sulfate and phosphate for the ion pairs (#205).
        # Sizing reads the final-state strength and pairs; the as-added ions
        # use the as-added strength (see _add_acids, #207).
        demand = pH_block.demand
        strength = pH_block.ionic_strength_as_added
        sizing_strength = pH_block.ionic_strength
        pairs = pH_block.ion_pairs
        acid_ions = np.zeros(n)
        acid_species: dict = {}
        acid_pair_ions: dict = {}
        for product in acids:
            if not self.is_enabled(product, parameters) or not product.acid_stock:
                continue
            proportion = proportions.get(product.name, np.zeros(n))
            stock = derive_acid_stock(product.acid_stock)
            dose = self._apply_minimum_batch(
                product, chemistry.acid_required_moles_batch(
                    demand, product.chemistry, self.settings.pH,
                    sizing_strength, pairs)
                * proportion / stock.molarity * 1000.0, n)
            moles = dose * stock.molarity / 1000.0
            acid_ions = acid_ions + chemistry.molarity(
                moles * chemistry.acid_ionic_per_mole(
                    self.settings.pH, strength, product.chemistry),
                pH_block.volume_l)
            ions.merge_into(acid_species, chemistry.acid_species_per_mole(
                self.settings.pH, strength, product.chemistry),
                chemistry.molarity(moles, pH_block.volume_l))
            for argument, value in self._acid_pair_ions(stock, moles).items():
                acid_pair_ions[argument] = acid_pair_ions.get(argument, 0.0) + value
        pH_block.add_ionic(acid_ions, species=acid_species)
        if acid_pair_ions:
            pH_block.add_pair_ions(**acid_pair_ions)

        proton_total = pH_block.proton_total
        pairs = pH_block.ion_pairs
        demand = np.maximum(proton_total, 0.0)
        for product in acids:
            # is_enabled reads an On_* flag, which (confirmed: no override
            # layer ever expression/weight_rule-derives an On_* name) is
            # always population-invariant -- a genuine per-product,
            # once-per-call skip, unlike `proportion == 0` below.
            if not self.is_enabled(product, parameters):
                continue
            proportion = proportions.get(product.name, np.zeros(n))
            if not product.acid_stock:
                continue

            stock = derive_acid_stock(product.acid_stock)
            allocated_moles = (chemistry.acid_required_moles_batch(
                demand, product.chemistry, self.settings.pH,
                pH_block.ionic_strength, pairs) * proportion)
            doses[product.name] = self._apply_minimum_batch(
                product, allocated_moles / stock.molarity * 1000.0, n)
            allocated_moles = doses[product.name] * stock.molarity / 1000.0
            # final_litres is total_gallons * conversion; `dilution`
            # alone is not enough to conserve moles in a batch vector.
            final_litres = (self.settings.gallons * GALLONS_TO_LITRES
                            / np.where(dilution != 0, dilution, 1.0))
            for element, mass_per_mole in stock.element_mass_per_mole.items():
                if element not in totals:
                    continue
                contribution = (allocated_moles * mass_per_mole * 1000.0
                                / final_litres)
                totals[element] = totals[element] + contribution
                low[element] = low[element] + contribution
                high[element] = high[element] + contribution
            # #216: an unlabelled Zn / Mo impurity widens the high end only.
            for element, ppm in self._acid_impurity_ppm(
                    product, doses[product.name], final_litres).items():
                if element in high:
                    high[element] = high[element] + ppm
        return proton_total

    def _anchor_fraction_batch(self, product: Product, rate: np.ndarray,
                               parameters: dict, totals: dict,
                               n: int) -> np.ndarray:
        """
        Batched sibling of _anchor_fraction().

        The one genuinely tricky spot in this whole rewrite: a
        "conditional" anchor's case selection depends on `rate`, which is
        now (N,) -- different individuals can match different cases (or
        none). `resolved` tracks, per row, whether an earlier case in
        iteration order already matched, so a later case can never
        overwrite an earlier one -- replicating the scalar `for case: ...
        break`'s first-match-wins semantics per individual, not
        "whichever case's np.where runs last wins".
        """
        anchor = product.anchor
        if not anchor:
            return np.zeros(n)

        if anchor["kind"] == "fixed":
            fraction = self._broadcast(
                product.composition.get(anchor["nutrient"], 0.0), n)
        elif anchor["kind"] == "conditional":
            fraction = np.zeros(n)
            resolved = np.zeros(n, dtype=bool)
            rate = np.asarray(rate, dtype=float)
            for case in anchor["cases"]:
                if not case.get("when"):
                    continue
                candidate = expressions.evaluate_batch(
                    case["when"], parameters, totals)
                candidate = self._broadcast(candidate, n)
                matched = (~resolved) & (
                    np.abs(candidate - rate) <= 1e-12 * np.maximum(1.0, np.abs(rate)))
                case_fraction = product.composition.get(case["nutrient"], 0.0)
                fraction = np.where(matched, case_fraction, fraction)
                resolved = resolved | matched
        else:
            return np.zeros(n)

        return fraction

    def _apply_minimum_batch(self, product: Product, quantity: np.ndarray,
                             n: int) -> np.ndarray:
        """Batched sibling of _apply_minimum(). hard_limits is a
        MixSettings attribute, never population-varying -- the outer guard
        stays a Python-level early return for the whole batch."""
        if not self.settings.hard_limits:
            return quantity
        floor = self._minimum_floor(product)
        return np.where(quantity <= 0, quantity,
                        np.where(quantity < floor, 0.0, quantity))

    # -- batched stage 7: scoring --------------------------------------------

    def _target_batch(self, nutrient: str, key: str, parameters: dict,
                      n: int, default: float | None = None) -> np.ndarray:
        """Resolve targets like _target; numeric NaN marks absent caps.

        NaN is confined to nullable target arrays, never totals or scores.
        This permits mixed missing/zero/positive lanes without object arrays.
        """
        if default is None:
            default = np.nan if key in ("v_max", "toxic") else 0.0
        entry = self.targets.get(nutrient, {}).get(key)
        if not entry or not entry.get("applicable", True):
            return np.full(n, default)
        name = entry.get("name")
        if name and name in parameters:
            value = parameters[name]
            if value is None and key in ("v_max", "toxic"):
                return np.full(n, default)
            if isinstance(value, np.ndarray):
                return self._broadcast(value, n)
            if isinstance(value, (int, float)):
                return np.full(n, float(value))
        value = entry.get("value")
        return np.full(n, float(value) if isinstance(value, (int, float)) else default)

    def _feed_strength_scale_batch(self, parameters: dict, n: int) -> np.ndarray:
        """Batched sibling of _feed_strength_scale()."""
        n_min = np.asarray(parameters.get("N_Min", 0.0), dtype=float)
        n_abs = np.asarray(parameters.get("N_Abs", n_min), dtype=float)
        nonzero = n_min != 0
        safe_n_min = np.where(nonzero, n_min, 1.0)
        value = np.where(nonzero, n_abs / safe_n_min, 1.0)
        return self._broadcast(value, n)

    def _scaled_minimum_batch(self, nutrient: str, parameters: dict,
                              n: int) -> np.ndarray:
        """Batched sibling of _scaled_minimum()."""
        return (self._target_batch(nutrient, "min", parameters, n)
                * self._feed_strength_scale_batch(parameters, n))

    def _ceiling_batch(self, nutrient: str, parameters: dict,
                       n: int) -> np.ndarray:
        """Batched _ceiling; missing caps stay NaN through drain scaling.

        Drain and the normalization form are population-invariant; nullable
        maxima can vary by lane, so resolve them before scaling.
        """
        ceiling = self._target_batch(nutrient, "v_max", parameters, n)
        drain = parameters.get("Drain")
        form = self.targets.get(nutrient, {}).get("normalized_minimum_form")
        if drain and form == "drain":
            return self._broadcast(drain, n) * ceiling
        return ceiling

    def _normalized_minimum_batch(self, nutrient: str, parameters: dict,
                                  n: int) -> np.ndarray:
        """Batched sibling of _normalized_minimum(). `normalized_minimum_
        form` is a static per-nutrient tag from nutrient_targets.json -- the
        three-way dispatch stays ordinary Python, run once per nutrient; only the
        ceiling clamp's comparison is genuinely per-individual."""
        form = (self.targets.get(nutrient, {}).get("normalized_minimum_form")
               or "clamp_scaled")

        if form == "drain":
            return (self._target_batch(nutrient, "min", parameters, n)
                    * self._broadcast(parameters.get("Drain", 1.0), n))

        if form == "raw":
            return self._target_batch(nutrient, "min", parameters, n)

        scaled = self._scaled_minimum_batch(nutrient, parameters, n)
        ceiling = self._ceiling_batch(nutrient, parameters, n)
        present_ceiling = ~np.isnan(ceiling)
        return np.where(present_ceiling & (scaled > ceiling), ceiling, scaled)

    def _quality_batch(self, totals, low, high, parameters, proportions,
                       meh_fe_ppm, n: int, ec: dict | None = None
                       ) -> np.ndarray:
        """Batched sibling of _quality()."""
        total = np.zeros(n)

        for nutrient in self.nutrients:
            total = total + errors_batch.band_error(
                low_total=low.get(nutrient, np.zeros(n)),
                high_total=high.get(nutrient, np.zeros(n)),
                minimum=self._normalized_minimum_batch(nutrient, parameters, n),
                maximum=self._ceiling_batch(nutrient, parameters, n),
                weight=self._target_batch(nutrient, "weight", parameters, n),
                floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))

        total = total + errors_batch.target_error(
            totals.get("N", np.zeros(n)),
            self._broadcast(parameters.get("N_Abs", 0.0), n),
            self._broadcast(parameters.get("N_Abs_W", 0.0), n))

        if ec is not None:
            ec_min = parameters.get("EC_Min")
            ec_max = parameters.get("EC_Max")
            total = total + errors_batch.band_error(
                low_total=ec["low"], high_total=ec["high"],
                minimum=self._broadcast(0.0 if ec_min is None else ec_min, n),
                maximum=self._broadcast(np.nan if ec_max is None else ec_max,
                                        n),
                weight=self._broadcast(parameters.get("EC_W") or 0.0, n))

        total = total + self._ratio_block_errors_batch(
            totals, low, high, parameters, n)
        total = total + self._fe_chelate_error_batch(
            meh_fe_ppm, proportions, parameters, n)
        return total

    def _fe_chelate_error_batch(self, meh_fe_ppm, proportions, parameters,
                                n: int) -> np.ndarray:
        """Batched sibling of _fe_chelate_error()."""
        min_norm = self._broadcast(parameters.get("Fe_Min_Norm", 0.0), n)
        nonzero = min_norm != 0
        safe_min_norm = np.where(nonzero, min_norm, 1.0)
        meh_percent = np.where(nonzero, meh_fe_ppm / safe_min_norm, 0.0)
        minimum = np.maximum(1.0 - meh_percent / 2.0, 0.5)
        actual = np.zeros(n)
        for p in self.products:
            if p.is_fe_chelate:
                actual = actual + proportions.get(p.name, np.zeros(n))
        weight = self._broadcast(parameters.get("FeNa_EDDHA_W", 0.0), n)
        return errors_batch.range_error(
            actual, minimum, FE_CHELATE_MAX_PROPORTION, weight,
            floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))

    def _ratio_block_errors_batch(self, totals, low, high, parameters,
                                  n: int) -> np.ndarray:
        """Batched sibling of _ratio_block_errors() -- see its docstring
        for why weights resolve from `parameters` rather than the block's
        own cached value (issue #68)."""
        aggregations = {"low": low, "avg": totals, "high": high}
        total = np.zeros(n)

        for block in self.ratio_blocks:
            minimum = self._block_bound(block, "min", parameters)
            maximum = self._block_bound(block, "max", parameters)
            ideal = self._block_bound(block, "ideal", parameters)
            range_weight = parameters.get(
                block.get("range_weight_name"), block.get("range_weight")) or 0.0
            ideal_weight = parameters.get(
                block.get("ideal_weight_name"), block.get("ideal_weight")) or 0.0
            target_mode = block.get("ideal_mode") == "target"
            if (not target_mode
                    and (not _is_numeric(minimum) or not _is_numeric(maximum))):
                continue
            # Scalar parity: the skip gates each individual, not the whole
            # population -- a row with a zero average denominator scores 0
            # for this block while its neighbours are still scored.
            gate = None
            if block.get("skip_if_average_denominator_zero"):
                denominator = block.get("denominator", ())
                denominator = [denominator] if isinstance(denominator, str) else denominator
                gate = sum((totals.get(k, np.zeros(n)) for k in denominator),
                           np.zeros(n)) != 0

            block_total = np.zeros(n)
            worst = np.zeros(n)
            for variant in block["variants"]:
                actual = self._block_value_batch(block, variant, aggregations, n)
                if actual is None:
                    continue

                if range_weight and _is_numeric(minimum) and _is_numeric(maximum):
                    worst = np.maximum(worst, errors_batch.range_error(
                        actual, minimum, maximum, range_weight,
                        floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR)))

                if (variant.get("carries_ideal") and ideal_weight
                        and _is_numeric(ideal)):
                    block_total = block_total + (
                        errors_batch.target_error(actual, ideal, ideal_weight)
                        if target_mode else errors_batch.ideal_error(
                            actual, ideal, minimum, maximum, ideal_weight))
            block_total = block_total + worst
            total = total + (block_total if gate is None
                             else np.where(gate, block_total, 0.0))

        return total

    @staticmethod
    def _block_value_batch(block, variant, aggregations, n: int):
        """Batched sibling of _block_value()."""
        numerator_table = aggregations[variant["numerator_aggregation"]]

        if block["kind"] == "nutrient":
            return numerator_table.get(block["nutrient"], np.zeros(n))

        denominator_table = aggregations[variant["denominator_aggregation"]]
        denominator = block["denominator"]
        numerator = block["numerator"]
        denominator = [denominator] if isinstance(denominator, str) else denominator
        numerator = [numerator] if isinstance(numerator, str) else numerator
        divisor = sum((denominator_table.get(k, np.zeros(n)) for k in denominator), np.zeros(n))
        numerator = sum((numerator_table.get(k, np.zeros(n)) for k in numerator), np.zeros(n))
        nonzero = divisor != 0
        safe_divisor = np.where(nonzero, divisor, 1.0)
        return np.where(nonzero, numerator / safe_divisor, 0.0)


    def _toxic_actual(self, nutrient: str, high: dict, parameters: dict) -> float:
        """
        The concentrate-basis actual value the toxicity ceiling is checked
        against. Extracted from _nudges' loop body (issue #90) so the GUI's
        Toxic Levels tab can call the identical code path the score itself
        uses, rather than a second implementation of it -- the same
        reasoning _block_value already gets for RatioRow (fertz_gui/rows.py).

        Checked against the concentrate itself, not the diluted feed, and
        against the water supply's worst case, not its average: this sums
        each water source's HIGH figure, then divides by dilution to undo
        the same ratio _add_water/_add_acids apply, recovering what the
        concentration would be before any supplementary water (Extra RO
        H2O/Rain) got added. Using `totals` (average water) here instead
        of `high` was not a benign gap: two of the five saved recipes
        (SUCCZ-60-ACID, SUCCZ-60-ACID-XTRAZ) genuinely exceed the HCO3 cap
        on the high-water basis this check is meant to use -- 147.0ppm
        against a cap of 122, 120% -- and scored a near-zero toxicity
        nudge (0.0056) instead of the real one (0.354) because the
        average-water figure (111.5ppm, 91%) still cleared the cap. Found
        and fixed Aug 2026.

        HCO3 is read exactly like every other nutrient here: `high` is
        already the chemistry.PHBlock residual (post-acid bicarbonate, see
        Formulation.evaluate), so no HCO3_Capacity scaling is applied --
        an earlier version divided by that parameter, and was removed when
        scoring moved to the speciation residual. The cap is 180 (a
        reasonable-but-high placeholder, not a sourced figure) and the
        check is currently disabled the plain way, HCO3_Toxic_W set to 0
        (data/defaults.json) -- the user's explicit direction: just set the
        weight to 0, nothing more elaborate.
        """
        return high.get(nutrient, 0.0) / self.settings.dilution

    def _nudges(self, totals, low, high, parameters,
               terms: list | None = None) -> float:
        """
        Small shaping terms, deliberately weak against Quality: they
        break ties rather than drive the search.
        """
        total = 0.0
        for nutrient in self.nutrients:
            actual = self._toxic_actual(nutrient, high, parameters)
            cap = self._target(nutrient, "toxic", parameters)
            weight = self._target(nutrient, "toxic_weight", parameters)
            value = errors.cap_error(
                actual=actual, cap=cap, weight=weight,
                floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))
            if terms is not None:
                terms.append((f"nudge.toxic.{nutrient}", value))
            total += value

            # Normalized minimum nudge, scaled by band width so a nutrient
            # with wide tolerance nudges more gently than a tight one.
            # Sodium, chloride and bicarbonate (the "drain"/"raw" forms)
            # check the LOW-water total here rather than the average every
            # other nutrient uses: these three are exactly the nutrients
            # whose requirement doesn't scale with feed strength, so their
            # nudge is judged at the water supply's soft end, where they're
            # proportionally hardest to clear.
            form = self.targets.get(nutrient, {}).get("normalized_minimum_form")
            actual = (low if form in ("drain", "raw") else totals).get(
                nutrient, 0.0)
            value = errors.normalized_cap_error(
                actual=actual,
                floor=self._normalized_minimum(nutrient, parameters),
                ceiling=self._ceiling(nutrient, parameters),
                weight=self._target(nutrient, "min_weight", parameters),
                trace_floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR),
                baseline_floor=(self._target(nutrient, "min", parameters)
                                if (form or "clamp_scaled") == "clamp_scaled" else None))
            if terms is not None:
                terms.append((f"nudge.min.{nutrient}", value))
            total += value

        # Nitrogen unaccounted for by the ammonium, nitrate and urea rows.
        # A gap means some product's nitrogen has not been attributed
        # to a form, which makes the acidity balance above unreliable.
        nitrogen = totals.get("N", 0.0)
        if nitrogen:
            forms = (totals.get("NH4", 0.0) + totals.get("NO3", 0.0)
                     + totals.get("Urea", 0.0))
            value = errors.range_error(max(1 - forms / nitrogen, 0.0),
                                       0.0, 0.01,
                                       parameters.get("Unalloc_N_W", 0.0),
                                       floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))
            if terms is not None:
                terms.append(("nudge.unalloc_n", value))
            total += value

        return total


    def _nudges_batch(self, totals, low, high, parameters, dilution,
                      n: int) -> np.ndarray:
        """Batched sibling of _nudges(). `dilution` is the same array
        _dose_batch computed (threaded through explicitly, since settings.
        dilution can't hold a per-individual value -- see _batch_volumes)."""
        total = np.zeros(n)
        safe_dilution = np.where(dilution != 0, dilution, 1.0)

        for nutrient in self.nutrients:
            high_val = high.get(nutrient, np.zeros(n))
            if nutrient == "HCO3":
                actual = high_val / safe_dilution
            else:
                actual = high_val / safe_dilution
            cap = self._target_batch(nutrient, "toxic", parameters, n)
            weight = self._target_batch(nutrient, "toxic_weight", parameters, n)
            total = total + errors_batch.cap_error(
                actual=actual, cap=cap, weight=weight,
                floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))

            form = self.targets.get(nutrient, {}).get("normalized_minimum_form")
            source = low if form in ("drain", "raw") else totals
            actual2 = source.get(nutrient, np.zeros(n))
            total = total + errors_batch.normalized_cap_error(
                actual=actual2,
                floor=self._normalized_minimum_batch(nutrient, parameters, n),
                ceiling=self._ceiling_batch(nutrient, parameters, n),
                weight=self._target_batch(nutrient, "min_weight", parameters, n),
                trace_floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR),
                baseline_floor=(self._target_batch(nutrient, "min", parameters, n)
                                if (form or "clamp_scaled") == "clamp_scaled" else None))

        nitrogen = totals.get("N", np.zeros(n))
        nonzero_nitrogen = nitrogen != 0
        safe_nitrogen = np.where(nonzero_nitrogen, nitrogen, 1.0)
        forms = (totals.get("NH4", np.zeros(n)) + totals.get("NO3", np.zeros(n))
                + totals.get("Urea", np.zeros(n)))
        # range_error(actual=0, minimum=0.0, ...) == 0 always (its
        # zero-actual branch only fires BIG when actual < minimum, and
        # minimum is the literal 0.0 below) -- so substituting 0.0 for a
        # zero-nitrogen row already matches the scalar `if nitrogen:` skip,
        # no extra gate needed here (unlike the ratio blocks' per-row
        # skip_if_average_denominator_zero gate).
        remaining = np.where(nonzero_nitrogen,
                             np.maximum(1 - forms / safe_nitrogen, 0.0), 0.0)
        weight_n = self._broadcast(parameters.get("Unalloc_N_W", 0.0), n)
        total = total + errors_batch.range_error(remaining, 0.0, 0.01, weight_n,
            floor=parameters.get("TRACE_FLOOR", errors.NOMINAL_FLOOR))

        return total

    def _shapers_internal_batch(self, proportions, parameters,
                                n: int) -> np.ndarray:
        """Batched sibling of _shapers_internal()."""
        total = np.zeros(n)
        discourage = bool(parameters.get("Discourage_On", False))
        for product in self.products:
            push = self.push_value(product, parameters)
            if push and (discourage or self.is_bouncing(product, parameters)):
                total = total + (proportions.get(product.name, np.zeros(n))
                                 * push)
        return total

    def count_active_batch(self, doses: dict[str, np.ndarray], n: int) -> np.ndarray:
        """Batched sibling of count_active() -- same supplemental-water
        exclusion, issue #40 (now via is_supplemental_water, issue #85, not
        a hardcoded name-set). Feeds the live Bounce ceiling penalty
        (evaluate_batch's shapers), so this exclusion isn't just cosmetic
        logging -- an unfiltered count here miscounts the Bounce penalty
        itself during a real solve, not just what gets printed."""
        total = np.zeros(n)
        for name, value in doses.items():
            product = self.by_name.get(name)
            if product is not None and product.is_supplemental_water:
                continue
            total = total + (value > 0)
        return total

    def _shapers_external_batch(self, proportions, doses, parameters,
                                raw_proportions, n: int) -> np.ndarray:
        """Batched sibling of _shapers_external()."""
        total = np.zeros(n)
        weight = parameters.get("Acid_100_W", 0.0)

        for kind, flag, source in (
            ("acid", None, proportions),
            ("buffer", "On_Buffers", raw_proportions),
        ):
            if flag and not parameters.get(flag):
                continue
            group_sum = np.zeros(n)
            unmasked_sum = np.zeros(n)
            empty = np.ones(n, dtype=bool)
            for p in self.products:
                if p.kind != kind:
                    continue
                raw = source.get(p.name, np.zeros(n))
                dosed = doses.get(p.name, np.zeros(n)) != 0
                group_sum = group_sum + np.where(dosed, raw, 0.0)
                unmasked_sum = unmasked_sum + raw
                empty = empty & (raw_proportions.get(p.name, np.zeros(n)) == 0)
            if weight:
                # Same fallback as the scalar _shapers_external (see its
                # full explanation): fall back to the unmasked sum when
                # nothing in the group is currently active, rather than
                # jumping straight to the fixed big-penalty.
                denom = np.where(group_sum != 0, group_sum, unmasked_sum)
                positive = denom > 0
                safe_denom = np.where(positive, denom, 1.0)
                value = weight * np.log(1 / safe_denom) ** 2
                # Empty group (every raw dial 0) costs nothing, issue #195 --
                # see the scalar _shapers_external.
                total = total + np.where(
                    empty, 0.0, np.where(positive, value, errors.BIG))

        on_max = bool(parameters.get("Limits_On_Max", False))
        on_0 = bool(parameters.get("Limits_On_0", False))
        if on_max or on_0:
            w_max = parameters.get("Limits_W_Max", 0.0) or 0.0
            divisor = parameters.get("Limits_W_0_Divisor", 0.0) or 100.0
            w_0 = w_max / divisor
            power_max = parameters.get("Limits_W_Max_Power", 0.0) or 0.0
            power_0 = parameters.get("Limits_W_0_Power", 0.0) or 0.0
            ao_sum = np.zeros(n)
            aq_sum = np.zeros(n)
            for product in self.free_products():
                floor = self._minimum_floor(product)
                if not floor:
                    continue
                dose = doses.get(product.name, np.zeros(n))
                straddling = (dose > 0) & (dose < floor)
                if on_max:
                    ao_sum = ao_sum + np.where(
                        straddling, ((floor - dose) / floor) ** power_max, 0.0)
                if on_0:
                    aq_sum = aq_sum + np.where(
                        straddling, (dose / floor) ** power_0, 0.0)
            total = total + w_max * ao_sum + w_0 * aq_sum

        count = self.count_active_batch(doses, n)

        # count/squeeze, not squeeze/count -- see _shapers_internal's
        # matching comment (issue #41) for the confirmed sign-reversal
        # this fixes.
        minimize_weight = parameters.get("Minimize_W", 0.0)
        if minimize_weight:
            squeeze = np.zeros(n)
            for product in self.products:
                if (self.is_minimized(product, parameters) and product.parameter
                        and self.is_enabled(product, parameters)):
                    squeeze = squeeze + np.abs(
                        (1 - proportions.get(product.name, np.zeros(n)) / 2) ** 2)
            nonzero_squeeze = squeeze != 0
            safe_squeeze = np.where(nonzero_squeeze, squeeze, 1.0)
            total = total + (np.where(nonzero_squeeze, count / safe_squeeze, 0.0)
                             * minimize_weight)

        bounce_weight = parameters.get("Bounce_W", 0.0)
        maximum = parameters.get("Bounce_Max")
        mode = parameters.get("Bounce_Mode")
        if bounce_weight and maximum:
            if mode == 2:
                triggered = count != maximum
            elif mode == 1:
                triggered = count > maximum
            elif mode == 0:
                triggered = count < maximum
            else:
                triggered = np.zeros(n, dtype=bool)
            triggered = triggered & (count > 0)
            safe_count = np.where(triggered, count, 1.0)
            ratio = maximum / safe_count
            valid = triggered & (ratio > 0)
            safe_ratio = np.where(valid, ratio, 1.0)
            bounce_value = bounce_weight * np.log(safe_ratio) ** 2
            total = total + np.where(valid, bounce_value, 0.0)

        return total

    # -- inspection --------------------------------------------------------

    def count_active(self, doses: dict[str, float]) -> int:
        """
        Products actually dispensed (Total_Count).

        Excludes every supplemental-water dose (is_supplemental_water,
        issue #85 -- was a hardcoded EXTRA_WATER_PRODUCTS name-set),
        matching MakeBitMask's own scope: those top-up water rows sat
        outside it too, so it never counted them either. See bitmask()'s
        docstring for the fuller account; issue #40.
        """
        return sum(1 for name, value in doses.items()
                   if not (self.by_name.get(name)
                          and self.by_name[name].is_supplemental_water)
                   and value and value > 0)

    def bitmask(self, doses: dict[str, float]) -> int:
        """
        Which products are active, as an integer (MakeBitMask).

        The solver watches this: when it changes, the search has moved to a
        structurally different formulation rather than merely adjusting one,
        and its convergence tracking resets.

        Excludes every supplemental-water row (is_supplemental_water, issue
        #85): the original MakeBitMask only covered the ordinary product
        rows, so those top-up water rows never got a bit at all -- not
        merely a bit that's always 0, but no BitPower slot reserved for
        them either.
        Confirmed live, 2026-09-04 (issue #40): a batch solve's one bitmask
        "reaction" for LEAFY-100-ACID was a residual-water dose crossing zero,
        not a real formulation change -- Q/M/S were identical to six decimals
        before and after, but the wider (unfiltered) mask still flagged it as
        a structural change and reset the MINIMIZE ladder over it.
        """
        mask = 0
        index = 0
        for product in reversed(self.products):
            if product.is_supplemental_water:
                continue
            if doses.get(product.name, 0.0) > 0:
                mask |= 1 << index
            index += 1
        return mask

    @property
    def pH_block_batch(self) -> chemistry.PHBlockBatch | None:
        """The batch proton balance from the most recent evaluate_batch."""
        return self._pH_block_batch

    @property
    def pH_block(self) -> chemistry.PHBlock | None:
        """The proton balance from the most recent evaluation."""
        return self._pH_block
