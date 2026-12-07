"""pH / acid-dose band and staged dosing (issue #198, phase 4).

The production acid dose comes from one central `chemistry.PHBlock`. This
module reruns that block -- every equilibrium, its ionic strength, carbonate
state and CO2 exchange recomputed, never scaled afterwards -- once per end of
each proton-source uncertainty:

- formula products: `Product.proton_band["titratable"]` (active mass);
- blends: each `species` inventory and, where the evidence gives them, its
  `reference_bound_protons` endpoints -- one paired dimension when the
  evidence marks the species `paired` (Resinator); and the spectator-ion
  row's range, `Product.blend_ionic_range` (#209);
- source waters in the acid balance: their low/high analysis (#151);
- CO2-exchange progress: `CO2_Exchange_Fraction_Low/High` around the
  production fraction (#149);
- acid stocks: `Product.proton_band["strength"]`, applied as a molarity
  factor. A 0/0 `strength_range` (H2SO4 93.2 %, HCl) or none (ph Down)
  has zero width.

It reports one-at-a-time deltas, an all-adverse worst case in each direction
and a root-sum-square band per side (dimensions treated as independent),
with each dimension's share of the squared sum. The acid dose band is the
demand band over the stock-molarity band: worst high = worst-high demand /
weakest stock, and the RSS dose band adds the strength dimensions to the
demand dimensions in dose space. Doses here are raw (before the dispensing
minimum). Nothing here feeds scoring or the solver; the solver stays on
central (#198 decisions).

Staged dosing: start at the worst-case-low dose, then the central (expected)
dose, then step to the RSS-high dose in equal increments, each moving the
predicted pH by less than one strip bin (`STRIP_BIN_PH`). Predicted pH is
the pH at which the central block's proton total equals the acid added,
from reruns of the same block at trial pH values (the model's buffer curve).

Each stage carries three predicted pH values (#203), one per CO2-exchange
state of the same block (`STAGE_PH_STATES`): right after adding (no CO2
lost), after resting (the production `CO2_Exchange_Fraction`) and at air
equilibrium. The increment count keeps every one of the three curves below
one strip bin per step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from . import chemistry
from .chemistry import BandDimension, PHBlock

if TYPE_CHECKING:
    from .model import Product

STRIP_BIN_PH = 0.25
"""The user's strip test reads 0.25-pH bins near 6.0 (#151, #198)."""

MAX_INCREMENTS = 40
PH_SEARCH_SPAN = 4.0
PH_TOLERANCE = 1e-6
PH_SEARCH_HALVINGS = 8
"""How often a non-finite bracket end is halved toward the target looking for
a finite point (4 pH -> 0.016 pH). Far from the target the CO2-exchanged
curves leave the model: open-air DIC grows without bound at high pH and the
final-state ionic strength diverges (#221, target pH 8 probes pH 12)."""
PH_EDGE_TOLERANCE = 0.01
"""Width (pH) to which a diverging bracket end is bisected toward the edge of
the region the model can evaluate (#221)."""

STAGE_PH_STATES: tuple[tuple[str, float | None], ...] = (
    ("predicted_pH_fresh", 0.0),
    ("predicted_pH", None),
    ("predicted_pH_air", 1.0),
)
"""Stage key -> CO2-exchange fraction of its predicted pH (#203): fresh mix
(no CO2 lost), rested (None = the block's production fraction; the key
predates #203 and stays the rested value) and open-air equilibrium."""


@dataclass
class BandInputs:
    """What one scalar evaluation hands the band: its PHBlock, the products
    (for their proton_band factors), the dosed acids with their group
    shares, the exchange range parameters and the target pH."""

    pH_block: PHBlock
    products: list[Product]
    acids: list[tuple[Product, float]]
    exchange_range: tuple[float | None, float | None]
    pH: float


@dataclass
class BandReport:
    demand_band: dict[str, float]
    acid_dose_band: dict[str, dict]
    proton_source_bands: dict[str, dict]
    acid_dose_stages: list[dict] = field(default_factory=list)
    dimensions: list[BandDimension] = field(default_factory=list)


def _wide(low: float, high: float) -> bool:
    return low != 1.0 or high != 1.0


def dimensions(inputs: BandInputs) -> list[BandDimension]:
    """Every proton-source dimension with nonzero width that reaches this
    block. Products without evidence, undosed products and zero-width
    layers give none."""
    block = inputs.pH_block
    labels = block.labels()
    out: list[BandDimension] = []
    for product in inputs.products:
        if product.name not in labels:
            continue
        band = product.proton_band or {}
        provenance = "; ".join(dict.fromkeys(product.range_provenance.values()))
        titratable = band.get("titratable")
        if (titratable and product.chemistry.get("molar_mass")
                and _wide(titratable["low"], titratable["high"])):
            out.append(BandDimension(
                f"{product.name} content", product.name, "scale",
                titratable["low"], titratable["high"], basis=provenance))
        ionic_low, ionic_high = product.blend_ionic_range
        if product.blend_ionic_per_unit and _wide(ionic_low, ionic_high):
            out.append(BandDimension(
                f"{product.name} ions", product.name, "ionic",
                ionic_low, ionic_high,
                basis="spectator ions at the low / high composition, unlisted "
                      "counter-ion all monovalent / all divalent (#209)"))
        if not product.blend_titration.get("included"):
            continue
        titration = (product.blend_titration.get("basis") or "")
        for species, factors in (band.get("species") or {}).items():
            anchor = factors.get("anchor")
            content_basis = (f"scales with {anchor}: "
                             + product.range_provenance.get(anchor, "")
                             if anchor else provenance)
            endpoints = factors.get("reference_bound_protons")
            if factors.get("paired") and endpoints:
                # One dimension: the bound protons computed at the content
                # low / high composition move with that content (#198,
                # the user, 2026-10-12).
                out.append(BandDimension(
                    f"{product.name} {species} content + bound protons",
                    product.name, "species", factors["low"], factors["high"],
                    species=species,
                    paired=(endpoints["low"], endpoints["high"]),
                    basis=f"{content_basis}; paired bound protons: "
                          f"{titration}"))
                continue
            if _wide(factors["low"], factors["high"]):
                out.append(BandDimension(
                    f"{product.name} {species} content", product.name,
                    "species", factors["low"], factors["high"],
                    species=species, basis=content_basis))
            if endpoints and endpoints["low"] != endpoints["high"]:
                out.append(BandDimension(
                    f"{product.name} {species} bound protons", product.name,
                    "bound_protons", endpoints["low"], endpoints["high"],
                    species=species, basis=titration))
    for label in block.water_endpoint_labels():
        out.append(BandDimension(
            f"{label} carbon", label, "water_carbon", "low", "high",
            basis="the water's low/high analysis: HCO3/alkalinity and every "
                  "ion's ionic-strength term (#151)"))
    low, high = inputs.exchange_range
    central = block.co2_exchange_fraction
    low = central if low is None else min(max(float(low), 0.0), central)
    high = central if high is None else max(min(float(high), 1.0), central)
    if low != central or high != central:
        out.append(BandDimension(
            "CO2 exchange", "", "exchange", low, high,
            basis=f"progress {low:.0%}-{high:.0%} around the "
                  f"{central:.0%} setting (#149; judgment)"))
    return out


def _raw_dose(run: chemistry.BandRun, product, proportion: float,
              molarity: float, pH: float) -> float:
    """mL of one acid stock for a rerun's demand, before the dispensing
    minimum -- the same arithmetic as Formulation._acid_stock_consequence."""
    demand = max(run.proton_total, 0.0)
    return (chemistry.acid_required_moles(
        demand, product.chemistry, pH, run.ionic_strength, run.pairs)
        * proportion / molarity * 1000.0)


def _side(deltas: dict[str, float], sign: int) -> float:
    return sign * max(0.0, *(sign * value for value in deltas.values()))


def compute(inputs: BandInputs) -> BandReport:
    from .model import derive_acid_stock   # lazy: model imports this module
    block = inputs.pH_block
    dims = dimensions(inputs)
    band = block.proton_band(dims)
    central = band.central
    signed = central.proton_total
    rss_negative, rss_positive = band.rss(-1), band.rss(1)
    demand_band = {
        "signed_central": signed,
        "central": max(signed, 0.0),
        "worst_low": max(band.worst_low.proton_total, 0.0),
        "worst_high": max(band.worst_high.proton_total, 0.0),
        "rss_negative": rss_negative,
        "rss_positive": rss_positive,
        "rss_low": max(signed - rss_negative, 0.0),
        "rss_high": max(signed + rss_positive, 0.0),
    }
    shares_negative, shares_positive = band.shares(-1), band.shares(1)
    sources: dict[str, dict] = {}
    for dimension in dims:
        moves = band.deltas(dimension.key)
        sources[dimension.key] = {
            "source": dimension.source, "kind": dimension.kind,
            "species": dimension.species,
            "low": dimension.low, "high": dimension.high,
            "basis": dimension.basis, "paired": dimension.paired,
            "delta_low": moves["low"], "delta_high": moves["high"],
            "share_negative": shares_negative[dimension.key],
            "share_positive": shares_positive[dimension.key],
            "worst_low_end": band.worst_low_ends.get(dimension.key),
            "worst_high_end": band.worst_high_ends.get(dimension.key),
            "dose_delta_low": {}, "dose_delta_high": {},
        }

    acid_band: dict[str, dict] = {}
    molarities: dict[str, float] = {}
    for product, proportion in inputs.acids:
        acid_stock = product.acid_stock
        assert acid_stock   # Formulation._active_acids requires one
        molarity = derive_acid_stock(acid_stock).molarity
        molarities[product.name] = molarity
        strength = (product.proton_band or {}).get("strength") or {}
        f_low = float(strength.get("low", 1.0))
        f_high = float(strength.get("high", 1.0))
        dose_c = _raw_dose(central, product, proportion, molarity, inputs.pH)
        deltas: dict[str, dict[str, float]] = {}
        for dimension in dims:
            runs = band.runs[dimension.key]
            deltas[dimension.key] = {
                end: _raw_dose(run, product, proportion, molarity, inputs.pH)
                - dose_c for end, run in runs.items()}
            for end in ("low", "high"):
                sources[dimension.key][f"dose_delta_{end}"][product.name] = \
                    deltas[dimension.key][end]
        if _wide(f_low, f_high):
            key = f"{product.name} strength"
            deltas[key] = {"low": dose_c / f_low - dose_c,
                           "high": dose_c / f_high - dose_c}
            sources[key] = {
                "source": product.name, "kind": "acid_strength",
                "species": None, "low": f_low, "high": f_high,
                "basis": (acid_stock.get("strength_range") or {}).get(
                    "basis", ""),
                "delta_low": 0.0, "delta_high": 0.0,
                "share_negative": 0.0, "share_positive": 0.0,
                # A weaker stock (low end) needs more acid.
                "worst_low_end": "high" if dose_c else None,
                "worst_high_end": "low" if dose_c else None,
                "dose_delta_low": {product.name: deltas[key]["low"]},
                "dose_delta_high": {product.name: deltas[key]["high"]},
            }
        negative = math.sqrt(sum(_side(d, -1) ** 2 for d in deltas.values()))
        positive = math.sqrt(sum(_side(d, 1) ** 2 for d in deltas.values()))
        acid_band[product.name] = {
            "unit": product.unit, "proportion": proportion,
            "molarity": molarity, "strength_low": f_low,
            "strength_high": f_high,
            "central": dose_c,
            "worst_low": _raw_dose(band.worst_low, product, proportion,
                                   molarity * f_high, inputs.pH),
            "worst_high": _raw_dose(band.worst_high, product, proportion,
                                    molarity * f_low, inputs.pH),
            "rss_negative": negative, "rss_positive": positive,
            "rss_low": max(dose_c - negative, 0.0),
            "rss_high": dose_c + positive,
            "shares": {
                key: {"negative": (_side(d, -1) ** 2 / negative ** 2
                                   if negative else 0.0),
                      "positive": (_side(d, 1) ** 2 / positive ** 2
                                   if positive else 0.0)}
                for key, d in deltas.items()},
        }

    stages = staged_doses(block, inputs, acid_band, molarities)
    return BandReport(demand_band=demand_band, acid_dose_band=acid_band,
                      proton_source_bands=sources, acid_dose_stages=stages,
                      dimensions=dims)


def predicted_pH(block: PHBlock, inputs: BandInputs,
                 cumulative: dict[str, float],
                 molarities: dict[str, float],
                 exchange: float | None = None) -> float | None:
    """The pH at which the central block's signed proton total equals the
    acid equivalents of ``cumulative`` mL (central stock strength), or None
    when no root lies in the search bracket.

    The bracket is +/-PH_SEARCH_SPAN around the target, except where the model
    diverges toward an end (non-finite or raising at that pH; #221: the
    CO2-exchanged curves past about pH 11): that end moves in to the edge of
    the region the model can evaluate (to PH_EDGE_TOLERANCE), and a root
    beyond it is not found. None also when no finite end exists within
    PH_SEARCH_SPAN / 2**PH_SEARCH_HALVINGS of the target, or when a point
    inside a finite bracket is non-finite (a model fault, left visible:
    numpy warnings are silenced only at the end probes).

    ``exchange`` is the CO2-exchange fraction the buffer curve assumes: None
    keeps the block's production fraction (the rested mix), 0 is the fresh
    mix with no CO2 lost, 1 is open-air equilibrium (#203)."""
    state: tuple = ()
    if exchange is not None:
        state = ((BandDimension("CO2 exchange state", "", "exchange",
                                exchange, exchange), "low"),)
    acids = [(product, cumulative.get(product.name, 0.0)
              * molarities[product.name] / 1000.0)
             for product, _ in inputs.acids]

    def excess(pH: float) -> float:
        run = block.rerun(state, pH=pH)
        strength = run.ionic_strength
        if not math.isfinite(strength) or strength < 0:
            return math.nan
        pairs = run.ion_pairs
        value = float(run.proton_total - sum(
            moles * chemistry.acid_proton_equivalents(
                pH, strength, product.chemistry, pairs)
            for product, moles in acids))
        return value if math.isfinite(value) else math.nan

    def probe(pH: float) -> float:
        # Bracket ends only: far from the target the model may overflow or
        # raise (#221); that reads as "outside the evaluable region".
        try:
            with np.errstate(all="ignore"):
                return excess(pH)
        except (ValueError, ArithmeticError):
            return math.nan

    def finite_end(direction: int) -> tuple[float, float]:
        far = PH_SEARCH_SPAN
        value = probe(inputs.pH + direction * far)
        if math.isfinite(value):
            return inputs.pH + direction * far, value
        near = far
        for _ in range(PH_SEARCH_HALVINGS):
            near /= 2
            value = probe(inputs.pH + direction * near)
            if math.isfinite(value):
                break
            far = near
        else:
            return inputs.pH + direction * near, math.nan
        # Edge of the evaluable region lies between near (finite) and far.
        while far - near > PH_EDGE_TOLERANCE:
            middle = 0.5 * (near + far)
            f_middle = probe(inputs.pH + direction * middle)
            if math.isfinite(f_middle):
                near, value = middle, f_middle
            else:
                far = middle
        return inputs.pH + direction * near, value

    (low, f_low), (high, f_high) = finite_end(-1), finite_end(1)
    if not (math.isfinite(f_low) and math.isfinite(f_high)):
        return None
    if f_low == 0.0:
        return low
    if f_high == 0.0:
        return high
    if f_low * f_high > 0:
        return None
    while high - low > PH_TOLERANCE:
        middle = 0.5 * (low + high)
        f_middle = excess(middle)
        if not math.isfinite(f_middle):
            return None
        if f_middle == 0.0:
            return middle
        if (f_middle < 0) == (f_low < 0):
            low, f_low = middle, f_middle
        else:
            high = middle
    return float(0.5 * (low + high))


def staged_doses(block: PHBlock, inputs: BandInputs, acid_band: dict,
                 molarities: dict[str, float]) -> list[dict]:
    """Initial (worst-case low), expected (central), then increments to the
    RSS-high dose, each below one strip bin of predicted pH change on all
    three CO2-exchange states (`STAGE_PH_STATES`)."""
    names = [name for name, info in acid_band.items() if info["central"] > 0]
    if not names:
        return []

    def doses(key: str) -> dict[str, float]:
        return {name: acid_band[name][key] for name in names}

    def stage(label: str, cumulative: dict[str, float],
              previous: dict[str, float]) -> dict:
        return {"label": label,
                "add": {name: cumulative[name] - previous[name]
                        for name in names},
                "cumulative": dict(cumulative),
                "exchange_fraction": block.co2_exchange_fraction,
                **{key: predicted_pH(block, inputs, cumulative, molarities,
                                     exchange)
                   for key, exchange in STAGE_PH_STATES}}

    zero = dict.fromkeys(names, 0.0)
    initial, expected, final = (doses("worst_low"), doses("central"),
                                doses("rss_high"))
    stages = [stage("Initial (worst-case low)", initial, zero),
              stage("Expected (central)", expected, initial)]
    if all(final[name] <= expected[name] for name in names):
        return stages
    steps: list[dict] = []
    for count in range(1, MAX_INCREMENTS + 1):
        steps = []
        previous_dose = expected
        for index in range(1, count + 1):
            cumulative = {name: expected[name] + (final[name] - expected[name])
                          * index / count for name in names}
            steps.append(stage(f"Increment {index} of {count}", cumulative,
                               previous_dose))
            previous_dose = cumulative
        curves = [[s[key] for s in [stages[-1], *steps]]
                  for key, _ in STAGE_PH_STATES]
        if any(pH is None for pHs in curves for pH in pHs):
            break   # no buffer-curve root: the bin check cannot be made
        if all(abs(a - b) < STRIP_BIN_PH
               for pHs in curves for a, b in zip(pHs, pHs[1:])):
            for step in steps:
                step["within_bin"] = True
            return stages + steps
    for step in steps:
        step["within_bin"] = False
    return stages + steps
