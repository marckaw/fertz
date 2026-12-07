"""Focused invariants for the signed proton-component model (issue #71)."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from fertz.paths import data_dir
from fertz import Formulation, chemistry, store
from fertz.model import HCO3_PKA, Result, derive_acid_stock


NH4 = {
    "Ka": 5.6e-10,
    "count": 1,
    "deprotonated_charge": 0,
    "protonated_charge": 1,
    "reference_bound_protons": 1,
}
H2PO4 = {
    "Ka": 6.2e-8,
    "count": 1,
    "deprotonated_charge": -2,
    "protonated_charge": -1,
    "reference_bound_protons": 1,
}
HPO4 = dict(H2PO4, reference_bound_protons=0)
BORATE = {
    "Ka": 10 ** -9.24,
    "count": 4,
    "deprotonated_charge": -1,
    "protonated_charge": 0,
    "reference_bound_protons": 0.5,
}
THIOSULFATE = {
    "Ka": 0.03,
    "count": 1,
    "deprotonated_charge": -2,
    "protonated_charge": -1,
    "reference_bound_protons": 0,
}
SULFATE = dict(THIOSULFATE, Ka=0.012)


def close(got, expected, *, rel=1e-12, abs_=1e-15):
    return np.allclose(got, expected, rtol=rel, atol=abs_)


def contribution(mol, components, pH=6.0, strength=0.0):
    return chemistry.proton_contribution(
        None, mol, {"proton_components": components}, pH, strength)


def series_contribution(mol, series, pH=6.0, strength=0.0):
    return chemistry.proton_contribution(
        None, mol, {"proton_series": series}, pH, strength)


def check(condition, label):
    print(f"  {'ok  ' if condition else 'FAIL'} {label}")
    return bool(condition)


def phosphate_self_ph(proton_series, strength=0.0):
    """The pH at which a phosphate species's own average bound-proton count
    equals its own reference_bound_protons (issue #158's plausibility screen)."""
    def residual(pH):
        return (chemistry._proton_series_bound_scalar(proton_series, pH, strength)
                - proton_series["reference_bound_protons"])
    return brentq(residual, 0.5, 13.5)


def main() -> int:
    passed = True

    def product(slug):
        return json.loads((data_dir() / "products" / f"{slug}.json").read_text())

    # One millimole KH2PO4 at ideal I=0 releases about 59 micromoles at
    # pH 6 relative to its H2PO4- dry-salt state.
    kh2po4 = contribution(1e-3, [H2PO4])
    passed &= check(close(kh2po4, -5.838041431261776e-5),
                    "KH2PO4 pH-6 ideal benchmark")
    passed &= check(close(contribution(1e-2, [H2PO4]), 10 * kh2po4),
                    "proton contribution is extensive")
    one_litre = chemistry.PHBlock(1.0, 6.0)
    ten_litres = chemistry.PHBlock(10.0, 6.0)
    component_chem = {
        "molar_mass": 136.09,
        "proton_components": [H2PO4],
    }
    one_litre.add(136.09, component_chem)
    ten_litres.add(1360.9, component_chem)
    passed &= check(close(ten_litres.proton_total,
                          10 * one_litre.proton_total),
                    "equal molarity scales exactly with batch volume")

    nh4 = contribution(1e-3, [NH4])
    dap = contribution(1e-3, [dict(NH4, count=2), HPO4])
    map_ = contribution(1e-3, [NH4, H2PO4])
    sulfate = contribution(1e-3, [dict(NH4, count=2)])
    passed &= check(nh4 < 0 and map_ < 0 and kh2po4 < 0 and sulfate < 0,
                    "ammonium/MAP/KH2PO4/ammonium-sulfate signs")
    passed &= check(dap > 0, "DAP sign")

    expected_component_counts = {
        "nh4no3": 1, "nh4-2hpo4": 2, "nh4h2po4": 2,
        "kh2po4": 1, "nh4-2so4": 2, "nahco3": 1,
        "khco3": 1, "tap-h2o": 1,
        "ro-h2o": 1, "na2b4o7-10h2o": 1,
        "nh4-6mo7o24-4h2o": 1, "nh4-2s2o3": 2,
        "k2so4": 1, "mgso4-7h2o": 1, "caso4-2h2o": 1,
        "mnso4-h2o-na4edta": 1, "cuso4-5h2o-na4edta": 1,
        "feso4-7h2o-na4edta": 1, "znso4-7h2o-na4edta": 1,
        "c6h11ko7": 1, "k2s2o3": 1, "k2so4-2mgso4": 1,
        "mg-c2h4no2-2": 1,
    }
    passed &= check(all(
        len(product(slug)["chemistry"].get("proton_components", []))
        == count
        for slug, count in expected_component_counts.items()),
        "all production equilibria use structured components")
    copper = product("cuso4-5h2o-na4edta")["chemistry"]
    passed &= check(not ({"Ka", "pKa", "proton_form"} & copper.keys()),
                    "unsupported copper proton term is absent")

    # Issue #80: bicarbonate has one thermodynamic 25 C pKa source, never
    # four chemically meaningless copies keyed to a salt or water row.
    bicarbonate_slugs = ("nahco3", "khco3", "tap-h2o", "ro-h2o")
    raw_bicarbonate = [product(slug)["chemistry"]["proton_components"][0]
                       for slug in bicarbonate_slugs]
    formulation = Formulation.load(data_dir())
    resolved_bicarbonate = [formulation.by_name[product(slug)["name"]]
                          .chemistry["proton_components"][0]
                          for slug in bicarbonate_slugs]
    pka = HCO3_PKA
    ka = 10 ** -6.35
    pH6_capacity = 0.30876384758523717
    pH6_bound = chemistry.proton_contribution(
        None, 1.0, {"proton_components": [resolved_bicarbonate[0]]}, 6.0, 0.0)
    active_bound = chemistry.proton_contribution(
        None, 1.0, {"proton_components": [resolved_bicarbonate[0]]}, 6.0, 0.02)
    passed &= check(pka == 6.35 and close(ka, 10 ** -pka)
                    and all(component.get("pKa_name") == "HCO3_pKa"
                            and "Ka" not in component
                            for component in raw_bicarbonate)
                    and all(close(component["Ka"], ka)
                            for component in resolved_bicarbonate),
                    "shared bicarbonate pKa resolves identically for all four records")
    passed &= check(close(chemistry.proton_contribution(
                            None, 1.0,
                            {"proton_components": [resolved_bicarbonate[0]]},
                            pka, 0.0), 0.5)
                    and close(formulation._live_baseline()["HCO3_Capacity"],
                              pH6_capacity)
                    and close(pH6_bound, 1 - pH6_capacity)
                    and not close(active_bound, pH6_bound),
                    "bicarbonate capacity is ideal at zero strength and activity-aware otherwise")

    invalid_symbolic = [
        ({"Ka": 1e-6, "pKa_name": "HCO3_pKa"}, {"HCO3_pKa": 6.35}),
        ({"pKa_name": "missing"}, {"HCO3_pKa": 6.35}),
        ({"pKa_name": True}, {"HCO3_pKa": 6.35}),
        ({"pKa_name": "HCO3_pKa"}, {"HCO3_pKa": True}),
        ({"pKa_name": "HCO3_pKa"}, {"HCO3_pKa": math.inf}),
        ({"pKa_name": "HCO3_pKa"}, {"HCO3_pKa": -1e300}),
    ]
    symbolic_rejected = []
    for component, constants in invalid_symbolic:
        try:
            chemistry.resolve_chemistry({"proton_components": [component]}, constants)
        except ValueError:
            symbolic_rejected.append(True)
    # Issue #112: HCO3_pKa is now a plain Python physical constant
    # (fertz.model.HCO3_PKA), not a spec-derived or ParameterSet-resolved
    # value -- it never has an Excel defined name to extract, is never a
    # data/scalars.json entry, and (having no route into ParameterSet at
    # all) can never collide with a default/override the way the old
    # `Formulation.constants`/`"constant": true` mechanism had to guard
    # against. The legacy per-product-Ka derivation bridge that used to
    # backfill a missing scalars.json entry is retired along with it, since
    # there is no longer any spec state for it to backfill from -- the one
    # remaining invariant worth guarding is that a hand-loaded spec still
    # can't smuggle the name back in as if it were live data.
    passed &= check(len(symbolic_rejected) == len(invalid_symbolic)
                    and "HCO3_pKa" not in store.load_spec(data_dir())["scalars"]
                    and close(Formulation.load(data_dir()).parameters()["HCO3_pKa"],
                              6.35),
                    "symbolic constants validate and HCO3_pKa "
                    "resolves as a fixed Python constant, not spec data")

    # Issue #77: Agsil is defined by its oxide analysis, with the SiO2
    # centers carrying a coupled two-step silicate series.  The two static
    # ion groups bookkeep the measured K equivalents without claiming that
    # all final silicate charge is monovalent.
    agsil = product("agsil-16h")
    agsil_chem = agsil["chemistry"]
    agsil_series = agsil_chem["proton_series"]
    k2o, sio2, water = 0.324, 0.528, 0.148
    k_equivalents = 2 * k2o / 94.2
    si_moles = sio2 / 60.08
    reference = 2 - k_equivalents / si_moles
    passed &= check(close(k2o + sio2 + water, 1.0)
                    and close(agsil["composition"]["K2O"], k2o)
                    and close(agsil["composition"]["K"], k2o * 0.8301)
                    and close(agsil["composition"]["Si"], sio2 * 0.4674),
                    "Agsil oxide analysis and nutrient conversions close")
    passed &= check(close(agsil_chem["fraction"], sio2)
                    and close(agsil_chem["molar_mass"], 60.08)
                    and close(agsil_series["reference_bound_protons"], reference)
                    and all(close(ion["count"], k_equivalents / si_moles)
                            for ion in agsil_chem["ions"])
                    and close(sum(ion["count"] * ion["charge"]
                                  for ion in agsil_chem["ions"]), 0.0),
                    "Agsil reference state and static ions share oxide basis")
    one_gram_moles = chemistry.moles(1000, agsil_chem["fraction"],
                                     agsil_chem["molar_mass"])
    agsil_pH6 = series_contribution(one_gram_moles, agsil_series)
    low_limit = series_contribution(one_gram_moles, agsil_series, pH=0.0)
    passed &= check(close(agsil_pH6, 0.006877710781938187)
                    and close(low_limit, k_equivalents, rel=0, abs_=2e-11),
                    "Agsil pH-6 demand and low-pH oxide-equivalent limit")
    series_values = [series_contribution(1.0, agsil_series, pH=value)
                     for value in (8, 9.84, 11, 13.43, 15)]
    passed &= check(all(left > right for left, right in
                        zip(series_values, series_values[1:]))
                    and series_values[0] > 0 > series_values[-1],
                    "coupled Agsil series is monotonic and crosses dry reference")
    passed &= check(close(series_contribution(1.0, agsil_series, pH=0.0),
                          2 - reference, rel=0, abs_=2e-9)
                    and close(series_contribution(1.0, agsil_series, pH=25.0),
                              -reference, rel=0, abs_=2e-11),
                    "coupled Agsil series reaches both bound-proton limits")
    passed &= check(not close(series_contribution(1e-3, agsil_series,
                                                   strength=0.02),
                              series_contribution(1e-3, agsil_series)),
                    "coupled Agsil series responds to ionic strength")
    series_doses = np.random.default_rng(77).uniform(0, 2000, 40)
    series_strengths = np.random.default_rng(78).uniform(0, 0.05, 40)
    series_moles = chemistry.moles(series_doses, agsil_chem["fraction"],
                                   agsil_chem["molar_mass"])
    batch_series = chemistry.proton_contribution_batch(
        None, series_moles, {"proton_series": agsil_series}, 9.84,
        series_strengths)
    scalar_series = [series_contribution(mol, agsil_series, 9.84, strength)
                     for mol, strength in zip(series_moles, series_strengths)]
    passed &= check(close(batch_series, scalar_series)
                    and close(chemistry.proton_contribution_batch(
                        None, np.zeros(4), {"proton_series": agsil_series},
                        6.0, np.zeros(4)), np.zeros(4)),
                    "coupled-series scalar/batch equivalence and zero dose")
    invalid_series = [
        {"Ka": [], "charges": [0], "reference_bound_protons": 0},
        {"Ka": [1.0], "charges": [0], "reference_bound_protons": 0},
        {"Ka": [math.inf], "charges": [0, -1], "reference_bound_protons": 0},
        {"Ka": [1.0], "charges": [0, -1], "reference_bound_protons": 2},
    ]
    invalid_raises = []
    for candidate in invalid_series:
        try:
            series_contribution(1.0, candidate)
        except ValueError:
            invalid_raises.append(True)
    for conflicting in (
            {"proton_series": agsil_series, "proton_components": []},
            {"proton_series": agsil_series, "proton_form": "direct"}):
        try:
            chemistry.proton_contribution(None, 1.0, conflicting, 6.0, 0.0)
        except ValueError:
            invalid_raises.append(True)
    passed &= check(len(invalid_raises) == len(invalid_series) + 2,
                    "invalid and mutually exclusive proton-series shapes fail")

    low = contribution(1.0, [H2PO4], pH=1.0)
    middle = contribution(1.0, [H2PO4], pH=6.0)
    high = contribution(1.0, [H2PO4], pH=14.0)
    passed &= check(low > middle > high, "target-pH sensitivity")
    passed &= check(abs(low) < 1e-6 and close(high, -1.0, rel=0, abs_=2e-7),
                    "two-state limiting behavior")

    # Issue #73: Davies is the named 25 C model.  Check all reference
    # strengths explicitly, including neutral, monovalent, and divalent
    # species, rather than only relying on charge-power symmetry.
    def davies(strength, charge):
        root = math.sqrt(strength)
        return 10 ** (-0.51 * charge ** 2
                      * (root / (1 + root) - 0.3 * strength))
    davies_checks = all(close(chemistry.activity_coefficient(strength, charge),
                              davies(strength, charge))
                        for strength in (0.0, 0.01, 0.5)
                        for charge in (0, 1, 2))
    high_strength = 0.5001
    passed &= check(chemistry.ACTIVITY_MODEL == "Davies"
                    and chemistry.ACTIVITY_MODEL_MAX_IONIC_STRENGTH == 0.5
                    and davies_checks
                    and chemistry.activity_coefficient(0.02, 0) == 1.0
                    and close(chemistry.activity_coefficient(0.02, 2),
                              chemistry.activity_coefficient(0.02, 1) ** 4)
                    and bool(chemistry.activity_model_in_range(0.5))
                    and not bool(chemistry.activity_model_in_range(high_strength))
                    and close(chemistry.activity_coefficient(high_strength, 1),
                              davies(high_strength, 1)),
                    "Davies coefficients and non-fatal range boundary")
    out_of_range_result = Result(
        doses={}, ppm={}, ppm_low={}, ppm_high={}, rates={}, parameters={},
        quality=0.0, nudges=0.0, shapers_internal=0.0,
        shapers_external=0.0, ionic_strength=high_strength,
        activity_model_in_range=False)
    passed &= check(out_of_range_result.activity_warning is not None
                    and "0.5" in out_of_range_result.activity_warning
                    and Result(doses={}, ppm={}, ppm_low={}, ppm_high={},
                               rates={}, parameters={}, quality=0.0,
                               nudges=0.0, shapers_internal=0.0,
                               shapers_external=0.0).activity_warning is None,
                    "Result exposes a consistent non-fatal range warning")
    passed &= check(not close(contribution(1e-3, [H2PO4], strength=0.02),
                              kh2po4),
                    "weak equilibrium responds to ionic strength")

    # The omitted tractable acid/base centers are structured components too.
    borax_limits = [contribution(1.0, [BORATE], pH=value)
                    for value in (0.0, 9.24, 16.0)]
    ammonium_molybdate = contribution(1.0, [dict(NH4, count=6)], pH=0.0)
    ammonium_molybdate_high = contribution(1.0, [dict(NH4, count=6)], pH=16.0)
    thio_mid = contribution(1.0, [THIOSULFATE], pH=-math.log10(0.03))
    sulfate_mid = contribution(1.0, [SULFATE], pH=-math.log10(0.012))
    ats_low = contribution(1.0, [dict(NH4, count=2), THIOSULFATE], pH=-8.0)
    ats_high = contribution(1.0, [dict(NH4, count=2), THIOSULFATE], pH=16.0)
    malformed_references = []
    for reference in (-0.01, 1.01, math.nan, "half"):
        try:
            contribution(1.0, [dict(BORATE, reference_bound_protons=reference)])
        except ValueError:
            malformed_references.append(True)
    passed &= check(close(borax_limits[0], 2.0, abs_=3e-9)
                    and close(borax_limits[1], 0.0, abs_=2e-12)
                    and close(borax_limits[2], -2.0, abs_=2e-6)
                    and close(ammonium_molybdate, 0.0, abs_=4e-9)
                    and close(ammonium_molybdate_high, -6.0, abs_=2e-6)
                    and close(thio_mid, 0.5)
                    and close(sulfate_mid, 0.5)
                    and close(ats_low, 1.0, abs_=2e-8)
                    and close(ats_high, -2.0, abs_=2e-6)
                    and len(malformed_references) == 4
                    and close(contribution(0.0, [BORATE]), 0.0),
                    "borax, ammonium, sulfate, thiosulfate, and references")
    component_moles = np.array([0.0, 1e-3, 2e-3])
    component_strengths = np.array([0.0, 0.01, 0.5])
    component_chemistry = {"proton_components": [BORATE, THIOSULFATE]}
    component_batch = chemistry.proton_contribution_batch(
        None, component_moles, component_chemistry, 9.24, component_strengths)
    component_scalar = np.array([
        chemistry.proton_contribution(
            None, mol, component_chemistry, 9.24, strength)
        for mol, strength in zip(component_moles, component_strengths)])
    passed &= check(close(component_batch, component_scalar)
                    and component_batch[0] == 0.0,
                    "new structured components retain scalar/batch equivalence")

    # Issue #74: all pure titrated acids use one ordered, activity-aware
    # release chain.  HCl is the zero-equilibrium-step base case.
    hcl = product("hcl")["chemistry"]
    h2so4 = product("h2so4-60-3")["chemistry"]
    h3po4 = product("h3po4")["chemistry"]
    stocks = [product(slug)["acid_stock"]
              for slug in ("hcl", "h2so4-60-3", "h3po4", "h2so4-93-2")]
    stock_properties = [derive_acid_stock(stock) for stock in stocks]
    passed &= check(all(close(got.molarity, expected, rel=3e-5)
                        for got, expected in zip(
                            stock_properties,
                            (10.0225, 9.2372, 12.2926, 17.4251))),  # H3PO4 76 % (#217)
                    "acid stocks derive all four documented molarities")
    try:
        derive_acid_stock({"formula": "HCl"})
        stock_schema_rejected = False
    except ValueError:
        stock_schema_rejected = True
    passed &= check(stock_schema_rejected,
                    "acid stock schema rejects incomplete metadata")
    passed &= check(all(chemistry.acid_proton_equivalents(6.0, strength, hcl)
                        == 1.0 for strength in (0.0, 0.02)),
                    "HCl strong-only acid chain releases exactly one proton")

    sulfuric_pka2 = -math.log10(0.012)
    sulfuric_low = chemistry.acid_proton_equivalents(sulfuric_pka2 - 8, 0, h2so4)
    sulfuric_mid = chemistry.acid_proton_equivalents(sulfuric_pka2, 0, h2so4)
    sulfuric_high = chemistry.acid_proton_equivalents(sulfuric_pka2 + 8, 0, h2so4)
    sulfuric_pH6 = chemistry.acid_proton_equivalents(6.0, 0, h2so4)
    passed &= check(close(sulfuric_low, 1.0, abs_=2e-8)
                    and close(sulfuric_mid, 1.5)
                    and close(sulfuric_high, 2.0, abs_=2e-8)
                    and close(sulfuric_pH6, 2.0, abs_=2e-4)
                    and close(2 / sulfuric_pH6, 1.0, abs_=2e-4),
                    "H2SO4 target-pH limits, pKa midpoint, and pH-6 correction")
    h = 10 ** -6
    sulfuric_strength = 0.011
    r = (0.012 * chemistry.activity_coefficient(sulfuric_strength, -1)
         / (h * chemistry.activity_coefficient(sulfuric_strength, -2)))
    sulfuric_hand = 1 + r / (1 + r)
    sulfuric_active = chemistry.acid_proton_equivalents(
        6.0, sulfuric_strength, h2so4)
    passed &= check(close(sulfuric_active, sulfuric_hand)
                    and sulfuric_active > sulfuric_pH6,
                    "H2SO4 charge-specific activity mass action")

    phosphate_steps = h3po4["acid_speciation"]["steps"]
    phosphate_ka = [step["Ka"] for step in phosphate_steps]
    phosphate_h = 10 ** -6
    phosphate_weights = [1.0]
    for ka in phosphate_ka:
        phosphate_weights.append(phosphate_weights[-1] * ka / phosphate_h)
    phosphate_ideal = sum(i * weight for i, weight in enumerate(phosphate_weights)) / sum(phosphate_weights)
    phosphate_zero = chemistry.acid_proton_equivalents(6.0, 0, h3po4)
    phosphate_strength = 0.011
    phosphate_active_weights = [1.0]
    for step in phosphate_steps:
        phosphate_active_weights.append(
            phosphate_active_weights[-1] * step["Ka"]
            * chemistry.activity_coefficient(
                phosphate_strength, step["protonated_charge"])
            / (phosphate_h * chemistry.activity_coefficient(
                phosphate_strength, step["deprotonated_charge"])))
    phosphate_active_hand = (
        sum(i * weight for i, weight in enumerate(phosphate_active_weights))
        / sum(phosphate_active_weights))
    phosphate_active = chemistry.acid_proton_equivalents(
        6.0, phosphate_strength, h3po4)
    passed &= check(close(phosphate_zero, phosphate_ideal)
                    and not close(phosphate_active, phosphate_ideal)
                    and close(phosphate_active, phosphate_active_hand),
                    "H3PO4 ideal and charge-specific activity recurrence")

    tetraprotic = {
        "protons": 4,
        "acid_speciation": {
            "strong_protons": 0,
            "steps": [
                {"Ka": 1e-2, "protonated_charge": 0,
                 "deprotonated_charge": -1},
                {"Ka": 1e-4, "protonated_charge": -1,
                 "deprotonated_charge": -2},
                {"Ka": 1e-7, "protonated_charge": -2,
                 "deprotonated_charge": -3},
                {"Ka": 1e-11, "protonated_charge": -3,
                 "deprotonated_charge": -4},
            ],
        },
    }
    tetra_pH, tetra_strength = 8.0, 0.015
    tetra_weights = [1.0]
    for step in tetraprotic["acid_speciation"]["steps"]:
        tetra_weights.append(
            tetra_weights[-1] * step["Ka"]
            * chemistry.activity_coefficient(
                tetra_strength, step["protonated_charge"])
            / (10 ** -tetra_pH * chemistry.activity_coefficient(
                tetra_strength, step["deprotonated_charge"])))
    tetra_hand = sum(i * w for i, w in enumerate(tetra_weights)) / sum(tetra_weights)
    passed &= check(close(chemistry.acid_proton_equivalents(
        tetra_pH, tetra_strength, tetraprotic), tetra_hand),
                    "arbitrary-length tetraprotic acid chain")

    invalid_acids = [
        {"protons": 0, "acid_speciation": {"strong_protons": 0, "steps": []}},
        {"protons": 2, "acid_speciation": {"strong_protons": 0, "steps": []}},
        {"protons": 1, "acid_speciation": {"strong_protons": 0,
                                               "steps": [{"Ka": 0,
                                                          "protonated_charge": 0,
                                                          "deprotonated_charge": -1}]}},
        {"protons": 1, "acid_speciation": {"strong_protons": 0,
                                               "steps": [{"Ka": 1,
                                                          "protonated_charge": 0,
                                                          "deprotonated_charge": -2}]}},
        {"protons": 2, "acid_speciation": {"strong_protons": 0,
                                               "steps": [{"Ka": 1,
                                                          "protonated_charge": 0,
                                                          "deprotonated_charge": -1},
                                                         {"Ka": 1,
                                                          "protonated_charge": 0,
                                                          "deprotonated_charge": -1}]}},
        {"protons": 1},
    ]
    invalid_errors = []
    for candidate in invalid_acids:
        try:
            chemistry.acid_proton_equivalents(6.0, 0.0, candidate)
        except ValueError as error:
            invalid_errors.append("acid_speciation" in str(error))
    for pH, strength in ((math.inf, 0), (6, -0.1), (6, math.inf)):
        try:
            chemistry.acid_proton_equivalents(pH, strength, hcl)
        except ValueError:
            invalid_errors.append(True)
    passed &= check(len(invalid_errors) == len(invalid_acids) + 3
                    and all(invalid_errors),
                    "invalid acid-chain fields, pH, and ionic strength fail clearly")

    h2_molarity = stock_properties[1].molarity
    h3_molarity = stock_properties[2].molarity
    zero_dose = chemistry.acid_reference_dose(0.0, 1.0, h2so4, 6.0, 0.01,
                                               h2_molarity)
    batch_demand = np.array([0.0, 0.002, 0.0, 0.004])
    batch_strength = np.array([0.0, 0.005, 0.015, 0.025])
    batch_dose = chemistry.acid_reference_dose_batch(
        batch_demand, 1.0, h2so4, 6.0, batch_strength, h2_molarity)
    scalar_dose = np.array([
        chemistry.acid_reference_dose(demand, 1.0, h2so4, 6.0, strength,
                                      h2_molarity)
        for demand, strength in zip(batch_demand, batch_strength)])
    rng_acid = np.random.default_rng(74)
    random_strength = rng_acid.uniform(0, 0.05, 40)
    random_demand = rng_acid.uniform(0, 0.02, 40)
    random_batch = chemistry.acid_reference_dose_batch(
        random_demand, 1.0, h3po4, 6.0, random_strength, h3_molarity)
    random_scalar = np.array([
        chemistry.acid_reference_dose(demand, 1.0, h3po4, 6.0, strength,
                                      h3_molarity)
        for demand, strength in zip(random_demand, random_strength)])
    passed &= check(zero_dose == 0.0 and np.all(np.isfinite(batch_dose))
                    and np.array_equal(batch_dose[[0, 2]], np.zeros(2))
                    and close(batch_dose, scalar_dose)
                    and close(random_batch, random_scalar, rel=1e-9),
                    "acid dose zero-demand and scalar/batch equivalence")

    production_acids = (hcl, h2so4, h3po4)
    passed &= check(all("acid_speciation" in chem
                        and "correction_form" not in chem
                        and "Ka" not in chem
                        and "molar_mass" not in chem
                        for chem in production_acids),
                    "production acid data has explicit chains and no legacy tags")

    acid_fixture = json.loads(Path(
        "tests/fixtures/issue74-phreeqc-reference.json").read_text())
    fixture_tolerance = acid_fixture["tolerance_relative"]
    for family, acid in (("sulfate", h2so4), ("phosphate", h3po4)):
        for row in acid_fixture[family]:
            got = chemistry.acid_proton_equivalents(
                row["pH"], row["ionic_strength"], acid)
            passed &= check(close(got, row["mean_release"],
                                  # Davies is intentionally a simplified
                                  # family model; the low-pH sulfate fixture
                                  # includes PHREEQC complexes not carried
                                  # here, so its stated family tolerance is
                                  # 2.5%.  The other retained families use
                                  # the fixture's stricter tolerance.
                                  rel=0.025 if family == "sulfate"
                                  else fixture_tolerance, abs_=2e-7),
                            f"PHREEQC {family} pH {row['pH']:g} mean release")

    # Spectator electrolyte changes I but cannot change a strong base's
    # stoichiometric equivalents. The full balance now also carries the
    # separately activity-corrected H+/OH- water term.
    koh = {"molar_mass": 56.1056, "proton_form": "direct",
           "ions": [{"count": 1, "charge": 1},
                    {"count": 1, "charge": -1}]}
    nacl = {"molar_mass": 58.44, "proton_form": "other",
            "ions": [{"count": 1, "charge": 1},
                     {"count": 1, "charge": -1}]}
    plain = chemistry.PHBlock(1.0, 6.0)
    salted = chemistry.PHBlock(1.0, 6.0)
    plain.add(56.1056, koh)
    salted.add(56.1056, koh)
    salted.add(5844.0, nacl)
    plain_water = chemistry.water_alkalinity_molar(
        6.0, plain.ionic_strength)
    salted_water = chemistry.water_alkalinity_molar(
        6.0, salted.ionic_strength)
    passed &= check(close(plain.proton_total + plain_water, 1e-3)
                    and close(salted.proton_total + salted_water, 1e-3),
                    "strong-base equivalents ignore spectator electrolyte")

    # Fresh-mix carbonate boundary: mass conservation, equivalent balance,
    # unchanged-water zero demand, CO2/DIC at constant alkalinity, dilution,
    # blending, and activity-aware residual reporting.
    alpha = chemistry.carbonate_fractions(6.0, 0.017)
    passed &= check(close(sum(alpha), 1.0),
                    "carbonate fractions conserve inorganic carbon")

    # The block's ionic strength is the final-state fixed point (#207): the
    # carbonate the water carries adds its own HCO3-, so the hand balance is
    # evaluated at the strength the block reports.
    state = chemistry.carbonate_state(
        hco3_mg_l=12.6, pH=6.3, strength=0.00047)
    block = chemistry.PHBlock(1.0, 6.0)
    block.add_ionic(0.00047 * 2.0)
    block.add_water_carbon(
        hco3_ppm={"low": 12.6, "avg": 12.6, "high": 12.6},
        delivered_litres=1.0,
        carbonate={"initial_pH": {"value": 6.3}},
        source_strength={"low": 0.00047, "avg": 0.00047, "high": 0.00047})
    target = chemistry.carbonate_fractions(6.0, block.ionic_strength)
    hand_demand = (state["alkalinity_eq_l"]
                   - state["dic_mol_l"] * (target[1] + 2 * target[2])
                   - chemistry.water_alkalinity_molar(6.0, block.ionic_strength))
    passed &= check(close(block.proton_total, hand_demand),
                    "fresh-mix carbonate acid-equivalent balance")

    # An unchanged source water has no demand when its state is resolved at
    # the block's own final strength (iterated to the fixed point).
    source = 0.0
    for _ in range(8):
        unchanged = chemistry.PHBlock(1.0, 6.3)
        unchanged.add_water_carbon(
            hco3_ppm={"low": 12.6, "avg": 12.6, "high": 12.6},
            delivered_litres=1.0,
            carbonate={"initial_pH": {"value": 6.3}},
            source_strength={"low": source, "avg": source, "high": source})
        source = unchanged.ionic_strength
    passed &= check(close(unchanged.proton_total, 0.0, abs_=1e-12),
                    "unchanged source-water pH has zero carbonate demand")

    low_co2 = chemistry.carbonate_state(
        hco3_mg_l=0.0, pH=7.0, strength=0.0,
        alkalinity_mg_l_as_caco3=20.0)
    high_co2 = chemistry.carbonate_state(
        hco3_mg_l=0.0, pH=5.5, strength=0.0,
        alkalinity_mg_l_as_caco3=20.0)
    passed &= check(close(low_co2["alkalinity_eq_l"],
                          high_co2["alkalinity_eq_l"])
                    and high_co2["dic_mol_l"] > low_co2["dic_mol_l"],
                    "CO2 changes DIC at constant measured alkalinity")

    concentrated = chemistry.PHBlock(1.0, 6.0)
    diluted = chemistry.PHBlock(2.0, 6.0)
    water_args = dict(
        hco3_ppm={"low": 20.0, "avg": 20.0, "high": 20.0},
        delivered_litres=1.0,
        carbonate={"initial_pH": {"value": 6.5}},
        source_strength={"low": 0.0, "avg": 0.0, "high": 0.0})
    concentrated.add_water_carbon(**water_args)
    diluted.add_water_carbon(**water_args)
    # Halving the concentration also moves the final ionic strength (the
    # carbonate species are part of it, #207), so the residual halves to
    # within the activity shift (0.2 % at I = 1e-4), not exactly.
    passed &= check(close(diluted.hco3_residual["avg"],
                          concentrated.hco3_residual["avg"] / 2.0, rel=5e-3),
                    "carbonate residual concentration follows dilution")

    blend = chemistry.PHBlock(2.0, 6.0)
    blend.add_water_carbon(**water_args)
    blend.add_water_carbon(**water_args)
    double = chemistry.PHBlock(2.0, 6.0)
    double_args = dict(water_args, delivered_litres=2.0)
    double.add_water_carbon(**double_args)
    passed &= check(close(blend.proton_total, double.proton_total)
                    and close(blend.hco3_residual["avg"],
                              double.hco3_residual["avg"]),
                    "water blending is additive")

    acid_only = chemistry.PHBlock(2.0, 6.0)
    acid_only.add_water_carbon(**water_args, include_in_acid=True,
                               include_in_buffer=False)
    buffer_only = chemistry.PHBlock(2.0, 6.0)
    buffer_only.add_water_carbon(**water_args, include_in_acid=False,
                                 include_in_buffer=True)
    passed &= check(acid_only.proton_total != 0.0
                    and acid_only.hco3_residual["avg"] == 0.0
                    and close(buffer_only.proton_total,
                              -chemistry.water_alkalinity_molar(
                                  6.0, buffer_only.ionic_strength) * 2.0)
                    and buffer_only.hco3_residual["avg"] > 0.0,
                    "acid and buffer supplementary-water switches are independent")

    ideal_residual = chemistry.PHBlock(1.0, 6.0)
    active_residual = chemistry.PHBlock(1.0, 6.0)
    ideal_residual.add_water_carbon(**water_args)
    active_residual.add_ionic(0.04)
    active_residual.add_water_carbon(**water_args)
    passed &= check(not close(ideal_residual.hco3_residual["avg"],
                              active_residual.hco3_residual["avg"]),
                    "residual HCO3 uses activity-corrected target speciation")

    air_dic = chemistry.atmospheric_carbonate_dic_molar(6.0, 0.017)
    air_alpha = chemistry.carbonate_fractions(6.0, 0.017)
    air_co2 = (chemistry.CO2_HENRY_MOLAR_PER_ATM_25C
               * chemistry.ATMOSPHERIC_CO2_MOLE_FRACTION)
    passed &= check(close(air_dic * air_alpha[0], air_co2)
                    and air_dic > air_co2,
                    "open-air carbonate endpoint obeys Henry's law")

    exchange = chemistry.PHBlock(1.0, 6.0)
    exchange.add_water_carbon(**water_args)
    exchange_demands = list(exchange.co2_exchange_sensitivity.values())
    old_zero_carbon_limit = (
        exchange._carbonate_dic["avg"]
        * exchange._carbonate_target()[3])
    passed &= check(
        exchange_demands == sorted(exchange_demands)
        and close(exchange.co2_exchange_extra(0.0), 0.0)
        and exchange.co2_exchange_extra(1.0) < old_zero_carbon_limit,
        "CO2 exchange sensitivity runs monotonically to finite air equilibrium")
    passed &= check(
        exchange.co2_exchange_extra(1.0, 1500e-6)
        < exchange.co2_exchange_extra(1.0, 425.6e-6),
        "higher ambient CO2 leaves more DIC and reduces degassing demand")
    passed &= check(chemistry.PHBlock(1.0, 6.0).co2_exchange_extra(1.0) < 0,
                    "open-air endpoint allows CO2 absorption when DIC is low")
    try:
        exchange.co2_exchange_extra(1.01)
    except ValueError:
        invalid_exchange_rejected = True
    else:
        invalid_exchange_rejected = False
    passed &= check(invalid_exchange_rejected,
                    "CO2 exchange fraction rejects values outside zero to one")

    production_exchange = chemistry.PHBlock(1.0, 6.0,
                                             co2_exchange_fraction=0.90)
    production_exchange.add_water_carbon(**water_args)
    open_exchange = chemistry.PHBlock(1.0, 6.0,
                                       co2_exchange_fraction=1.0)
    open_exchange.add_water_carbon(**water_args)
    passed &= check(
        close(production_exchange.proton_total,
              production_exchange.fresh_proton_total
              + production_exchange.co2_exchange_contribution)
        and close(production_exchange.co2_exchange_contribution,
                  0.90 * production_exchange.co2_exchange_extra(1.0))
        and production_exchange.fresh_demand < production_exchange.demand
        and production_exchange.hco3_residual["avg"]
        > open_exchange.hco3_residual["avg"],
        "production CO2 fraction interpolates demand and residual carbon")

    inferred_state = chemistry.carbonate_state(
        hco3_mg_l=12.6, pH=6.3, strength=0.0,
        inferred_alkalinity_mg_l_as_caco3=20.0)
    measured_state = chemistry.carbonate_state(
        hco3_mg_l=12.6, pH=6.3, strength=0.0,
        alkalinity_mg_l_as_caco3=10.0,
        inferred_alkalinity_mg_l_as_caco3=20.0)
    passed &= check(inferred_state["basis"] == "inferred_alkalinity"
                    and measured_state["basis"] == "measured_alkalinity"
                    and measured_state["alkalinity_eq_l"]
                    < inferred_state["alkalinity_eq_l"],
                    "measured alkalinity takes precedence over inferred basis")

    liquid_records = {
        slug: product(slug)["chemistry"]["blend_titration"]
        for slug in ("resinator", "floranova-grow", "floranova-bloom",
                     "foliage-pro")
    }
    resinator_curve = [
        chemistry.blend_titration_contribution(
            1.0, liquid_records["resinator"], pH, 0.017, "mL") * 1000.0
        for pH in (4.5, 6.0, 8.0)]
    liquid_scalar = chemistry.blend_titration_contribution(
        1.2, liquid_records["floranova-bloom"], 6.0, 0.02, "mL")
    liquid_batch = chemistry.blend_titration_contribution_batch(
        np.array([1.2]), liquid_records["floranova-bloom"], 6.0,
        np.array([0.02]), "mL")[0]
    passed &= check(close(resinator_curve,
                          [0.847, 0.746, -0.213], rel=0.015)
                    and all(chemistry.blend_titration_in_range(
                            liquid_records["resinator"], pH)
                            for pH in (4.5, 6.0, 8.0))
                    and not chemistry.blend_titration_in_range(
                        liquid_records["resinator"], 4.49)
                    and close(liquid_scalar, liquid_batch)
                    and liquid_records["floranova-grow"]["included"]
                    and liquid_records["foliage-pro"]["included"],
                    "provisional liquid curves are signed, bounded, and batched")

    # Issue #154 follow-up: every formerly excluded blend now carries an
    # explicitly provisional record.  These are regression values for the
    # documented central assumptions, not claims of a measured titration.
    provisional_records = {
        "Si Tech": (product("si-tech"), "mL", [5.628, 5.628, 5.580]),
        "BioThrive Grow": (product("biothrive-grow"), "mL",
                            [-0.324, -0.352, -0.618]),
        "BioThrive Bloom": (product("biothrive-bloom"), "mL",
                             [-0.633, -0.689, -1.207]),
        "FloraGro": (product("floragro"), "mL", [0.319, 0.269, 0.058]),
        "Cal Mag": (product("cal-mag"), "mL", [0.0, 0.0, 0.0]),
        "Expert Plant Food": (product("expert-plant-food"), "mg",
                                [-0.563, -0.663, -1.701]),
        "MaxiBloom": (product("maxibloom"), "mg", [0.091, -0.095, -1.842]),
    }
    provisional_ok = True
    for name, (data, unit, expected) in provisional_records.items():
        record = data["chemistry"]["blend_titration"]
        dose = 1.0 if unit == "mL" else 1000.0
        scalar = [chemistry.blend_titration_contribution(
            dose, record, pH, 0.02, unit) * 1000.0
            for pH in (4.5, 6.0, 8.0)]
        batch = [chemistry.blend_titration_contribution_batch(
            np.array([dose]), record, pH, np.array([0.02]), unit)[0] * 1000.0
            for pH in (4.5, 6.0, 8.0)]
        provisional_ok &= (
            record["included"]
            and record["status"] == "provisional_inferred"
            and record["valid_target_pH"] == {"min": 4.5, "max": 8.0}
            and close(scalar, expected, rel=0.015)
            and close(scalar, batch)
            and all(chemistry.blend_titration_in_range(record, pH)
                    for pH in (4.5, 6.0, 8.0))
            and not chemistry.blend_titration_in_range(record, 4.49))
    passed &= check(provisional_ok,
                    "all provisional blend curves are pH-bounded and batched")

    # Bottle-specific #154: the central curve must lie halfway between
    # independently assembled all-MAP and all-DAP reagent inventories.
    # Label percentages are scenario inventories, not measured assays.
    maxi = product("maxibloom")
    maxi_record = maxi["chemistry"]["blend_titration"]
    maxi_phosphate = next(s for s in maxi_record["species"] if s["name"] == "phosphate")
    maxi_ammonium = next(s for s in maxi_record["species"] if s["name"] == "ammonium")
    phosphate_mol = maxi["composition"]["P"] / 30.973762
    ammonium_mol = maxi["composition"]["NH4"] / 14.0067
    mkp_series = dict(maxi_phosphate["proton_series"], reference_bound_protons=2)
    dap_series = dict(mkp_series, reference_bound_protons=1)
    maxi_endpoint_ok = True
    for pH in (4.5, 6.0, 8.0):
        for strength in (0.0, 0.01, 0.02, 0.1):
            ammonium_term = series_contribution(
                ammonium_mol, maxi_ammonium["proton_series"], pH, strength)
            all_map = series_contribution(phosphate_mol, mkp_series, pH, strength) + ammonium_term
            dap_mol = ammonium_mol / 2
            all_dap = (series_contribution(phosphate_mol - dap_mol, mkp_series, pH, strength)
                       + series_contribution(dap_mol, dap_series, pH, strength)
                       + ammonium_term)
            central = chemistry.blend_titration_contribution(1000, maxi_record, pH, strength, "mg")
            maxi_endpoint_ok &= close(central, (all_map + all_dap) / 2)
    passed &= check(maxi_endpoint_ok,
                    "MaxiBloom central curve matches neutral MAP/DAP reagent midpoint")
    passed &= check(
        close(maxi["composition"]["S"], 0.04)
        and maxi["composition"]["Mg"] / 24.305 * 32.06 > maxi["composition"]["S"]
        and maxi["composition_high"] is None
        and maxi_record["status"] == "provisional_inferred",
        "MaxiBloom composition keeps the label S (floor deferred to #198) without inventing an assay ceiling")
    resinator = product("resinator")
    density = resinator["density_g_ml"]
    phosphate_ml = liquid_records["resinator"]["species"][0]["moles_per_ml"]
    passed &= check(
        close(density, 2.62 * 453.59237 / 1000)
        # Preserve the legacy inventory's ~6.5e-11 relative rounding while
        # checking that the density update introduced no mass-basis drift.
        and close(phosphate_ml / density, resinator["composition"]["P"] / 30.973762,
                  rel=1e-9),
        "Resinator net-label density and per-mL phosphate inventory share the same mass basis")

    expert = product("expert-plant-food")
    cal_mag = product("cal-mag")
    si_tech = product("si-tech")
    # Label percentages are rounded.  Verify both the exact stored central
    # values and that the source-only reconstructions remain within half a
    # displayed percentage point (rather than treating an inferred digit as
    # a new guarantee).
    ammonium_sulfate_s = 0.035 * 32.06 / (2.0 * 14.0067)
    calcium_nitrate = 0.038309
    calcium_nitrate_ca = calcium_nitrate * 40.078 / 164.0854
    calcium_chloride = (0.032 - calcium_nitrate_ca) / (40.078 / 110.984)
    cal_mag_cl_from_label = calcium_chloride * (2.0 * 35.453 / 110.984)
    passed &= check(
        close(expert["composition"]["S"], 0.04005583)
        and close(expert["composition"]["Cl"], 0.10044804)
        and close(ammonium_sulfate_s, expert["composition"]["S"], rel=1e-6)
        and 0.08046 <= expert["composition"]["Cl"] <= 0.12043
        and {"S", "Cl"}.issubset(expert["composition"])
        and close(cal_mag["composition"]["Cl"], 0.04005666)
        and abs(cal_mag_cl_from_label - cal_mag["composition"]["Cl"]) < 0.0001
        and 0.0315 <= calcium_nitrate_ca + calcium_chloride * (40.078 / 110.984) <= 0.0325
        and si_tech["purity"] == 1
        and "uses_purity" not in si_tech["anchor"]
        and close(si_tech["density_g_ml"], 1.484),
        "label-preserving Expert, Cal Mag, and Si Tech data reconstructions")

    invalid_purity = dict(si_tech, purity=1.01)
    try:
        Formulation.load(data_dir())._build_product(invalid_purity)
        purity_rejected = False
    except ValueError as exc:
        purity_rejected = "purity" in str(exc)
    passed &= check(purity_rejected,
                    "numeric product purity rejects concentration factors above one")

    # Issue #154: mg-dosed solids share the same machinery on a mol/g basis
    # (`unit="mg"`, converted to grams internally) -- Orchid Food is the one
    # included solid record so far.
    orchid_record = product("orchid-food")["chemistry"]["blend_titration"]
    orchid_mg_scalar = chemistry.blend_titration_contribution(
        900.0, orchid_record, 6.0, 0.0, "mg")
    orchid_mg_batch = chemistry.blend_titration_contribution_batch(
        np.array([900.0]), orchid_record, 6.0, np.array([0.0]), "mg")[0]
    passed &= check(
        orchid_record["included"]
        and close(orchid_mg_scalar, orchid_mg_batch)
        and orchid_mg_scalar < 0,
        "mg-dosed blend titration (Orchid Food) matches its mL sibling's shape")

    # Issue #165: a marked carbonate blend species is still a normal coupled
    # proton series for direct callers, while PHBlock routes its conserved
    # carbon through the full DIC/alkalinity/CO2 boundary exactly once.
    carbonate_species = {
        "name": "display name is not dispatch",
        "type": "carbonate",
        "moles_per_ml": 0.001,
        "proton_series": {
            "Ka": list(chemistry.CARBONATE_KA),
            "charges": list(chemistry.CARBONATE_SERIES_CHARGES),
            "reference_bound_protons": 0.0,
        },
    }
    carbonate_record = {"included": True, "species": [carbonate_species]}
    carbonate_mixed = deepcopy(carbonate_record)
    carbonate_mixed["species"].append({
        "name": "ordinary phosphate",
        "moles_per_ml": 0.0005,
        "proton_series": {
            "Ka": [0.00711, 6.32e-8, 4.49e-13],
            "charges": [0, -1, -2, -3],
            "reference_bound_protons": 2.0,
        },
    })
    mixed_scalar = chemistry.blend_titration_contribution(
        1.0, carbonate_mixed, 6.0, 0.02, "mL")
    mixed_batch = chemistry.blend_titration_contribution_batch(
        np.array([0.0, 1.0]), carbonate_mixed, 6.0,
        np.array([0.0, 0.02]), "mL")
    carbonate_batch = chemistry.PHBlockBatch(1.0, 6.0, 2,
                                               co2_exchange_fraction=0.5)
    carbonate_batch.ionic_total = np.array([0.0, 0.04])
    carbonate_batch.add_blend_titration(np.array([0.0, 1.0]),
                                         carbonate_mixed, "mL")
    carbonate_scalar = chemistry.PHBlock(1.0, 6.0,
                                          co2_exchange_fraction=0.5)
    carbonate_scalar.ionic_total = 0.04
    carbonate_scalar.add_blend_titration(1.0, carbonate_mixed, "mL",
                                          label="Synthetic blend")
    # The final-state strength includes the blend's carbonate species
    # (#207), so the attributed share is the contribution at that strength.
    mixed_final = chemistry.blend_titration_contribution(
        1.0, carbonate_mixed, 6.0, carbonate_scalar.ionic_strength, "mL",
        carbonate_scalar.ion_pairs)
    passed &= check(
        chemistry.CARBONATE_PKA1 == HCO3_PKA == 6.35
        and chemistry.CARBONATE_PKA2 == 10.33
        and close(mixed_scalar, mixed_batch[1])
        and mixed_batch[0] == 0.0
        and close(carbonate_scalar.fresh_proton_total,
                  carbonate_batch.fresh_proton_total[1])
        and close(carbonate_scalar.proton_total,
                  carbonate_batch.proton_total[1])
        and carbonate_scalar.hco3_residual["avg"] > 0
        and carbonate_scalar.co2_exchange_contribution > 0
        and close(carbonate_scalar.proton_sources["Synthetic blend"],
                  mixed_final),
        "blend carbonate is canonical, batched, attributed, and counted once")

    # Exercise Formulation._add_dosed/_add_dosed_batch, not merely PHBlock:
    # FloraGro is a convenient disabled liquid shell, but receives only this
    # synthetic test inventory -- its real record remains excluded.
    integration = Formulation.load(data_dir())
    flora = integration.by_name["FloraGro"]
    integration.parameter_set.pin(flora.enable_parameter, True)
    flora.chemistry["blend_titration"] = dict(carbonate_record,
                                               basis="synthetic test only")
    integration_vector = integration.initial_vector()
    flora_index = [product.name for product in integration.free_products()].index(
        "FloraGro")
    integration_vector[flora_index] = 1.0
    integration_scalar = integration.evaluate(integration_vector)
    integration_batch = integration.evaluate_batch(
        np.array([integration_vector])).row(0)
    passed &= check(
        integration_scalar.doses["FloraGro"] > 0
        and integration_scalar.inferred_titration["FloraGro"]["basis"]
        == "synthetic test only"
        and integration_scalar.co2_exchange_contribution > 0
        and integration_scalar.demand > integration_scalar.fresh_demand
        and close(integration_scalar.doses["FloraGro"],
                  integration_batch.doses["FloraGro"])
        and close(integration_scalar.hco3_residual["avg"],
                  integration_batch.hco3_residual["avg"]),
        "Formulation routes blend carbonate through scalar and batch DIC")

    invalid_carbonate = [
        {"type": "carbonate", "moles_per_ml": 0.001},
        dict(carbonate_species, type="unknown"),
        dict(carbonate_species, proton_series={
            "Ka": [1e-6, chemistry.CARBONATE_KA[1]],
            "charges": [0, -1, -2], "reference_bound_protons": 0}),
        dict(carbonate_species, proton_series={
            "Ka": list(chemistry.CARBONATE_KA),
            "charges": [0, -1, -1], "reference_bound_protons": 0}),
    ]
    carbonate_rejected = []
    for species in invalid_carbonate:
        try:
            chemistry.blend_titration_contribution(
                1.0, {"included": True, "species": [species]}, 6.0, 0.0,
                "mL")
        except ValueError:
            carbonate_rejected.append(True)
    passed &= check(len(carbonate_rejected) == len(invalid_carbonate),
                    "invalid carbonate blend-species shapes fail clearly")

    issue165_fixture = json.loads(Path(
        "tests/fixtures/issue165-phreeqc-reference.json").read_text())
    for row in issue165_fixture["cases"]:
        for reference, label in ((0.0, "carbonate"), (1.0, "bicarbonate")):
            record = deepcopy(carbonate_record)
            record["species"][0]["proton_series"][
                "reference_bound_protons"] = reference
            direct = chemistry.blend_titration_contribution(
                1.0, record, row["target_pH"], row["target_strength"], "mL")
            block = chemistry.PHBlock(1.0, row["target_pH"])
            block.ionic_total = row["target_strength"] * 2.0
            block.add_blend_titration(1.0, record, "mL", label=label)
            expected_direct = ((2.0 - reference) * row["phreeqc_dic_mol_l"]
                               - row["phreeqc_carbonate_alkalinity_eq_l"])
            expected_block = (expected_direct
                              - row["phreeqc_water_alkalinity_eq_l"])
            passed &= check(
                close(direct, expected_direct,
                      rel=issue165_fixture["tolerance_relative"],
                      abs_=1.1e-5)
                and close(block.fresh_proton_total, expected_block,
                          rel=issue165_fixture["tolerance_relative"],
                          abs_=1.1e-5),
                f"PHREEQC blend {label} {row['name']}")

    # Issue #154: every included record's phosphate reference_bound_protons
    # is reproducible from the record's own label composition under the
    # documented macro-ion charge balance (declared cations K+/Ca2+/Mg2+/
    # Na+/NH4+ against declared anions NO3-/SO4(2-)/Cl-, residual assigned
    # to phosphate) -- the auditability the estimates were built to have,
    # not a one-off derivation that can't be checked later.
    def charge_balance_reference(composition: dict) -> float:
        mm = {"K": 39.0983, "Ca": 40.078, "Mg": 24.305, "Na": 22.990,
              "N": 14.0067, "S": 32.06, "Cl": 35.453, "P": 30.973762}
        cations = (composition.get("K", 0.0) / mm["K"]
                   + 2 * composition.get("Ca", 0.0) / mm["Ca"]
                   + 2 * composition.get("Mg", 0.0) / mm["Mg"]
                   + composition.get("Na", 0.0) / mm["Na"]
                   + composition.get("NH4", 0.0) / mm["N"])
        anions = (composition.get("NO3", 0.0) / mm["N"]
                  + 2 * composition.get("S", 0.0) / mm["S"]
                  + composition.get("Cl", 0.0) / mm["Cl"])
        phosphate = composition.get("P", 0.0) / mm["P"]
        return 3.0 - (cations - anions) / phosphate

    for slug in ("resinator", "floranova-grow", "floranova-bloom",
                "orchid-food"):
        data = product(slug)
        got = charge_balance_reference(data["composition"])
        shipped = next(
            species["proton_series"]["reference_bound_protons"]
            for species in data["chemistry"]["blend_titration"]["species"]
            if species["name"] == "phosphate")
        passed &= check(
            close(got, shipped, rel=1e-6),
            f"{slug}'s reference_bound_protons reproduces from its composition")

    # Foliage Pro ships the sourced value (2.000, from the label's
    # derived-from naming MAP/MKP as its only phosphate sources) rather than
    # this residual -- the two are corroborating, not identical.  Issue
    # #155 completed the modeled label composition, which reproducibly
    # moved the residual to 2.0832011126 (4.16% above the sourced value).
    foliage_residual = charge_balance_reference(
        product("foliage-pro")["composition"])
    passed &= check(
        close(foliage_residual, 2.0832011126373686, rel=1e-10),
        "Foliage Pro's complete label composition reproduces its "
        "charge-balance residual")
    passed &= check(
        abs(foliage_residual - 2.0) / 2.0 <= 0.05,
        "Foliage Pro's sourced reference (2.000) agrees with its own "
        "composition's charge-balance residual within 5%")

    # Issue #158: a cheap plausibility screen, worth running on any included
    # blend_titration record -- bisect each record's own phosphate
    # proton_series for the pH at which its average bound-proton count equals
    # its own reference_bound_protons ("self-pH"). This surfaces an outlier a
    # bare residual number doesn't visibly flag; the bound here is a wide
    # physical sanity range, not a plausibility judgment, since a genuinely
    # low or high self-pH can be a legitimate feature of one concentrate's
    # formulation (per #158's finding for FloraNova Grow) rather than a data
    # error.
    for slug in ("resinator", "floranova-grow", "orchid-food",
                 "floranova-bloom", "foliage-pro"):
        data = product(slug)
        phosphate_series = next(
            species["proton_series"]
            for species in data["chemistry"]["blend_titration"]["species"]
            if species["name"] == "phosphate")
        self_ph = phosphate_self_ph(phosphate_series)
        passed &= check(
            0.0 < self_ph < 14.0,
            f"{slug}'s phosphate self-pH ({self_ph:.2f}) is in a physically "
            "sane range")

    carbonate_fixture = json.loads(Path(
        "tests/fixtures/interim-carbonate-phreeqc-reference.json").read_text())
    for row in carbonate_fixture["cases"]:
        initial = chemistry.carbonate_state(
            hco3_mg_l=row["hco3_mg_l"], pH=row["initial_pH"],
            strength=row["initial_strength"])
        _, alpha1, alpha2 = chemistry.carbonate_fractions(
            row["target_pH"], row["target_strength"])
        demand = (initial["alkalinity_eq_l"]
                  - initial["dic_mol_l"] * (alpha1 + 2.0 * alpha2)
                  - chemistry.water_alkalinity_molar(
                      row["target_pH"], row["target_strength"]))
        passed &= check(
            close(demand, row["phreeqc_acid_demand_eq_l"],
                  rel=carbonate_fixture["tolerance_relative"])
            and close(alpha1, row["phreeqc_target_hco3_fraction"],
                      rel=carbonate_fixture["tolerance_relative"]),
            f"PHREEQC carbonate-only {row['name']}")

    acidic = chemistry.PHBlock(1.0, 12.0)
    acidic.add(80.043, {
        "molar_mass": 80.043,
        "proton_components": [NH4],
        "ions": [{"count": 1, "charge": 1},
                 {"count": 1, "charge": -1}],
    })
    passed &= check(acidic.proton_total < 0 and acidic.demand == 0,
                    "negative balance clamps acid demand to zero")

    rng = np.random.default_rng(71)
    doses = rng.uniform(0, 2000, 40)
    salts = rng.uniform(0, 5000, 40)
    chem = {
        "molar_mass": 115.025,
        "fraction": 0.95,
        "proton_components": [NH4, H2PO4],
        "ions": [{"count": 1, "charge": 1},
                 {"count": 1, "charge": -1}],
    }
    batch = chemistry.PHBlockBatch(18.92705, 6.0, len(doses))
    batch.add(doses, chem)
    batch.add(salts, nacl)
    scalar_total = []
    scalar_demand = []
    for dose, salt in zip(doses, salts):
        block = chemistry.PHBlock(18.92705, 6.0)
        block.add(float(dose), chem)
        block.add(float(salt), nacl)
        scalar_total.append(block.proton_total)
        scalar_demand.append(block.demand)
    passed &= check(close(batch.proton_total, scalar_total)
                    and close(batch.demand, scalar_demand),
                    "scalar/batch component equivalence")

    fixture = json.loads(Path(
        "tests/fixtures/issue71-phreeqc-reference.json").read_text())
    for family, component in (("ammonium", NH4),
                              ("phosphate", H2PO4)):
        for row in fixture[family]:
            got = 1 + contribution(
                1.0, [component], pH=row["pH"],
                strength=row["ionic_strength"])
            passed &= check(close(got, row["protonated_fraction"],
                                  rel=2e-2, abs_=2e-7),
                            f"PHREEQC {family} pH {row['pH']:g}")

    # Issue #73: borax's proton_component (see phreeqc-pipeline/, the
    # PHREEQC_PIPELINE.md-documented toolchain, and this fixture's own
    # "note" field for why the tolerance is much tighter here than the
    # ammonium/phosphate checks above -- both sides use the identical Ka).
    borate_fixture = json.loads(Path(
        "tests/fixtures/issue73-phreeqc-borate-reference.json").read_text())
    borate_tolerance = borate_fixture["tolerance_relative"]
    for row in borate_fixture["borate"]:
        got = 0.5 + contribution(
            1.0, [BORATE], pH=row["pH"],
            strength=row["ionic_strength"]) / BORATE["count"]
        passed &= check(close(got, row["protonated_fraction"],
                              rel=borate_tolerance, abs_=2e-7),
                        f"PHREEQC borate pH {row['pH']:g}")

    # Issue #84: electroneutrality is the one constraint a reported water
    # analysis cannot trade away, which makes it the cheapest screen there is
    # for a column that is not what it claims to be. It is what caught RO
    # H2O's bicarbonate figure standing for dissolved CO2 rather than
    # alkalinity -- that one missed by ~93%, against a few percent for the
    # analyses that are sound. The 8% tolerance is set from the worst honest
    # residual among the shipped waters, loose enough not to fire on an
    # honest analysis and far tighter than a mislabelled column can slip
    # through.
    # Issue #84: fertz's analytical water ionic strength against PHREEQC's
    # speciated MU for the same analyses (see phreeqc-pipeline/ and this
    # fixture's own "note" for why the tolerance is loose here and tight for
    # the borate check above -- these are two different quantities, and the
    # gap between them is what the fixture records).
    water_fixture = json.loads(Path(
        "tests/fixtures/issue84-phreeqc-water-ionic-reference.json").read_text())
    water_tolerance = water_fixture["tolerance_relative"]
    by_name = {p["name"]: p for p in store.load_spec(data_dir())["products"]}
    for row in water_fixture["waters"]:
        composition = by_name[row["name"]]["composition"]
        got = chemistry.ionic_strength(
            chemistry.water_ionic_contribution(composition, 1.0))
        passed &= check(close(got, row["ionic_strength"],
                              rel=water_tolerance, abs_=1e-9),
                        f"PHREEQC ionic strength {row['name']}")

    spec = store.load_spec(data_dir())
    waters = [p for p in spec["products"] if p.get("kind") == "water"]
    passed &= check(len(waters) >= 3, f"water analyses to screen ({len(waters)})")
    for product in waters:
        base = product["composition"]
        for tag in ("composition_low", "composition", "composition_high"):
            analysis = {**base, **(product.get(tag) or {})}
            cations, anions = chemistry.water_charge_balance(analysis)
            total = cations + anions
            if not total:
                continue  # Rain: deionized, nothing to balance
            residual = (cations - anions) / (total / 2)
            passed &= check(abs(residual) <= 0.08,
                            f"{product['name']} {tag} charge-balances "
                            f"({residual:+.1%})")

    # Issue #197: for a single-compound solid, fraction x mass / molar_mass
    # must reproduce the moles its composition implies for the anchor
    # element (fraction is the species share of the as-sold mass, purity the
    # assay -- never both for one quantity).  Atomic weights as in the model.
    def read(slug):
        return json.loads((data_dir() / "products" / f"{slug}.json").read_text())

    atoms = {"P": 30.974, "Ca": 40.078, "N": 14.007}
    for name, element, per_formula in (
            ("nh4-2hpo4", "P", 1), ("kh2po4", "P", 1), ("nh4h2po4", "P", 1),
            ("ca-prills", "Ca", 1)):
        prod = read(name)
        chem = prod["chemistry"]
        from_comp = prod["composition"][element] / atoms[element]
        from_chem = (chem["fraction"] / chem["molar_mass"]) * per_formula
        passed &= check(close(from_chem, from_comp, rel=5e-3),
                        f"{prod['name']} chemistry.fraction reproduces its "
                        f"{element} moles ({from_chem / from_comp - 1:+.2%})")
    prills = read("ca-prills")
    prills_ions = {ion["charge"]: ion["count"]
                   for ion in prills["chemistry"]["ions"]}
    nh4_per_ca = (prills["composition"]["NH4"] / atoms["N"]
                  / (prills["composition"]["Ca"] / atoms["Ca"]))
    passed &= check(close(prills_ions[1], nh4_per_ca, rel=5e-3)
                    and close(prills_ions[-1], 2 + nh4_per_ca, rel=5e-3),
                    "Ca Prills ions carry the double salt's NH4NO3 share")
    nh4no3 = read("nh4no3")
    passed &= check(close(nh4no3["purity"], 0.98) and nh4no3["chemistry"]["fraction"] == 1
                    and close(nh4no3["composition"]["N"], 2 * atoms["N"] / 80.043,
                              rel=1e-3),
                    "NH4NO3 states its assay once, as purity, on a pure-basis composition")

    passed &= ionic_strength_204_checks(hcl, h2so4, h3po4)
    passed &= ion_pair_205_checks(h2so4, h3po4)

    return 0 if passed else 1


def ionic_strength_204_checks(hcl, h2so4, h3po4) -> bool:
    """Issue #204: blend label ions and the acids' own ions."""
    passed = True
    # Blend ions: fixed charge per nutrient, phosphate at the record's
    # reference bound protons (1.25 -> 25 % H2PO4-, 75 % HPO4 2-).
    record = {"species": [{"moles_per_ml": 1.0, "proton_series": {
        "Ka": [7.11e-3, 6.32e-8, 4.49e-13], "charges": [0, -1, -2, -3],
        "reference_bound_protons": 1.25}}]}
    composition = {"K": 0.039098, "K2O": 0.0471, "Ca": 0.040078,
                   "NO3": 0.014007, "N": 0.05, "Urea": 0.02, "Fe": 0.001,
                   "P": 0.030974, "P2O5": 0.07}
    # Fe 0.001 g/g counts as Fe2+ (#209).
    iron = 0.001 / 55.845
    listed, net = chemistry.blend_listed_ions(composition, record)
    expected = 1e-3 * (1 + 4 + 1 + (0.25 * 1 + 0.75 * 4)) + 4 * iron
    charge = 1e-3 * (1 + 2 - 1 - (0.25 * 1 + 0.75 * 2)) + 2 * iron
    passed &= check(
        close(listed, expected) and close(net, charge)
        and close(chemistry.blend_listed_ions(composition, None)[0],
                  1e-3 * (1 + 4 + 1 + 1) + 4 * iron)
        and chemistry.blend_ionic_per_gram({"Urea": 0.4, "B": 0.01}, None) == 0,
        "blend ions: fixed nutrient charges, phosphate at its reference state")
    # #209: the charge the listed ions leave open is an unlisted counter-ion
    # at 1 (monovalent) to 2 (divalent) z^2 per equivalent, central 1.5.
    passed &= check(
        close(chemistry.blend_ionic_per_gram(composition, record),
              expected + 1.5 * charge)
        and close(chemistry.blend_ionic_per_gram(composition, record, fill=1.0),
                  expected + charge)
        and close(chemistry.blend_ionic_per_gram(composition, record, fill=2.0),
                  expected + 2 * charge),
        "blend ions: unlisted counter-ion closes the charge balance (#209)")
    # A record's hydroxide and carbonate are not unlisted ions: Ca(OH)2 per
    # mL at density 2, and K2CO3 per gram, both leave zero net charge.
    hydroxide = {"species": [{"moles_per_ml": 4e-3, "proton_form": "direct"}]}
    carbonate = {"species": [{"moles_per_g": 0.5e-3, "proton_series": {
        "Ka": [4.47e-7, 4.68e-11], "charges": [0, -1, -2],
        "reference_bound_protons": 0}}]}
    lime, lime_net = chemistry.blend_listed_ions(
        {"Ca": 0.040078}, hydroxide, density_g_ml=2.0)
    potash, potash_net = chemistry.blend_listed_ions(
        {"K": 0.039098}, carbonate)
    passed &= check(
        close(lime, 4e-3) and abs(lime_net) < 1e-15
        and close(potash, 1e-3) and abs(potash_net) < 1e-15
        and close(chemistry.blend_ionic_per_gram({"Ca": 0.040078}, hydroxide,
                                                 2.0), 4e-3),
        "blend ions: record hydroxide and carbonate are not filled (#209)")

    strengths = np.array([0.0, 0.005, 0.02])
    sulfate = chemistry.acid_ionic_per_mole(6.0, strengths, h2so4)
    phosphate = chemistry.acid_ionic_per_mole(6.0, strengths, h3po4)
    fractions = chemistry._acid_state_fractions(
        6.0, np.asarray(0.005), chemistry._acid_speciation(h3po4)[1])
    passed &= check(
        chemistry.acid_ionic_per_mole(6.0, 0.01, hcl) == 1.0
        and np.all((sulfate > 3.99) & (sulfate <= 4.0))
        and np.all((phosphate > 1.0) & (phosphate < 1.5))
        and close(phosphate[1], fractions[1] + 4 * fractions[2]
                  + 9 * fractions[3])
        and close(sulfate[2], chemistry.acid_ionic_per_mole(6.0, 0.02, h2so4))
        and close(phosphate[2], chemistry.acid_ionic_per_mole(6.0, 0.02, h3po4)),
        "acid ions: z^2 per mole follows the target-pH speciation, "
        "scalar == batch")
    ph_down = json.loads((data_dir() / "products" / "ph-down.json").read_text())[
        "chemistry"]
    ratio = ph_down["secondary_acid_components"][0]["count"]
    extra = (chemistry.acid_ionic_per_mole(6.0, 0.005, ph_down)
             - chemistry.acid_ionic_per_mole(6.0, 0.005, h3po4))
    passed &= check(2 * ratio < extra < 2.5 * ratio,
                    "ph Down adds its MAP share's NH4+ and phosphate ions")

    # Saved recipe: every dosed blend and acid has an ionic row, and the
    # final acid dose is sized once at the ionic strength those rows give.
    from fertz.recipes import chain_for_layers
    formulation = Formulation.load(data_dir(), overrides=chain_for_layers(
        data_dir(), ["LEAFY", "100"]))
    result = formulation.evaluate(formulation.initial_vector())
    block = formulation.pH_block
    rows = {kwargs["label"]: kwargs["contribution"]
            for method, kwargs in block._calls if method == "add_ionic"}
    dosed = {p.name: p for p in formulation.products
             if result.doses.get(p.name)}
    blends = [p for p in dosed.values() if p.blend_titration]
    acids = [p for p in dosed.values() if p.kind == "acid"]
    passed &= check(
        blends and acids and all(rows.get(p.name, 0) > 0 for p in blends + acids)
        and all(close(rows[p.name], result.doses[p.name]
                      * p.blend_ionic_per_unit / block.volume_l)
                for p in blends),
        "LEAFY-100: each dosed blend and acid contributes an ionic row")
    # The first pass is the block replayed without the acids' ionic and
    # pair rows; the acids are sized at its final-state strength (#207) and
    # their ions enter as added at its as-added strength.
    acid_names = {acid.name for acid in acids}
    first_pass = chemistry.PHBlock(block.volume_l, block.pH,
                                   block.co2_exchange_fraction)
    for method, kwargs in block._calls:
        if kwargs.get("label") in acid_names:
            continue
        getattr(first_pass, method)(**kwargs)
    pre_acid = first_pass.ionic_strength_as_added
    resized = True
    for acid in acids:
        stock = derive_acid_stock(acid.acid_stock)
        share = result.proportions[acid.name]
        first = chemistry.acid_required_moles(
            first_pass.demand, acid.chemistry, 6.0,
            first_pass.ionic_strength, first_pass.ion_pairs) * share
        final = chemistry.acid_required_moles(
            block.demand, acid.chemistry, 6.0, block.ionic_strength,
            block.ion_pairs) * share
        resized &= bool(
            close(rows[acid.name], first * chemistry.acid_ionic_per_mole(
                6.0, pre_acid, acid.chemistry) / block.volume_l, rel=1e-9)
            and close(result.doses[acid.name],
                      final / stock.molarity * 1000.0, rel=1e-9))
    # Window: PHREEQC mu x 0.96-1.16, the width set at #204 (then 0.0125).
    # Re-centred for the #220 step 4 re-solve on the #169 fixture's PHREEQC mu
    # at the recipe's 90 % exchange, 0.01153.
    passed &= check(resized and 0.0111 < block.ionic_strength < 0.0134,
                    "LEAFY-100: acid ions from the pre-acid pass, dose from "
                    f"one resize (I = {block.ionic_strength:.4f}, PHREEQC "
                    "0.0115)")
    return passed


def ion_pair_shares(pH, strength, totals) -> dict:
    """Share of each total in each form, from chemistry.ion_pair_state --
    the quantities the #205 PHREEQC fixture records."""
    state = chemistry.ion_pair_state(
        pH, strength, totals["calcium"], totals["magnesium"],
        totals["sulfate"], totals["phosphate"], totals["carbon"])
    k = {name: 10.0 ** value
         for name, value in chemistry.ION_PAIR_LOG_K.items()}
    g1, g2, g3 = (chemistry.activity_coefficient(strength, z)
                  for z in (1, 2, 3))
    h = 10.0 ** -pH
    p1 = chemistry.PHOSPHATE_KA[0] / (h * g1)
    p2 = p1 * chemistry.PHOSPHATE_KA[1] * g1 / (h * g2)
    p3 = p2 * chemistry.PHOSPHATE_KA[2] * g2 / (h * g3)
    phosphate = 1.0 + p1 * state.h2po4 + p2 * state.hpo4 + p3
    c1 = chemistry.CARBONATE_KA[0] / (h * g1)
    c2 = c1 * chemistry.CARBONATE_KA[1] * g1 / (h * g2)
    carbon = 1.0 + c1 * state.hco3 + c2
    sulfate_free = 1.0 / (1.0 + g2 ** 2 * (
        k["CaSO4"] * state.calcium + k["MgSO4"] * state.magnesium))
    return {
        "calcium_free": state.calcium / totals["calcium"],
        "magnesium_free": state.magnesium / totals["magnesium"],
        "sulfate_paired": 1.0 - sulfate_free,
        "phosphate_h2po4_pairs": p1 * (state.h2po4 - 1.0) / phosphate,
        "phosphate_hpo4_pairs": p2 * (state.hpo4 - 1.0) / phosphate,
        "phosphate_h2po4_free": p1 / phosphate,
        "phosphate_hpo4_free": p2 / phosphate,
        "carbon_hco3_pairs": c1 * (state.hco3 - 1.0) / carbon,
        "carbon_hco3_free": c1 / carbon,
    }


def ion_pair_205_checks(h2so4, h3po4) -> bool:
    """Issue #205: Ca/Mg ion pairs with phosphate, sulfate and bicarbonate."""
    passed = True
    fixture = json.loads(Path(
        "tests/fixtures/issue205-phreeqc-ion-pairs-reference.json").read_text())

    # The solver against PHREEQC's speciation of three constructed mixes.
    tolerance = fixture["speciation_tolerance_points"] / 100.0
    for case in fixture["speciation"]:
        totals = case["totals_mol_kgw"]
        shares = ion_pair_shares(case["pH"], case["ionic_strength"], totals)
        worst = max(abs(float(shares[key]) - value)
                    for key, value in case["shares"].items())
        passed &= check(worst <= tolerance,
                        f"PHREEQC speciation {case['name']}: worst share "
                        f"difference {worst * 100:.2f} points")

    # The fixed pass count against a converged balance, on the strongest mix.
    strong = fixture["speciation"][-1]
    args = (strong["pH"], strong["ionic_strength"],
            *strong["totals_mol_kgw"].values())
    assert list(strong["totals_mol_kgw"]) == [
        "calcium", "magnesium", "sulfate", "phosphate", "carbon"]
    fixed = chemistry.ion_pair_state(*args)
    passes = chemistry.ION_PAIR_ITERATIONS
    chemistry.ION_PAIR_ITERATIONS = 80
    try:
        converged = chemistry.ion_pair_state(*args)
    finally:
        chemistry.ION_PAIR_ITERATIONS = passes
    passed &= check(
        all(close(a, b, rel=5e-6) for a, b in zip(fixed, converged)),
        f"{passes} passes reproduce the converged pair state to 5e-6")

    # Scalar and array inputs do the same arithmetic.
    column = [np.array([value, 0.0, value / 3.0]) for value in args[2:]]
    array = chemistry.ion_pair_state(
        args[0], np.array([args[1], 0.0, 0.01]), *column)
    passed &= check(
        all(close(a[0], b, rel=1e-13) for a, b in zip(array, fixed))
        and all(float(a[1]) == 1.0 for a in array[:3]),
        "pair state: array row == scalar; no Ca or Mg gives factors of 1")

    # Direction and identity on single rows. Pairs take HPO4 2- more than
    # H2PO4-, so phosphate holds fewer protons; sulfate is not phosphate.
    pairs = chemistry.IonPairs(*(float(value) for value in fixed))
    series = {"Ka": [7.11e-3, 6.32e-8, 4.49e-13], "charges": [0, -1, -2, -3],
              "reference_bound_protons": 2}
    component = {"proton_components": [H2PO4]}
    strength = strong["ionic_strength"]
    series_free = chemistry.proton_contribution(
        None, 1.0, {"proton_series": series}, 6.0, strength)
    series_paired = chemistry.proton_contribution(
        None, 1.0, {"proton_series": series}, 6.0, strength, pairs)
    component_free = chemistry.proton_contribution(
        None, 1.0, component, 6.0, strength)
    component_paired = chemistry.proton_contribution(
        None, 1.0, component, 6.0, strength, pairs)
    sulfate_row = {"proton_components": [SULFATE, THIOSULFATE, NH4, BORATE]}
    silicate = {"proton_series": {
        "Ka": [1.4454e-10, 3.7154e-14], "charges": [0, -1, -2],
        "reference_bound_protons": 1.2}}
    passed &= check(
        series_paired < series_free and component_paired < component_free
        # Expected from the two-state ratio with both factors applied.
        and close(component_paired, 1.0 / (1.0 + (
            6.2e-8 * chemistry.activity_coefficient(strength, -1)
            / (1e-6 * chemistry.activity_coefficient(strength, -2))
            * pairs.hpo4 / pairs.h2po4)) - 1.0)
        and all(chemistry.proton_contribution(None, 1.0, row, 6.0, strength,
                                              pairs)
                == chemistry.proton_contribution(None, 1.0, row, 6.0, strength)
                for row in (sulfate_row, silicate)),
        "pairs lower phosphate's bound protons; sulfate, thiosulfate, "
        "ammonium, borate and silicate rows are untouched")
    strengths = np.array([strength, 0.01])
    array_pairs = chemistry.IonPairs(*(np.array([value, value])
                                       for value in pairs))
    passed &= check(
        close(chemistry.proton_contribution_batch(
            None, np.ones(2), {"proton_series": series}, 6.0, strengths,
            array_pairs)[0], series_paired, rel=1e-12)
        and close(chemistry.proton_contribution_batch(
            None, np.ones(2), component, 6.0, strengths, array_pairs)[0],
            component_paired, rel=1e-12)
        and close(chemistry.acid_proton_equivalents(
            6.0, strengths, h3po4, array_pairs)[0],
            chemistry.acid_proton_equivalents(6.0, strength, h3po4, pairs))
        and chemistry.acid_proton_equivalents(6.0, strength, h3po4, pairs)
        > chemistry.acid_proton_equivalents(6.0, strength, h3po4)
        and chemistry.acid_proton_equivalents(6.0, strength, h2so4, pairs)
        == chemistry.acid_proton_equivalents(6.0, strength, h2so4),
        "pairs: batch row == scalar; phosphoric acid releases more, "
        "sulfuric is unchanged")

    # Bicarbonate pairs widen the middle carbonate fraction only.
    plain = chemistry.carbonate_fractions(6.0, strength)
    paired = chemistry.carbonate_fractions(6.0, strength,
                                           hco3_pairing=pairs.hco3)
    passed &= check(
        close(sum(paired), 1.0) and paired[1] > plain[1]
        and close(paired[1] / paired[0], plain[1] / plain[0] * pairs.hco3)
        and close(paired[2] / paired[0], plain[2] / plain[0]),
        "bicarbonate pairs widen the HCO3 share of DIC")

    # A block without Ca or Mg is the pair-free block; with them the demand
    # falls, and rerun() replays the pair ions.
    def block(calcium):
        b = chemistry.PHBlock(10.0, 6.0, co2_exchange_fraction=0.9)
        b.add(5000.0, {"molar_mass": 136.09, "proton_components": [HPO4],
                       "ions": [{"count": 2, "charge": 1},
                                {"count": 1, "charge": -2}]}, label="P")
        b.add_water_carbon(
            hco3_ppm={"low": 120.0, "avg": 120.0, "high": 120.0},
            delivered_litres=10.0, carbonate=None,
            source_strength={"low": 0.0, "avg": 0.0, "high": 0.0},
            label="water")
        b.add_ionic(0.03)
        b.add_pair_ions(calcium=calcium, magnesium=calcium / 2,
                        sulfate=0.02, phosphate=5.0 / 136.09)
        return b

    bare = chemistry.PHBlock(10.0, 6.0, co2_exchange_fraction=0.9)
    for method, kwargs in block(0.0)._calls:
        if method != "add_pair_ions":
            getattr(bare, method)(**kwargs)
    without, with_pairs = block(0.0), block(0.04)
    replay = with_pairs.rerun()
    other_pH = with_pairs.rerun(pH=6.4)
    passed &= check(
        without.ion_pairs is None
        and without.proton_total == bare.proton_total
        and without.hco3_residual == bare.hco3_residual
        and with_pairs.proton_total < without.proton_total
        and with_pairs.hco3_residual["avg"] > without.hco3_residual["avg"]
        and replay.proton_total == with_pairs.proton_total
        and replay.ion_pairs == with_pairs.ion_pairs
        and other_pH.ion_pairs != with_pairs.ion_pairs,
        "PHBlock: no Ca/Mg is the pair-free block; pairs lower demand and "
        "are replayed by rerun()")
    batch = chemistry.PHBlockBatch(10.0, 6.0, 2, co2_exchange_fraction=0.9)
    doses = np.array([5000.0, 5000.0])
    batch.add(doses, {"molar_mass": 136.09, "proton_components": [HPO4],
                      "ions": [{"count": 2, "charge": 1},
                               {"count": 1, "charge": -2}]})
    batch.add_water_carbon(
        hco3_ppm={"low": 120.0, "avg": 120.0, "high": 120.0},
        delivered_litres=np.array([10.0, 10.0]), carbonate=None,
        source_strength={"low": 0.0, "avg": 0.0, "high": 0.0})
    batch.add_ionic(np.array([0.03, 0.03]))
    batch.add_pair_ions(calcium=np.array([0.04, 0.0]),
                        magnesium=np.array([0.02, 0.0]),
                        sulfate=0.02, phosphate=5.0 / 136.09)
    passed &= check(
        close(batch.proton_total, [with_pairs.proton_total,
                                   without.proton_total], rel=1e-12)
        and close(batch.hco3_residual["avg"],
                  [with_pairs.hco3_residual["avg"],
                   without.hco3_residual["avg"]], rel=1e-12),
        "PHBlockBatch rows == PHBlock with and without pairs")

    # The saved recipes against PHREEQC. The fixture rows describe the
    # recipes at generation time, so the model side must still match them.
    limit = fixture["recipe_gap_limit"]
    for row in fixture["recipes"]:
        from fertz.recipes import chain_for_layers
        formulation = Formulation.load(
            data_dir(), overrides=chain_for_layers(data_dir(), row["layers"]))
        formulation.evaluate(formulation.initial_vector())
        live = formulation.pH_block
        current = (close(live.fresh_demand, row["fresh"]["model_acid_eq"],
                         rel=1e-6)
                   and close(live.demand, row["exchanged"]["model_acid_eq"],
                             rel=1e-6))
        gaps = [live.fresh_demand / row["fresh"]["phreeqc_acid_eq"] - 1.0,
                live.demand / row["exchanged"]["phreeqc_acid_eq"] - 1.0]
        passed &= check(
            current and all(abs(gap) <= limit for gap in gaps),
            f"PHREEQC acid {row['recipe']}: model {gaps[0]:+.2%} fresh, "
            f"{gaps[1]:+.2%} at {row['co2_exchange_fraction']:.0%} exchange"
            + ("" if current else " -- model demand moved since the fixture "
               "was generated: rerun phreeqc-pipeline/"
               "generate_issue205_ion_pair_fixture.py and read the gaps"))
        pairs = live.ion_pairs
        acids = {p.name for p in formulation.products if p.kind == "acid"} & {
            kwargs["label"] for method, kwargs in live._calls
            if method == "add_pair_ions"}
        passed &= check(
            pairs is not None and 1.0 < pairs.h2po4 < pairs.hpo4
            and pairs.hco3 > 1.0 and bool(acids),
            f"{row['recipe']}: pair state built from the mix and the acid "
            f"(HPO4 factor {pairs.hpo4:.3f}, H2PO4 {pairs.h2po4:.3f}, "
            f"HCO3 {pairs.hco3:.4f})")
    return passed


if __name__ == "__main__":
    raise SystemExit(main())
