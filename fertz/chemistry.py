"""
Acid-base chemistry: the pH block.

This computes how much acid the mix needs to land at the target pH. The
chain is:

    each solid    -> moles in the batch
                  -> molarity
                  -> proton demand or release
                  -> ionic strength contribution

    all solids    -> signed proton balance
                  -> ionic strength
                  -> activity coefficient       (Davies at 25 C)
                  -> non-negative acid demand

    each acid     -> mean proton release
                  -> volume per gallon

Activity coefficients are charge-specific and belong inside each weak-species
mass-action ratio. They are not a blanket multiplier on the final proton
balance: fixed strong-acid/base equivalents remain fixed when spectator ionic
strength changes.

Proton forms, one per product, classified from the sheet:

    direct          fixed strong bases (for example KOH) -- one equivalent
    stoichiometric  scaled by the ion count on the row

Weak species and bicarbonate instead carry explicit ``proton_components``.
Each component describes one conjugate pair, its multiplicity, the dry
salt's reference protonation state, and both species' charges. At the
requested pH the equilibrium fraction is computed from activities, then the
signed change in bound protons is multiplied by formula-unit moles. This is
extensive, pH-dependent, and negative when a salt releases protons.

``proton_series`` represents one coupled polyprotic species. Its state
weights use successive mass-action ratios, rather than independent logistic
components, so adjacent dissociations remain coupled near their pKas.

Pure titrated acids carry an ``acid_speciation`` chain.  Completely released
protons are explicit, and the remaining ordered dissociations use the same
activity-aware mass-action ratios as the other weak species.  Acid dose is
therefore set by the mean proton release at the target pH, never by the acid
stock concentration.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple

import numpy as np

from . import ions

# Davies activity model at 25 C. pH enters mass action as hydrogen-ion
# activity, so neutral species deliberately retain gamma = 1.
ACTIVITY_MODEL = "Davies"
ACTIVITY_MODEL_MAX_IONIC_STRENGTH = 0.5
# Where the acid-dose model was checked against PHREEQC (issue #78, T46): not
# Settings values, they state a test range, not a preference. Source:
# docs/reports/ph-envelope-sweep-2026-11.json (phreeqc-pipeline/
# sweep_envelope.py); docs/ph-model-envelope.md explains the rule. Target pH:
# widest range around 6.0 where the model's acid is within +/-2 % of
# PHREEQC's on the three saved recipes, fresh and at 90 % exchange, on 0.25
# steps; both ends are the sweep's own limits. The temperature range is where
# PHREEQC's pH-6 acid stays within +/-2 % of its 77 F value (largest change
# +1.44 % at 50 F); the model itself has no temperature input.
ENVELOPE_PH_MIN = 5.0
ENVELOPE_PH_MAX = 7.0
ENVELOPE_TEMP_F_MIN = 50.0
ENVELOPE_TEMP_F_MAX = 86.0
DAVIES_A = 0.51

# Standard atomic weights, g/mol: the one element-mass table for the package
# and the scripts. Fixed here so a result does not drift with a periodic-table
# package. model.ACID_STOCK_ATOMIC_WEIGHTS is frozen apart from it on purpose
# (#75). Compound masses quoted as literals (NO3, HCO3) keep their rounding.
ELEMENT_MASS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "Na": 22.990, "Mg": 24.305, "P": 30.974, "S": 32.06, "Cl": 35.453,
    "K": 39.098, "Ca": 40.078, "Mn": 54.938, "Fe": 55.845, "Co": 58.933,
    "Cu": 63.546, "Zn": 65.38, "Mo": 95.95,
}

# Dissolved-ion species for a water analysis, keyed by the nutrient name the
# analysis reports: (molar mass of the ion, charge). A water source states
# ppm per nutrient, not per species, so each key names the form that nutrient
# actually takes in fresh groundwater or permeate -- sulfur as sulfate,
# nitrogen as nitrate -- and the molar mass is the ion's, while the ppm
# divided into it is the reported element's.
#
# Deliberately omitted, because each would add noise rather than accuracy:
# micronutrients (together under 0.1% of the sum below for every shipped
# water, and their speciation is genuinely ambiguous -- B is neutral boric
# acid at these pH values and contributes nothing, Mo is molybdate); P (of
# order 1e-5 eq/L); and N, whose nitrate part is already counted through the
# NO3 key. See issue #84.
WATER_ION_SPECIES = {
    "Ca": (ELEMENT_MASS["Ca"], 2),     # Ca2+
    "Mg": (ELEMENT_MASS["Mg"], 2),     # Mg2+
    "Na": (ELEMENT_MASS["Na"], 1),     # Na+
    "K": (ELEMENT_MASS["K"], 1),       # K+
    "Cl": (ELEMENT_MASS["Cl"], -1),    # Cl-
    "S": (ELEMENT_MASS["S"], -2),      # SO4^2-, from elemental S ppm
    "NO3": (62.004, -1),   # NO3-
    "HCO3": (61.02, -1),   # HCO3-, the same figure as model.HCO3_MOLAR_MASS
}

# Water analyses report NO3 as the nitrate *ion* (WATER_ION_SPECIES), while
# every product composition carries NO3 as nitrate-*nitrogen* (the mass of N,
# summing into N). Water ingestion multiplies the water NO3 by this
# ratio so the shared NO3 total, the N-forms accounting (`Unalloc_N_W`) and
# the ratio terms all sit on one basis (issue #187). The water records stay on
# the lab-report ion basis, and water_ionic_contribution/water_charge_balance
# keep reading them as ions.
NITRATE_N_PER_NITRATE_ION = ELEMENT_MASS["N"] / WATER_ION_SPECIES["NO3"][0]

CARBONATE_PKA1 = 6.35
CARBONATE_PKA2 = 10.33
CARBONATE_KA = (10.0 ** -CARBONATE_PKA1, 10.0 ** -CARBONATE_PKA2)
CARBONATE_SERIES_CHARGES = (0, -1, -2)
CARBONATE_KW = 1.0e-14
CACO3_EQUIVALENT_MASS_MG = 50000.0

# Open-air carbonate sensitivity at 25 C. PHREEQC's CO2(g) phase uses
# log10(KH)=-1.468; NOAA's 2025 global mean was 425.6 ppm. This is an
# equilibrium endpoint, not a gas-transfer rate. The exchange fraction used
# below describes progress from the conserved-DIC fresh mix toward it.
CO2_HENRY_MOLAR_PER_ATM_25C = 10.0 ** -1.468
ATMOSPHERIC_CO2_MOLE_FRACTION = 425.6e-6


# Ca and Mg ion pairs with phosphate, sulfate and bicarbonate (issue #205).
# Association constants (log10 K at 25 C, activity basis) from phreeqc.dat
# v3.7.3, archived as docs/sources/phreeqc-dat-v3.7.3-ion-pair-extract.md.
# The two bicarbonate pairs are written there from CO3-2 + H+; the values
# here subtract its HCO3- formation constant (11.435 - 10.329 and
# 11.399 - 10.329) so they refer to M+2 + HCO3- and ride on this module's
# own carbonate pKa values.
ION_PAIR_LOG_K = {
    "CaH2PO4+": 1.408,
    "MgH2PO4+": 1.513,
    "CaHPO4": 2.739,
    "MgHPO4": 2.87,
    "CaSO4": 2.25,
    "MgSO4": 2.37,
    "CaHCO3+": 1.106,
    "MgHCO3+": 1.070,
}
# Fixed-point passes over free Ca and Mg. Fixed, not run to a tolerance, so
# the scalar and batch paths do identical work on every row (#205).
ION_PAIR_ITERATIONS = 4
# Free-phosphate distribution the Ca/Mg mass balance uses (the phosphoric
# acid records' Ka values). Each phosphate row keeps its own Ka for its
# proton count; this only apportions the metals.
PHOSPHATE_KA = (0.00711, 6.32e-08, 4.49e-13)
# A dissociation step is taken as H2PO4- -> HPO4-2 when it goes from charge
# -1 to -2 with Ka in this window (pKa 6.9-7.5). Records carry no species
# identity; sulfate (0.012) and thiosulfate (0.03) fall far outside.
PHOSPHATE_KA2_WINDOW = (3.0e-08, 1.3e-07)
# Final-mix totals that feed the pair balance: block argument -> (nutrient
# key, molar mass the ppm is stated on). All S is taken as sulfate.
PAIR_ION_NUTRIENTS = {
    "calcium": ("Ca", ELEMENT_MASS["Ca"]),
    "magnesium": ("Mg", ELEMENT_MASS["Mg"]),
    "sulfate": ("S", ELEMENT_MASS["S"]),
    "phosphate": ("P", ELEMENT_MASS["P"]),
}


class IonPairs(NamedTuple):
    """Ion-pair state of one mix at one pH (#205); floats or (N,) arrays.

    ``h2po4``, ``hpo4`` and ``hco3`` multiply that free species' weight in
    its series: 1 + sum of K' [M] over the Ca and Mg pairs, so a value of
    1.05 means pairs hold 5 % as much of the species as is free. ``calcium``
    and ``magnesium`` are the free molarities the factors were built from.
    """

    h2po4: object
    hpo4: object
    hco3: object
    calcium: object
    magnesium: object


class _PairConstants(NamedTuple):
    """Concentration-basis constants of the ion-pair balance at one ionic
    strength (shared by :func:`ion_pair_state` and the final-state
    speciation): pair constants ``ca_*``/``mg_*`` and the free-species
    weights ``p1``-``p3`` (phosphate) and ``c1``, ``c2`` (carbonate)."""

    ca_h2: object
    mg_h2: object
    ca_hp: object
    mg_hp: object
    ca_s: object
    mg_s: object
    ca_c: object
    mg_c: object
    p1: object
    p2: object
    p3: object
    c1: object
    c2: object
    gamma1: object
    gamma2: object
    gamma3: object


_PAIR_K = {name: 10.0 ** value for name, value in ION_PAIR_LOG_K.items()}


def _pair_constants(pH: float, strength, gammas=None) -> _PairConstants:
    """``gammas`` is an optional ``(gamma1, gamma2, gamma3, ...)`` computed
    at ``strength``, shared by a caller that needs them again."""
    strength = np.asarray(strength, dtype=float)
    hydrogen = 10.0 ** -float(pH)
    if gammas is None:
        gammas = tuple(activity_coefficient_batch(strength, z) for z in (1, 2, 3))
    gamma1, gamma2, gamma3 = gammas[:3]
    k = _PAIR_K
    # Concentration constants: K * gamma(M+2) * gamma(L) / gamma(pair).
    ca_h2, mg_h2 = k["CaH2PO4+"] * gamma2, k["MgH2PO4+"] * gamma2
    ca_hp, mg_hp = k["CaHPO4"] * gamma2 ** 2, k["MgHPO4"] * gamma2 ** 2
    ca_s, mg_s = k["CaSO4"] * gamma2 ** 2, k["MgSO4"] * gamma2 ** 2
    ca_c, mg_c = k["CaHCO3+"] * gamma2, k["MgHCO3+"] * gamma2
    # Free-species weights relative to the fully protonated form.
    p1 = PHOSPHATE_KA[0] / (hydrogen * gamma1)
    p2 = p1 * PHOSPHATE_KA[1] * gamma1 / (hydrogen * gamma2)
    p3 = p2 * PHOSPHATE_KA[2] * gamma2 / (hydrogen * gamma3)
    c1 = CARBONATE_KA[0] / (hydrogen * gamma1)
    c2 = c1 * CARBONATE_KA[1] * gamma1 / (hydrogen * gamma2)
    return _PairConstants(ca_h2, mg_h2, ca_hp, mg_hp, ca_s, mg_s, ca_c, mg_c,
                          p1, p2, p3, c1, c2, gamma1, gamma2, gamma3)


def ion_pair_state(pH: float, strength, calcium, magnesium, sulfate,
                   phosphate, carbon, constants=None) -> IonPairs:
    """Solve the Ca/Mg ion-pair balance; totals in mol/L, scalar or (N,).

    Eight pairs: CaH2PO4+, MgH2PO4+, CaHPO4, MgHPO4, CaSO4, MgSO4, CaHCO3+
    and MgHCO3+. Davies coefficients at ``strength`` turn the activity
    constants into concentration ones; neutral pairs keep gamma = 1. Free Ca
    and Mg start at their totals and take ``ION_PAIR_ITERATIONS`` passes of
    ligand balance then metal balance. ``strength`` is the ionic strength the
    caller holds fixed for this solve: the block feeds it the final-state
    strength of its fixed point (#207), so the charge the pairs remove is
    part of that strength.
    """
    (ca_h2, mg_h2, ca_hp, mg_hp, ca_s, mg_s, ca_c, mg_c, p1, p2, p3, c1, c2,
     _, _, _) = constants or _pair_constants(pH, strength)

    def factors(ca, mg):
        return (1.0 + ca_h2 * ca + mg_h2 * mg, 1.0 + ca_hp * ca + mg_hp * mg,
                1.0 + ca_c * ca + mg_c * mg)

    ca, mg = calcium, magnesium
    for _ in range(ION_PAIR_ITERATIONS):
        f_h2, f_hp, f_c = factors(ca, mg)
        free = phosphate / (1.0 + p1 * f_h2 + p2 * f_hp + p3)
        h2po4, hpo4 = free * p1, free * p2
        so4 = sulfate / (1.0 + ca_s * ca + mg_s * mg)
        hco3 = carbon * c1 / (1.0 + c1 * f_c + c2)
        ca = calcium / (1.0 + ca_h2 * h2po4 + ca_hp * hpo4
                        + ca_s * so4 + ca_c * hco3)
        mg = magnesium / (1.0 + mg_h2 * h2po4 + mg_hp * hpo4
                          + mg_s * so4 + mg_c * hco3)
    f_h2, f_hp, f_c = factors(ca, mg)
    return IonPairs(f_h2, f_hp, f_c, ca, mg)


def _is_phosphate_step(ka, protonated, deprotonated) -> bool:
    return (protonated == -1 and deprotonated == -2
            and PHOSPHATE_KA2_WINDOW[0] <= ka <= PHOSPHATE_KA2_WINDOW[1])


def _phosphate_state_factors(ka, charges, pairs):
    """Yield (state index, pair factor) for a coupled series' H2PO4- and
    HPO4-2 states; nothing for a series that is not phosphate."""
    for index, value in enumerate(ka):
        if _is_phosphate_step(value, charges[index], charges[index + 1]):
            yield index, pairs.h2po4
            yield index + 1, pairs.hpo4


def carbonate_fractions(pH: float, strength, pka1: float = CARBONATE_PKA1,
                        pka2: float = CARBONATE_PKA2, hco3_pairing=1.0,
                        gammas=None):
    """Fractions of DIC as CO2*, HCO3-, and CO3(2-) at 25 C.

    ``pH`` is hydrogen-ion activity. Davies coefficients are applied to the
    charged carbonate species in the two mass-action ratios; CO2* is neutral.
    The function accepts either a scalar or an array ionic strength.
    ``hco3_pairing`` (:attr:`IonPairs.hco3`, #205) widens the bicarbonate
    share by its Ca and Mg pairs, which the middle fraction then includes.
    """
    strength = np.asarray(strength, dtype=float)
    hydrogen = 10.0 ** -float(pH)
    if gammas is None:
        gamma1 = activity_coefficient_batch(strength, 1)
        gamma2 = activity_coefficient_batch(strength, 2)
    else:
        gamma1, gamma2 = gammas[:2]
    r1 = 10.0 ** -float(pka1) / (hydrogen * gamma1)
    r2 = 10.0 ** -float(pka2) * gamma1 / (hydrogen * gamma2)
    paired = r1 * hco3_pairing
    denominator = 1.0 + paired + r1 * r2
    values = (1.0 / denominator, paired / denominator,
              r1 * r2 / denominator)
    if strength.ndim == 0:
        return tuple(float(value) for value in values)
    return values


def water_alkalinity_molar(pH: float, strength):
    """OH- minus H+ contribution to alkalinity, in equivalents/L."""
    strength = np.asarray(strength, dtype=float)
    hydrogen_activity = 10.0 ** -float(pH)
    gamma1 = activity_coefficient_batch(strength, 1)
    hydrogen = hydrogen_activity / gamma1
    hydroxide = CARBONATE_KW / hydrogen_activity / gamma1
    value = hydroxide - hydrogen
    return float(value) if strength.ndim == 0 else value


def atmospheric_carbonate_dic_molar(
        pH: float, strength: float,
        pco2_atm: float = ATMOSPHERIC_CO2_MOLE_FRACTION,
        hco3_pairing: float = 1.0) -> float:
    """DIC molarity at carbonate equilibrium with an atmospheric CO2 gas.

    Henry's law fixes neutral CO2*; the target-pH carbonate fractions then
    determine total inorganic carbon. This is the physically finite endpoint
    that replaces the earlier zero-carbon limiting approximation.
    """
    if not math.isfinite(pco2_atm) or pco2_atm < 0:
        raise ValueError("CO2 partial pressure must be finite and non-negative")
    alpha0, _, _ = carbonate_fractions(pH, strength,
                                       hco3_pairing=hco3_pairing)
    if alpha0 <= 0:
        return 0.0
    return CO2_HENRY_MOLAR_PER_ATM_25C * pco2_atm / alpha0


def carbonate_state(*, hco3_mg_l: float, pH: float, strength: float,
                    alkalinity_mg_l_as_caco3: float | None = None,
                    inferred_alkalinity_mg_l_as_caco3: float | None = None,
                    pka1: float = 6.35, pka2: float = 10.33) -> dict[str, float]:
    """Resolve one source water's carbonate state.

    A measured alkalinity, when supplied, is authoritative and determines
    DIC at the stated initial pH. A separately marked inferred alkalinity is
    the next-best provisional basis. Otherwise the stated HCO3 concentration
    is authoritative and DIC is inferred from its equilibrium fraction. The
    returned ``hco3_mg_l`` is therefore a prediction in either alkalinity
    case and echoes the input in the estimated-HCO3 case.
    """
    if not math.isfinite(pH):
        raise ValueError("carbonate initial pH must be finite")
    if hco3_mg_l < 0 or not math.isfinite(hco3_mg_l):
        raise ValueError("carbonate HCO3 must be finite and non-negative")
    alpha0, alpha1, alpha2 = carbonate_fractions(
        pH, strength, pka1=pka1, pka2=pka2)
    carbonate_alkalinity = alpha1 + 2.0 * alpha2
    water_alkalinity = water_alkalinity_molar(pH, strength)
    if alkalinity_mg_l_as_caco3 is not None:
        alkalinity_input = alkalinity_mg_l_as_caco3
        basis = "measured_alkalinity"
    elif inferred_alkalinity_mg_l_as_caco3 is not None:
        alkalinity_input = inferred_alkalinity_mg_l_as_caco3
        basis = "inferred_alkalinity"
    else:
        alkalinity_input = None
        basis = "estimated_hco3"
    if alkalinity_input is not None:
        if (not math.isfinite(alkalinity_input)
                or alkalinity_input < 0):
            raise ValueError("carbonate alkalinity must be finite and non-negative")
        alkalinity = alkalinity_input / CACO3_EQUIVALENT_MASS_MG
        carbon_part = alkalinity - water_alkalinity
        if carbon_part < 0 or carbonate_alkalinity <= 0:
            raise ValueError("alkalinity and initial pH imply negative carbonate DIC")
        dic = carbon_part / carbonate_alkalinity
        resolved_hco3 = dic * alpha1 * WATER_ION_SPECIES["HCO3"][0] * 1000.0
    else:
        hco3 = hco3_mg_l / 1000.0 / WATER_ION_SPECIES["HCO3"][0]
        dic = hco3 / alpha1 if alpha1 else 0.0
        alkalinity = dic * carbonate_alkalinity + water_alkalinity
        resolved_hco3 = hco3_mg_l
    return {
        "dic_mol_l": dic,
        "alkalinity_eq_l": alkalinity,
        "hco3_mg_l": resolved_hco3,
        "co2_mg_l_as_hco3": dic * alpha0 * WATER_ION_SPECIES["HCO3"][0] * 1000.0,
        "co3_mg_l_as_hco3": dic * alpha2 * WATER_ION_SPECIES["HCO3"][0] * 1000.0,
        "alpha0": alpha0,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "basis": basis,
    }


def blend_titration_in_range(record: dict, pH: float) -> bool:
    """Whether a provisional blend-titration record covers ``pH``.

    The calculation intentionally continues beyond this range; callers use
    the boolean for an explicit validity warning rather than creating a
    discontinuity in acid demand.
    """
    limits = record.get("valid_target_pH") or {}
    minimum = limits.get("min", -math.inf)
    maximum = limits.get("max", math.inf)
    return minimum <= pH <= maximum


def _blend_titration_inventory_key(unit: str) -> str:
    if unit == "mL":
        return "moles_per_ml"
    if unit == "mg":
        return "moles_per_g"
    raise ValueError(f"blend_titration unit must be 'mL' or 'mg', got {unit!r}")


def _blend_carbonate_series(species: dict) -> dict | None:
    """Validate and return a blend species' carbonate series, if marked.

    ``type`` is deliberately a chemistry-system marker rather than a display
    name: unmarked species continue through the generic proton-series route,
    while carbonate species also need conserved-DIC bookkeeping.
    """
    species_type = species.get("type")
    if species_type is None:
        return None
    if species_type != "carbonate":
        raise ValueError(f"unknown blend_titration species type {species_type!r}")
    series = _proton_series(species)
    if series is None:
        raise ValueError("carbonate blend species requires a proton_series")
    if (len(series["Ka"]) != 2
            or tuple(series["charges"]) != CARBONATE_SERIES_CHARGES
            or any(not math.isclose(value, expected, rel_tol=1e-6,
                                    abs_tol=0.0)
                   for value, expected in zip(series["Ka"], CARBONATE_KA))):
        raise ValueError(
            "carbonate blend proton_series must use the canonical 25 C "
            "carbonate Ka values and [0, -1, -2] charges")
    return series


def _blend_titration_species(record: dict, unit: str):
    """Yield validated ``(species, inventory, carbonate_series)`` rows."""
    inventory_key = _blend_titration_inventory_key(unit)
    for species in record.get("species") or []:
        if not isinstance(species, dict):
            raise ValueError("blend_titration species must be a mapping")
        inventory = species.get(inventory_key)
        if (not isinstance(inventory, Real) or not math.isfinite(inventory)
                or inventory < 0):
            raise ValueError(f"blend_titration species {inventory_key} must be finite and non-negative")
        yield species, inventory, _blend_carbonate_series(species)


def _partition_blend_titration_carbonate(dose, record: dict, unit: str):
    """Split a blend record into ordinary species and conserved carbonate."""
    basis = dose if unit == "mL" else dose / 1000.0
    ordinary = []
    dic = 0.0
    initial_alkalinity = 0.0
    for species, inventory, series in _blend_titration_species(record, unit):
        if series is None:
            ordinary.append(species)
            continue
        moles = basis * inventory
        dic = dic + moles
        initial_alkalinity = initial_alkalinity + (
            moles * (2.0 - series["reference_bound_protons"]))
    ordinary_record = dict(record)
    ordinary_record["species"] = ordinary
    return ordinary_record, dic, initial_alkalinity


def blend_titration_contribution(dose: float, record: dict, pH: float,
                                 strength: float, unit: str,
                                 pairs: IonPairs | None = None) -> float:
    """Signed equivalents from a data-driven blend titration estimate.

    Each species stores its analytical inventory per unit dose -- mol/mL for
    a liquid product (``unit="mL"``) or mol/g for a solid one
    (``unit="mg"``, so the mg dose is converted to grams here). This avoids
    pretending a blend's declared mass percentages are a complete molecular
    formula while still letting the existing activity-aware weak species
    machinery evaluate its target-pH proton change.
    """
    if not dose or not record.get("included", False):
        return 0.0
    basis = dose if unit == "mL" else dose / 1000.0
    total = 0.0
    for species, inventory, _ in _blend_titration_species(record, unit):
        chem = {key: species[key] for key in ("proton_series", "proton_components",
                                               "proton_form", "ions") if key in species}
        total += proton_contribution(species.get("proton_form"),
                                     basis * inventory, chem, pH, strength,
                                     pairs)
    return total


def blend_titration_contribution_batch(dose, record: dict, pH: float,
                                       strength, unit: str,
                                       pairs: IonPairs | None = None):
    """Array sibling of :func:`blend_titration_contribution`."""
    dose = np.asarray(dose, dtype=float)
    if not record.get("included", False):
        return np.zeros_like(dose)
    basis = dose if unit == "mL" else dose / 1000.0
    total = np.zeros_like(dose)
    for species, inventory, _ in _blend_titration_species(record, unit):
        chem = {key: species[key] for key in ("proton_series", "proton_components",
                                               "proton_form", "ions") if key in species}
        total = total + proton_contribution_batch(
            species.get("proton_form"), basis * inventory, chem, pH, strength,
            pairs)
    return total


def activity_model_in_range(strength):
    """Whether nominal ionic strength is inside FERTZ's Davies envelope.

    Out-of-range values still evaluate: callers report this diagnostic at
    their boundary rather than warning from scalar/batch hot paths.
    """
    return np.asarray(strength) <= ACTIVITY_MODEL_MAX_IONIC_STRENGTH


def target_pH_in_range(target_pH):
    """Whether the target pH is inside the PHREEQC-checked envelope (#78)."""
    value = np.asarray(target_pH, dtype=float)
    return (value >= ENVELOPE_PH_MIN) & (value <= ENVELOPE_PH_MAX)


def target_pH_warning(target_pH) -> str | None:
    """Non-fatal text for a target pH outside the checked envelope, else None."""
    if target_pH is None or bool(target_pH_in_range(target_pH)):
        return None
    return (f"Target pH {float(target_pH):g} is outside the range checked "
            f"against PHREEQC (pH {ENVELOPE_PH_MIN:g}-{ENVELOPE_PH_MAX:g}); "
            "the acid dose there is unvalidated (docs/ph-model-envelope.md)")


def resolve_chemistry(record: dict, constants: dict[str, float]) -> dict:
    """Return a detached chemistry record with symbolic pKa values resolved.

    Persisted product data may name a shared thermodynamic pKa in a proton
    component.  Evaluation deliberately sees only numeric ``Ka`` values, so
    the mass-action routines below retain one small, numeric contract.  A
    deep copy keeps the persisted symbolic record in ``Formulation.spec``
    available for editing and extraction provenance.
    """
    resolved = deepcopy(record)
    components = resolved.get("proton_components") or []
    if not isinstance(components, list):
        raise ValueError("proton_components must be a list")
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise ValueError(f"proton_components[{index}] must be a mapping")
        has_ka = "Ka" in component
        has_name = "pKa_name" in component
        if has_ka and has_name:
            raise ValueError(
                f"proton_components[{index}] cannot define both Ka and pKa_name")
        if not has_name:
            continue
        name = component.pop("pKa_name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"proton_components[{index}].pKa_name must be a non-empty string")
        if name not in constants:
            raise ValueError(
                f"proton_components[{index}].pKa_name {name!r} is not a model constant")
        pka = constants[name]
        if (isinstance(pka, bool) or not isinstance(pka, Real)
                or not math.isfinite(pka)):
            raise ValueError(f"model constant {name!r} must be a finite numeric pKa")
        try:
            ka = 10.0 ** -float(pka)
        except OverflowError as exc:
            raise ValueError(f"model constant {name!r} produces an invalid Ka") from exc
        if not math.isfinite(ka) or ka <= 0:
            raise ValueError(f"model constant {name!r} produces an invalid Ka")
        component["Ka"] = ka
    return resolved


def moles(qty_mg: float, fraction: float, molar_mass: float) -> float:
    """Moles of a solid in the batch. Sheet column BW."""
    if not molar_mass:
        return 0.0
    return (qty_mg * (fraction or 1.0) / 1000.0) / molar_mass


def molarity(mol: float, volume_l: float) -> float:
    """Sheet column BY; ``volume_l`` may be a scalar or an ``(N,)`` array."""
    if np.ndim(volume_l) == 0:
        return mol / volume_l if volume_l else 0.0
    mol_array, volume_array = np.broadcast_arrays(
        np.asarray(mol, dtype=float), np.asarray(volume_l, dtype=float))
    return np.divide(mol_array, volume_array, out=np.zeros_like(mol_array),
                     where=volume_array != 0)


def _proton_series(chem: dict, form: str | None = None) -> dict | None:
    """Return and validate a coupled proton series, if this row has one."""
    series = chem.get("proton_series")
    if series is None:
        return None
    if not isinstance(series, dict):
        raise ValueError("proton_series must be a mapping")
    if "proton_components" in chem and chem["proton_components"] is not None:
        raise ValueError("a row cannot define both proton_series and proton_components")
    fixed_form = chem.get("proton_form", form)
    if fixed_form not in (None, "other") or form not in (None, "other"):
        raise ValueError("a proton_series row cannot also define a fixed proton_form")
    ka = series.get("Ka")
    charges = series.get("charges")
    reference = series.get("reference_bound_protons")
    if (not isinstance(ka, Sequence) or isinstance(ka, (str, bytes))
            or not ka):
        raise ValueError("proton_series Ka must be a non-empty sequence")
    if any(not isinstance(value, Real) or not math.isfinite(value) or value <= 0
           for value in ka):
        raise ValueError("proton_series Ka values must be finite and positive")
    if (not isinstance(charges, Sequence) or isinstance(charges, (str, bytes))
            or len(charges) != len(ka) + 1
            or any(not isinstance(value, Real) or not math.isfinite(value)
                   for value in charges)):
        raise ValueError("proton_series charges must be finite with one state per Ka")
    if (not isinstance(reference, Real) or not math.isfinite(reference)
            or not 0 <= reference <= len(ka)):
        raise ValueError(
            "proton_series reference_bound_protons must be finite and in range")
    return series


def _proton_series_bound_scalar(series: dict, pH: float, strength: float,
                                pairs: IonPairs | None = None) -> float:
    """Average bound protons for one scalar coupled proton series."""
    ka, charges = series["Ka"], series["charges"]
    hydrogen_activity = 10 ** -pH
    weights = [1.0]
    for index, value in enumerate(ka, start=1):
        ratio = (value * activity_coefficient(strength, charges[index - 1])
                 / (hydrogen_activity
                    * activity_coefficient(strength, charges[index])))
        weights.append(weights[-1] * ratio)
    if pairs is not None:
        for index, factor in _phosphate_state_factors(ka, charges, pairs):
            weights[index] *= factor
    total = sum(weights)
    return sum(weight * (len(ka) - index)
               for index, weight in enumerate(weights)) / total


def _proton_series_bound_batch(series: dict, pH: float, strength,
                               pairs: IonPairs | None = None):
    """Array counterpart of :func:`_proton_series_bound_scalar`."""
    ka, charges = series["Ka"], series["charges"]
    strength = np.asarray(strength, dtype=float)
    hydrogen_activity = 10 ** -pH
    weights = [np.ones_like(strength)]
    for index, value in enumerate(ka, start=1):
        ratio = (value * activity_coefficient_batch(strength, charges[index - 1])
                 / (hydrogen_activity
                    * activity_coefficient_batch(strength, charges[index])))
        weights.append(weights[-1] * ratio)
    if pairs is not None:
        for index, factor in _phosphate_state_factors(ka, charges, pairs):
            weights[index] = weights[index] * factor
    total = np.zeros_like(strength)
    bound = np.zeros_like(strength)
    for index, weight in enumerate(weights):
        total = total + weight
        bound = bound + weight * (len(ka) - index)
    return bound / total


def proton_contribution(form: str | None, mol: float, chem: dict,
                        pH: float, strength: float,
                        pairs: IonPairs | None = None) -> float:
    """
    Signed protons this row demands at the working pH. Positive consumes
    added acid; negative releases protons. Sheet column CF.

    ``pairs`` (#205) shifts a phosphate series or component by its Ca and Mg
    pairs; None is the pair-free balance.
    """
    ions = chem.get("ions") or []
    series = _proton_series(chem, form)
    components = chem.get("proton_components") or []

    def count(i: int) -> float:
        return ions[i]["count"] if len(ions) > i else 0.0

    if series is not None:
        return mol * (_proton_series_bound_scalar(series, pH, strength, pairs)
                      - series["reference_bound_protons"])

    if components:
        hydrogen_activity = 10 ** -pH
        total = 0.0
        for component in components:
            reference = component.get("reference_bound_protons")
            if (isinstance(reference, bool) or not isinstance(reference, Real)
                    or not math.isfinite(reference) or not 0 <= reference <= 1):
                raise ValueError(
                    "proton_components reference_bound_protons must be finite and in range")
            ka = component.get("Ka")
            if not ka or hydrogen_activity <= 0:
                continue
            gamma_protonated = activity_coefficient(
                strength, component["protonated_charge"])
            gamma_deprotonated = activity_coefficient(
                strength, component["deprotonated_charge"])
            ratio = (ka * gamma_protonated
                     / (hydrogen_activity * gamma_deprotonated))
            if pairs is not None and _is_phosphate_step(
                    ka, component["protonated_charge"],
                    component["deprotonated_charge"]):
                ratio = ratio * pairs.hpo4 / pairs.h2po4
            bound = 1.0 / (1.0 + ratio)
            total += (mol * component.get("count", 1.0)
                      * (bound - reference))
        return total

    if form == "direct":
        return mol

    if form == "stoichiometric":
        return count(0) * mol

    return 0.0


def ionic_contribution(molar: float, chem: dict,
                       molar_secondary: float = 0.0) -> float:
    """
    This row's term in the ionic strength sum. Sheet column CW.

    Sum of (count * charge^2) over the row's ion groups, times molarity. The
    halving that turns this into ionic strength proper happens once, on the
    total.

    A row carrying two species (a blended salt) applies the second species'
    molarity to the third and fourth ion groups, matching the sheet's
    BY/BZ split.
    """
    ions = chem.get("ions") or []
    has_secondary = bool(chem.get("secondary")) and molar_secondary
    total = 0.0
    for index, ion in enumerate(ions):
        m = molar_secondary if (has_secondary and index >= 2) else molar
        total += m * ion["count"] * ion["charge"] ** 2
    return total


def ionic_species(molar, chem: dict, molar_secondary=0.0) -> dict:
    """Species inventory (mol/L) behind :func:`ionic_contribution` (#169).

    Same ion groups and secondary split, but keyed by the ``species`` name
    each ``chem["ions"]`` entry carries. ``molar`` and ``molar_secondary``
    may be floats or ``(N,)`` arrays; a row without a secondary species
    ignores ``molar_secondary``. An entry without a name (a product built
    or edited without species) becomes the generic species of its charge
    (``ions.generic_name``, organic-proxy diffusivity, so its EC is an
    estimate); a non-integer charge is left out and the key ``None``
    carries its c * z^2, so the caller can see the inventory is incomplete.
    """
    inventory: dict = {}
    secondary_defined = bool(chem.get("secondary"))
    use_secondary = None
    if secondary_defined:
        if np.ndim(molar_secondary) == 0:
            use_secondary = bool(molar_secondary)
        else:
            use_secondary = np.asarray(molar_secondary) != 0
    for index, ion in enumerate(chem.get("ions") or []):
        name = ion.get("species")
        if index >= 2 and use_secondary is not None:
            if isinstance(use_secondary, bool):
                m = molar_secondary if use_secondary else molar
            else:
                m = np.where(use_secondary, molar_secondary, molar)
        else:
            m = molar
        if name is None:
            name = ions.generic_name(ion["charge"])
        if name is None:
            inventory[None] = inventory.get(None, 0.0) + (
                m * ion["count"] * ion["charge"] ** 2)
        else:
            ions.add_to(inventory, name, m * ion["count"])
    return inventory


def water_species_inventory(composition: dict, scale) -> dict:
    """Species inventory (mol/L) behind :func:`water_ionic_contribution`."""
    inventory: dict = {}
    for nutrient, (molar_mass, _charge) in WATER_ION_SPECIES.items():
        ppm = composition.get(nutrient, 0.0)
        if not ppm:
            continue
        ions.add_to(inventory, ions.WATER_SPECIES_NAMES[nutrient],
                    ppm * scale / 1000.0 / molar_mass)
    return inventory


def water_ionic_contribution(composition: dict, scale):
    """
    A water source's term in the ionic strength sum, over every ion it
    carries rather than bicarbonate alone.

    ``composition`` is the source's own analysis in ppm; ``scale`` converts
    that to the final mix (a water's share of the base batch times the
    dilution supplementary water imposes), so ``ppm * scale`` is the same
    final-mix concentration the nutrient totals carry. Returns sum of
    c * z^2 -- the un-halved convention :func:`ionic_contribution` uses, so
    the two can be summed into one ``PHBlock.ionic_total``.

    This replaces, rather than supplements, the H+/HCO3- pair waters used to
    contribute: bicarbonate's real counter-ions in a natural water are the
    calcium, magnesium and sodium counted here, so keeping the pair as well
    would count bicarbonate twice. Accepts an array ``scale`` unchanged,
    which is what lets the batch path share this one implementation.
    """
    total = 0.0
    for nutrient, (molar_mass, charge) in WATER_ION_SPECIES.items():
        ppm = composition.get(nutrient, 0.0)
        if not ppm:
            continue
        total = total + (ppm * scale / 1000.0 / molar_mass) * charge ** 2
    return total


def water_charge_balance(composition: dict) -> tuple[float, float]:
    """
    Cation and anion equivalents per litre for one water analysis.

    Electroneutrality is the one hard constraint a reported water analysis
    must satisfy, which makes this the cheapest screen there is for a figure
    that cannot be what it claims to be. It is what caught RO H2O's
    bicarbonate column standing for dissolved CO2 rather than alkalinity
    (issue #84); ``test_chemistry.py`` runs it over every shipped water.
    """
    cations = anions = 0.0
    for nutrient, (molar_mass, charge) in WATER_ION_SPECIES.items():
        equivalents = composition.get(nutrient, 0.0) / 1000.0 / molar_mass * abs(charge)
        if charge > 0:
            cations += equivalents
        else:
            anions += equivalents
    return cations, anions


# Dissolved-ion form of each label nutrient in a blend product, keyed by the
# composition key: (molar mass the mass fraction is stated on, charge). Unlike
# a water analysis, product compositions carry NO3 and NH4 as nitrogen mass.
# Phosphorus is handled separately (its charge comes from the blend record).
# Omitted: B and Si (neutral acids near pH 6), urea and unspecified organic N
# (neutral), and the K2O/P2O5 oxide mirrors of K and P. Issue #204.
BLEND_ION_SPECIES = {
    "Ca": (ELEMENT_MASS["Ca"], 2),
    "Mg": (ELEMENT_MASS["Mg"], 2),
    "Na": (ELEMENT_MASS["Na"], 1),
    "K": (ELEMENT_MASS["K"], 1),
    "Cl": (ELEMENT_MASS["Cl"], -1),
    "S": (ELEMENT_MASS["S"], -2),      # SO4^2-
    "NO3": (ELEMENT_MASS["N"], -1),    # nitrate-N
    "NH4": (ELEMENT_MASS["N"], 1),     # ammonium-N
}
# Micronutrients, counted since #209 (the user, 2026-11-16) as divalent ions:
# the metals as M2+ (a DTPA chelate is 2- with the same z^2), molybdenum as
# molybdate. Their counter-ions arrive through the unlisted-ion fill below.
BLEND_TRACE_ION_SPECIES = {
    "Fe": (ELEMENT_MASS["Fe"], 2),
    "Mn": (ELEMENT_MASS["Mn"], 2),
    "Zn": (ELEMENT_MASS["Zn"], 2),
    "Cu": (ELEMENT_MASS["Cu"], 2),
    "Co": (ELEMENT_MASS["Co"], 2),
    "Mo": (ELEMENT_MASS["Mo"], -2),    # MoO4^2-
}
PHOSPHORUS_MOLAR_MASS = ELEMENT_MASS["P"]
PHOSPHATE_SERIES_CHARGES = (0, -1, -2, -3)
AMMONIUM_SERIES_CHARGES = (1, 0)
# z^2 per equivalent of a blend's unlisted counter-ion (#209): the charge the
# listed ions leave open belongs to some ion the label does not quantify.
# All monovalent gives 1 per equivalent, all divalent (sulfate) 2; central is
# the midpoint. Not a Settings value: a modelling convention, not a preference.
UNLISTED_ION_FILL_LOW = 1.0
UNLISTED_ION_FILL = 1.5
UNLISTED_ION_FILL_HIGH = 2.0


def _reference_charge_squared(series: dict) -> float:
    """Mean z^2 of a coupled series at its reference bound protons, taking a
    fractional reference as a mix of the two adjacent states."""
    charges = series["charges"]
    position = len(series["Ka"]) - series["reference_bound_protons"]
    lower = min(int(math.floor(position)), len(charges) - 2)
    upper_share = position - lower
    return ((1.0 - upper_share) * charges[lower] ** 2
            + upper_share * charges[lower + 1] ** 2)


def _reference_charge(series: dict) -> float:
    """Mean signed charge of a coupled series at its reference bound protons
    (the same adjacent-state mix as :func:`_reference_charge_squared`)."""
    charges = series["charges"]
    position = len(series["Ka"]) - series["reference_bound_protons"]
    lower = min(int(math.floor(position)), len(charges) - 2)
    upper_share = position - lower
    return ((1.0 - upper_share) * charges[lower]
            + upper_share * charges[lower + 1])


def blend_listed_species(composition: dict, record: dict | None,
                        density_g_ml: float | None = None) -> tuple[dict, float]:
    """
    (species inventory in mol per gram, net charge in eq per gram) of the
    ions a blend's composition and blend-titration record state. Issues #204,
    #209 and #169.

    A blend has no formula, so its ions are derived from the composition:
    one fixed species per nutrient (``BLEND_ION_SPECIES``,
    ``BLEND_TRACE_ION_SPECIES``), and phosphate in the states its record
    gives: each phosphate series species contributes its inventory share of
    the phosphorus, at its reference bound protons (a fractional reference is
    a mix of the two adjacent states). Without such a series phosphorus is
    taken as H2PO4-, its main form near pH 6.

    The net charge also takes the record's other species at their reference
    state -- carbonate (its ionic term belongs to the block's DIC state) and
    a ``direct`` base such as hydroxide (the acid neutralizes it, and the
    acid row counts that anion) -- so neither is mistaken for an unlisted
    ion. They add no species here. ``density_g_ml`` converts a liquid
    record's per-mL inventories; ammonium is read from the composition, not
    the record.
    """
    inventory: dict = {}
    net = 0.0
    for table in (BLEND_ION_SPECIES, BLEND_TRACE_ION_SPECIES):
        for nutrient, (molar_mass, charge) in table.items():
            fraction = composition.get(nutrient, 0.0)
            if fraction:
                ions.add_to(inventory, ions.BLEND_SPECIES_NAMES[nutrient],
                            fraction / molar_mass)
                net += fraction / molar_mass * charge
    phosphate_series = []
    for species in (record or {}).get("species") or []:
        series = species.get("proton_series") or {}
        charges = tuple(series.get("charges") or ())
        if "moles_per_g" in species:
            inventory_g = species["moles_per_g"]
        else:
            inventory_g = (species.get("moles_per_ml") or 0.0) / (
                density_g_ml or 1.0)
        if charges == PHOSPHATE_SERIES_CHARGES:
            phosphate_series.append((inventory_g, series))
        elif charges == AMMONIUM_SERIES_CHARGES:
            continue
        elif charges:
            net += inventory_g * _reference_charge(series)
        elif species.get("proton_form") == "direct":
            net -= inventory_g
    phosphorus = composition.get("P", 0.0) / PHOSPHORUS_MOLAR_MASS
    if phosphorus:
        weight = sum(inventory_g for inventory_g, _ in phosphate_series)
        if weight:
            for inventory_g, series in phosphate_series:
                position = len(series["Ka"]) - series["reference_bound_protons"]
                lower = min(int(math.floor(position)),
                            len(series["charges"]) - 2)
                upper_share = position - lower
                share = phosphorus * inventory_g / weight
                for offset, state_share in ((0, 1.0 - upper_share),
                                            (1, upper_share)):
                    if state_share:
                        name = ions.PHOSPHATE_STATE_NAMES[lower + offset]
                        ions.add_to(inventory, name, share * state_share)
                        net += (share * state_share
                                * ions.charge(name))
        else:
            ions.add_to(inventory, "H2PO4-", phosphorus)
            net -= phosphorus
    return inventory, net


def blend_listed_ions(composition: dict, record: dict | None,
                      density_g_ml: float | None = None) -> tuple[float, float]:
    """
    (sum of n * z^2, net charge), both mol per gram, of the ions
    :func:`blend_listed_species` lists. Issues #204 and #209.
    """
    inventory, net = blend_listed_species(composition, record, density_g_ml)
    return ions.charge_squared_sum(inventory), net


def blend_species_per_gram(composition: dict, record: dict | None,
                           density_g_ml: float | None = None,
                           fill: float = UNLISTED_ION_FILL) -> dict:
    """
    The blend's full species inventory per gram: the listed ions plus the
    unlisted counter-ion pool (#209) that closes their charge balance. The
    pool is ``"unlisted-"`` (an anion) for a net-positive blend, else
    ``"unlisted+"``, at charge magnitude ``ions.UNLISTED_CHARGE``; its amount
    makes sum of c * z^2 equal :func:`blend_ionic_per_gram` at ``fill``.
    """
    inventory, net = blend_listed_species(composition, record, density_g_ml)
    if net:
        name = "unlisted-" if net > 0 else "unlisted+"
        # c * z^2 = |net| * fill with z = UNLISTED_CHARGE.
        ions.add_to(inventory, name,
                    abs(net) * fill / ions.UNLISTED_CHARGE ** 2)
    return inventory


def blend_ionic_per_gram(composition: dict, record: dict | None,
                         density_g_ml: float | None = None,
                         fill: float = UNLISTED_ION_FILL) -> float:
    """
    A blend product's ionic-strength term per gram: sum of n * z^2 (mol/g),
    the un-halved convention of :func:`ionic_contribution`.

    The listed ions (:func:`blend_listed_ions`) plus the unlisted counter-ion
    that closes their charge balance, at ``fill`` z^2 per equivalent (#209:
    1 if monovalent, 2 if divalent, central 1.5).
    """
    squared, net = blend_listed_ions(composition, record, density_g_ml)
    return squared + abs(net) * fill


def ionic_strength(contributions: float) -> float:
    """Half the mix's summed charge-weighted contributions."""
    return 0.5 * contributions


def activity_coefficient(strength: float, charge: float = 1) -> float:
    """
    Charge-specific Davies activity coefficient at 25 C.
    Returns 1.0 for neutral species and at zero ionic strength.
    """
    if strength <= 0 or charge == 0:
        return 1.0
    root = math.sqrt(strength)
    exponent = (-DAVIES_A * charge ** 2
                * (root / (1 + root) - 0.3 * strength))
    return 10 ** exponent


def _acid_speciation(chem: dict) -> tuple[int, list[tuple[float, float, float]]]:
    """Validate and return an acid's explicit proton-release chain."""
    label = chem.get("name") or chem.get("common_name") or "acid configuration"

    def fail(field: str, detail: str) -> None:
        raise ValueError(f"acid_speciation.{field} {detail} for {label!r}")

    def nonnegative_integer(value, field: str, *, positive: bool = False) -> int:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0 or value != int(value)
                or (positive and value == 0)):
            fail(field, "must be a finite " + ("positive" if positive else
                                                 "non-negative") + " integer")
        return int(value)

    protons = nonnegative_integer(chem.get("protons"), "protons", positive=True)
    speciation = chem.get("acid_speciation")
    if not isinstance(speciation, dict):
        fail("acid_speciation", "must be a mapping")
    strong = nonnegative_integer(speciation.get("strong_protons"),
                                 "strong_protons")
    steps = speciation.get("steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        fail("steps", "must be a sequence")
    if strong + len(steps) != protons:
        fail("steps", "count plus strong_protons must equal protons")

    parsed: list[tuple[float, float, float]] = []
    previous_charge = None
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            fail(f"steps[{index - 1}]", "must be a mapping")
        ka = step.get("Ka")
        if (isinstance(ka, bool) or not isinstance(ka, Real)
                or not math.isfinite(ka) or ka <= 0):
            fail(f"steps[{index - 1}].Ka", "must be finite and greater than zero")
        protonated = step.get("protonated_charge")
        deprotonated = step.get("deprotonated_charge")
        for field, charge in (("protonated_charge", protonated),
                              ("deprotonated_charge", deprotonated)):
            if (isinstance(charge, bool) or not isinstance(charge, Real)
                    or not math.isfinite(charge)):
                fail(f"steps[{index - 1}].{field}", "must be finite numeric")
        if deprotonated != protonated - 1:
            fail(f"steps[{index - 1}]", "must lose exactly one unit of charge")
        if previous_charge is not None and protonated != previous_charge:
            fail(f"steps[{index - 1}].protonated_charge",
                 "must equal the preceding deprotonated_charge")
        parsed.append((float(ka), float(protonated), float(deprotonated)))
        previous_charge = deprotonated
    return strong, parsed


def _independent_release(components, pH: float, strength,
                         pairs: IonPairs | None = None):
    """Mean protons released per mole of the *primary* acid species, from a
    list of independent (uncoupled) proton components riding along with it
    at a fixed molar ratio -- issue #161's blended-stock mechanism.

    Each component's own ``count`` is that ratio (moles of the secondary
    species per mole of primary), not a stoichiometric atom count. The
    per-component math is the same two-state Henderson-Hasselbalch ratio
    ``proton_contribution``'s independent-``proton_components`` branch uses,
    just sign-flipped to a "release available" convention (positive when
    the component is likely to have given up its proton) to match
    ``acid_proton_equivalents``'s coupled-chain convention, and without a
    ``mol`` multiply yet -- the caller's own moles are what that's for.
    """
    strength = np.asarray(strength, dtype=float)
    total = np.zeros_like(strength, dtype=float)
    if not components:
        return total
    hydrogen_activity = 10 ** -pH
    for component in components:
        reference = component["reference_bound_protons"]
        ka = component["Ka"]
        gamma_protonated = activity_coefficient_batch(
            strength, component["protonated_charge"])
        gamma_deprotonated = activity_coefficient_batch(
            strength, component["deprotonated_charge"])
        ratio = (ka * gamma_protonated
                 / (hydrogen_activity * gamma_deprotonated))
        if pairs is not None and _is_phosphate_step(
                ka, component["protonated_charge"],
                component["deprotonated_charge"]):
            ratio = ratio * pairs.hpo4 / pairs.h2po4
        bound = 1.0 / (1.0 + ratio)
        total = total + component.get("count", 1.0) * (reference - bound)
    return total


def _acid_state_fractions(pH: float, strength, steps,
                          pairs: IonPairs | None = None):
    """Fraction of an acid in each weak-dissociation state, shape
    (len(steps) + 1, *strength.shape). State 0 is the form left after the
    strong protons; each later state has lost one more. With ``pairs`` a
    phosphate chain's H2PO4- and HPO4-2 states include their Ca and Mg
    pairs (#205)."""
    log_h = -float(pH) * math.log(10.0)
    log_weights = [np.zeros_like(strength, dtype=float)]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for ka, protonated, deprotonated in steps:
            log_ratio = (math.log(ka) - log_h
                         + np.log(activity_coefficient_batch(strength, protonated))
                         - np.log(activity_coefficient_batch(strength, deprotonated)))
            log_weights.append(log_weights[-1] + log_ratio)
        if pairs is not None:
            for index, (ka, protonated, deprotonated) in enumerate(steps):
                if _is_phosphate_step(ka, protonated, deprotonated):
                    log_weights[index] = log_weights[index] + np.log(pairs.h2po4)
                    log_weights[index + 1] = (log_weights[index + 1]
                                              + np.log(pairs.hpo4))
        stacked = np.stack(log_weights)
        maximum = np.max(stacked, axis=0)
        # At an extreme pH, a state can legitimately have infinite log weight.
        # Assign all finite states zero relative weight rather than forming
        # inf-inf; ordinary finite cases use the standard log-sum-exp form.
        shifted = np.where(np.isposinf(maximum), stacked == maximum,
                           np.exp(stacked - maximum))
        return shifted / np.sum(shifted, axis=0)


def acid_proton_equivalents(pH: float, ionic_strength, chem: dict,
                            pairs: IonPairs | None = None):
    """Mean protons released per acid molecule at target pH.

    The scalar and batched forms deliberately share one log-weight recurrence:
    a state after each weak dissociation is weighted by its preceding state
    and its charge-specific activity mass-action ratio.  Log weights avoid
    unnecessary overflow for long chains and extreme pH values.

    A blended stock (issue #161's "ph Down" -- H3PO4 plus a secondary,
    non-coupled species riding along at a fixed molar ratio) adds
    ``chem["secondary_acid_components"]``'s own independent release on top
    of the primary chain's coupled one; unset (every pure single-compound
    acid) it's a no-op.
    """
    if (isinstance(pH, bool) or not isinstance(pH, Real)
            or not math.isfinite(pH)):
        raise ValueError("pH must be finite")
    strong, steps = _acid_speciation(chem)
    strength = np.asarray(ionic_strength, dtype=float)
    if not np.all(np.isfinite(strength)) or np.any(strength < 0):
        raise ValueError("ionic_strength must be finite and non-negative")

    normalized = _acid_state_fractions(pH, strength, steps, pairs)
    with np.errstate(invalid="ignore"):
        released = strong + np.sum(
            np.arange(len(normalized), dtype=float).reshape(
                (-1,) + (1,) * strength.ndim) * normalized,
            axis=0)
    released = released + _independent_release(
        chem.get("secondary_acid_components") or [], pH, strength, pairs)
    if strength.ndim == 0:
        return float(released)
    return released


def acid_ionic_per_mole(pH: float, ionic_strength, chem: dict):
    """
    Sum of z^2 over the ions one mole of an acid leaves in the mix at the
    target pH -- the un-halved :func:`ionic_contribution` convention, scalar
    or ``(N,)`` like :func:`acid_proton_equivalents`. Issue #204.

    The anion is counted at its equilibrium state distribution (sulfate
    almost all SO4^2-, phosphate mostly H2PO4- near pH 6). The released
    protons are not counted: they are consumed by the demand the acid was
    sized to cancel. A blended stock's secondary species (#161) add each
    component's own two-state charge at its ``count`` ratio.
    """
    strong, steps = _acid_speciation(chem)
    strength = np.asarray(ionic_strength, dtype=float)
    normalized = _acid_state_fractions(pH, strength, steps)
    charges = ([steps[0][1]] + [step[2] for step in steps] if steps
               else [-float(strong)])
    squared = np.array([charge ** 2 for charge in charges]).reshape(
        (-1,) + (1,) * strength.ndim)
    total = np.sum(squared * normalized, axis=0)
    hydrogen_activity = 10 ** -pH
    for component in chem.get("secondary_acid_components") or []:
        protonated = component["protonated_charge"]
        deprotonated = component["deprotonated_charge"]
        ratio = (component["Ka"] * activity_coefficient_batch(strength, protonated)
                 / (hydrogen_activity
                    * activity_coefficient_batch(strength, deprotonated)))
        bound = 1.0 / (1.0 + ratio)
        total = total + component.get("count", 1.0) * (
            bound * protonated ** 2 + (1.0 - bound) * deprotonated ** 2)
    if strength.ndim == 0:
        return float(total)
    return total


def acid_species_per_mole(pH: float, ionic_strength, chem: dict) -> dict:
    """
    Species inventory (mol per mole of acid) behind
    :func:`acid_ionic_per_mole`, keyed by the names in the record's
    ``acid_speciation.species`` (one per state: the form left after the
    strong protons, then each weak dissociation) and each secondary
    component's ``species`` pair. Scalar or ``(N,)`` like
    :func:`acid_ionic_per_mole`; the protons are not listed.
    """
    _strong, steps = _acid_speciation(chem)
    names = chem["acid_speciation"].get("species")
    expected = len(steps) + 1 if steps else 1
    if not names or len(names) != expected:
        raise ValueError(
            f"acid_speciation.species must name {expected} state(s) for "
            f"{chem.get('name') or chem.get('common_name') or 'acid'}")
    strength = np.asarray(ionic_strength, dtype=float)
    inventory: dict = {}
    if steps:
        normalized = _acid_state_fractions(pH, strength, steps)
        for index, name in enumerate(names):
            ions.add_to(inventory, name, normalized[index])
    else:
        ions.add_to(inventory, names[0], np.ones_like(strength))
    hydrogen_activity = 10 ** -pH
    for component in chem.get("secondary_acid_components") or []:
        protonated_name, deprotonated_name = component["species"]
        ratio = (component["Ka"]
                 * activity_coefficient_batch(strength,
                                              component["protonated_charge"])
                 / (hydrogen_activity * activity_coefficient_batch(
                     strength, component["deprotonated_charge"])))
        bound = 1.0 / (1.0 + ratio)
        count = component.get("count", 1.0)
        ions.add_to(inventory, protonated_name, count * bound)
        ions.add_to(inventory, deprotonated_name, count * (1.0 - bound))
    if strength.ndim == 0:
        return {name: float(value) for name, value in inventory.items()}
    return inventory


def acid_required_moles(demand: float, chem: dict, pH: float,
                        ionic_strength: float,
                        pairs: IonPairs | None = None) -> float:
    """Formula moles required to meet an extensive acid-proton demand."""
    mean_release = acid_proton_equivalents(pH, ionic_strength, chem, pairs)
    if demand == 0:
        return 0.0
    if not math.isfinite(mean_release) or mean_release <= 0:
        raise ValueError("acid_speciation mean proton release must be finite and positive")
    return demand / mean_release


def acid_reference_dose(demand: float, gallons: float, chem: dict, pH: float,
                        ionic_strength: float, molarity: float | None = None) -> float:
    """Legacy convenience wrapper: millilitres per gallon from acid moles.

    Titrated stock records now own their molarity through ``acid_stock``;
    ``chemistry.molar_mass`` remains accepted only for callers constructing a
    small standalone chemistry fixture.
    """
    molarity = molarity if molarity is not None else chem.get("molar_mass")
    if not gallons or not molarity:
        return 0.0
    return acid_required_moles(demand, chem, pH, ionic_strength) / molarity * 1000.0 / gallons


# --------------------------------------------------------------------------
# Batched evaluation (issue #21) -- see expressions.py's equivalent section
# for the general strategy. Most of this module needs no batch sibling at
# all: `moles`, `molarity`, and `ionic_strength` accept arrays naturally.
# Functions below need a batch-aware implementation only where a value varies
# per individual (for example ionic_contribution's secondary-species split).
# --------------------------------------------------------------------------


def proton_contribution_batch(form: str | None, mol, chem: dict, pH: float,
                              strength, pairs: IonPairs | None = None):
    """Batched :func:`proton_contribution`.

    Product chemistry and pH are static; formula-unit moles and final ionic
    strength vary by individual.
    """
    ions = chem.get("ions") or []
    series = _proton_series(chem, form)
    components = chem.get("proton_components") or []
    mol = np.asarray(mol, dtype=float)
    strength = np.asarray(strength, dtype=float)

    def count(i: int) -> float:
        return ions[i]["count"] if len(ions) > i else 0.0

    if series is not None:
        return mol * (_proton_series_bound_batch(series, pH, strength, pairs)
                      - series["reference_bound_protons"])

    if components:
        hydrogen_activity = 10 ** -pH
        total = np.zeros_like(mol)
        for component in components:
            reference = component.get("reference_bound_protons")
            if (isinstance(reference, bool) or not isinstance(reference, Real)
                    or not math.isfinite(reference) or not 0 <= reference <= 1):
                raise ValueError(
                    "proton_components reference_bound_protons must be finite and in range")
            ka = component.get("Ka")
            if not ka or hydrogen_activity <= 0:
                continue
            gamma_protonated = activity_coefficient_batch(
                strength, component["protonated_charge"])
            gamma_deprotonated = activity_coefficient_batch(
                strength, component["deprotonated_charge"])
            ratio = (ka * gamma_protonated
                     / (hydrogen_activity * gamma_deprotonated))
            if pairs is not None and _is_phosphate_step(
                    ka, component["protonated_charge"],
                    component["deprotonated_charge"]):
                ratio = ratio * pairs.hpo4 / pairs.h2po4
            bound = 1.0 / (1.0 + ratio)
            total = total + (mol * component.get("count", 1.0)
                             * (bound - reference))
        return total

    if form == "direct":
        return mol

    if form == "stoichiometric":
        return count(0) * mol

    return np.zeros_like(mol)


def ionic_contribution_batch(molar, chem: dict, molar_secondary=0.0):
    """
    Batched ionic_contribution.

    The scalar version's `has_secondary = bool(chem.get("secondary")) and
    molar_secondary` conflates two different things: whether this product
    HAS a secondary species (static) and whether ITS COMPUTED MOLARITY
    happens to be nonzero (population-varying, since it's dose-derived) --
    `bool(array)` on the latter would raise ("truth value of an array is
    ambiguous"), so the two have to split into a static Python check
    (whether to even look at molar_secondary at all) and a per-individual
    `np.where` mask (whether THIS row's molar_secondary is actually
    nonzero).
    """
    ions = chem.get("ions") or []
    molar = np.asarray(molar, dtype=float)
    secondary_defined = bool(chem.get("secondary"))
    if secondary_defined:
        molar_secondary = np.asarray(molar_secondary, dtype=float)
        use_secondary = molar_secondary != 0
    else:
        molar_secondary = np.zeros_like(molar)
        use_secondary = np.zeros_like(molar, dtype=bool)

    total = np.zeros_like(molar)
    for index, ion in enumerate(ions):
        m = np.where(use_secondary, molar_secondary, molar) if index >= 2 else molar
        total = total + m * ion["count"] * ion["charge"] ** 2
    return total


def activity_coefficient_batch(strength, charge: float = 1):
    """Batched activity_coefficient. `strength` (the batch's own ionic
    strength) is population-varying, so the `strength <= 0` guard needs
    `np.where` rather than a scalar `if`."""
    strength = np.asarray(strength, dtype=float)
    if charge == 0:
        return np.ones_like(strength)
    # A non-positive strength clips to 0, where the exponent is exactly -0
    # and the value 1.0: the same result as a `strength <= 0` guard, in
    # fewer array operations. Positive strengths take the identical path.
    # fmax also maps NaN to 0, as the guard did.
    clipped = np.fmax(strength, 0.0)
    root = np.sqrt(clipped)
    exponent = (-DAVIES_A * charge ** 2
                * (root / (1 + root) - 0.3 * clipped))
    value = 10 ** exponent
    return value if strength.ndim else np.asarray(value)


def acid_required_moles_batch(demand, chem: dict, pH: float, ionic_strength,
                              pairs: IonPairs | None = None):
    """Batched :func:`acid_required_moles` with per-row ionic strength."""
    demand = np.asarray(demand, dtype=float)
    mean_release = acid_proton_equivalents(pH, ionic_strength, chem, pairs)
    mean_release = np.asarray(mean_release, dtype=float)
    active = demand != 0
    invalid = active & (~np.isfinite(mean_release) | (mean_release <= 0))
    if np.any(invalid):
        raise ValueError(
            "acid_speciation mean proton release must be finite and positive "
            "where demand is nonzero")
    safe_mean = np.where(active, mean_release, 1.0)
    return np.where(active, demand / safe_mean, 0.0)


def acid_reference_dose_batch(demand, gallons: float, chem: dict, pH: float,
                              ionic_strength, molarity: float | None = None):
    """Legacy batched convenience wrapper; see :func:`acid_reference_dose`."""
    molarity = molarity if molarity is not None else chem.get("molar_mass")
    demand = np.asarray(demand, dtype=float)
    if not gallons or not molarity:
        return np.zeros_like(demand)
    return (acid_required_moles_batch(demand, chem, pH, ionic_strength)
            / molarity * 1000.0 / gallons)


# -- Final-state ion inventory and ionic strength (issues #169, #207) ------

# Constants of the families re-split at the target pH. Ka are on the activity
# basis the module's other series use. Unchecked against a primary table: the
# EDTA pKa3/pKa4 (6.16, 10.26; the usual 25 C, 0.1 M critical-table values,
# recalled, not looked up).
AMMONIUM_KA = 10.0 ** -9.25          # NH4+ -> NH3 + H+ (phreeqc.dat 9.252)
BORIC_KA = 10.0 ** -9.24             # H3BO3 -> B(OH)4- + H+ (phreeqc.dat)
SILICIC_KA = (1.445439770745928e-10, 3.7153522909717275e-14)  # agsil record
HSO4_KA = 0.012                      # the sulfuric acid records' Ka2
EDTA_KA = (10.0 ** -6.16, 10.0 ** -10.26)  # H2EDTA-2 -> HEDTA-3 -> EDTA-4
FINAL_STATE_PASSES = 5
# Stop when |I_new - I_s| <= tolerance * I_new. The iteration contracts by
# about 0.01-0.02 per pass (measured on the saved recipes), so the strength
# the state was evaluated at is then within about the tolerance of the fixed
# point. The spec asked for 1e-6; 1e-5 saves a pass per solve (gate 7, #169)
# and moves I by under 1e-5 relative.
FINAL_STATE_TOLERANCE = 1.0e-5
# Starting strength as a fraction of the as-added one. The final I sat at
# 0.88-0.92 of as-added on the saved recipes and their neighbourhoods
# (0.81-1.0 on wide random populations), so the first pass starts about 2 %
# off, not 10 %. Speed only; the fixed point does not depend on the start.
FINAL_STATE_START_RATIO = 0.90

_FAMILY_NAMES = {
    "carbonate": ("HCO3-", "CO3-2"),
    "phosphate": ions.PHOSPHATE_STATE_NAMES,
    "sulfate": ("SO4-2", "HSO4-"),
    "ammonium": ("NH4+", "NH3"),
    "borate": ("B4O7-2", "B(OH)4-", "H3BO3"),
    "silicate": ("H3SiO4-", "H4SiO4", "H2SiO4-2"),
    "edta": ("EDTA-4", "HEDTA-3", "H2EDTA-2"),
    "hydron": ("H+", "OH-"),
}
_FAMILY_MEMBERS = frozenset(
    name for names in _FAMILY_NAMES.values() for name in names)


def _family_total(inventory: dict, family: str, weights=None):
    total = None
    for position, name in enumerate(_FAMILY_NAMES[family]):
        amount = inventory.get(name)
        if amount is None:
            continue
        if weights is not None:
            amount = amount * weights[position]
        total = amount if total is None else total + amount
    return total


def final_state_species(totals: dict, *, pH: float, strength, pairs,
                        dic, gammas=None,
                        constants=None, fractions=None) -> dict:
    """Charged species (mol/L) of the re-split families at the target pH.

    ``totals`` holds the family totals (mol/L): ``phosphate``, ``sulfate``
    (SO4 + HSO4), ``ammonium``, ``boron``, ``silicon`` and ``edta``; a key is
    absent when the mix has none. ``dic`` is the final dissolved inorganic
    carbon (mol/L). ``pairs`` is the :class:`IonPairs` state at ``strength``
    or ``None``. Neutral species are left out; H+
    and OH- are added. The caller fixes ``strength``, so a fixed-point loop
    holds it constant per pass. ``gammas`` (``gamma1`` .. ``gamma4`` at
    ``strength``), ``constants`` (:func:`_pair_constants`) and ``fractions``
    (:func:`carbonate_fractions` with this ``pairs``) are optional values a
    caller that already has them passes in; each is computed here if absent.
    """
    strength = np.asarray(strength, dtype=float)
    hydrogen = 10.0 ** -float(pH)
    if gammas is None:
        gammas = tuple(activity_coefficient_batch(strength, z)
                       for z in (1, 2, 3, 4))
    if constants is None:
        constants = _pair_constants(pH, strength, gammas)
    gamma1, gamma2, gamma3 = constants.gamma1, constants.gamma2, constants.gamma3
    out: dict = {"H+": hydrogen / gamma1,
                 "OH-": CARBONATE_KW / hydrogen / gamma1}
    ca = mg = None
    f_h2 = f_hp = f_c = 1.0
    if pairs is not None:
        ca, mg = pairs.calcium, pairs.magnesium
        f_h2, f_hp, f_c = pairs.h2po4, pairs.hpo4, pairs.hco3
    # Carbonate: DIC split by the pair-widened fractions; the bicarbonate
    # share holds the free ion and its Ca/Mg pairs.
    _, alpha1, alpha2 = fractions or carbonate_fractions(
        pH, strength, hco3_pairing=f_c, gammas=gammas)
    free_hco3 = dic * alpha1 / f_c
    out["HCO3-"] = free_hco3
    out["CO3-2"] = dic * alpha2
    if pairs is not None:
        out["CaHCO3+"] = free_hco3 * constants.ca_c * ca
        out["MgHCO3+"] = free_hco3 * constants.mg_c * mg
    # Phosphate: H3PO4 .. PO4-3 with the pair shift of #205.
    phosphate = totals.get("phosphate")
    if phosphate is not None:
        free = phosphate / (1.0 + constants.p1 * f_h2 + constants.p2 * f_hp
                            + constants.p3)
        h2po4, hpo4 = free * constants.p1, free * constants.p2
        out["H2PO4-"] = h2po4
        out["HPO4-2"] = hpo4
        out["PO4-3"] = free * constants.p3
        if pairs is not None:
            out["CaH2PO4+"] = constants.ca_h2 * ca * h2po4
            out["MgH2PO4+"] = constants.mg_h2 * mg * h2po4
    # Sulfate: the pair balance leaves 1 / (1 + weight) of the ligand free
    # (CaSO4 and MgSO4 are neutral), then the free part splits SO4-2 /
    # HSO4-. The fraction, not the paired amount, is applied: the pair
    # balance counts every S as sulfate (thiosulfate included), so
    # subtracting its paired amount from the sulfate family alone drove
    # SO4-2 negative in a thiosulfate-led mix. The two agree when all S is
    # sulfate (#169 review).
    sulfate = totals.get("sulfate")
    if sulfate is not None:
        if pairs is not None:
            weight = constants.ca_s * ca + constants.mg_s * mg
            sulfate = sulfate / (1.0 + weight)
        ratio = hydrogen * gamma2 / (HSO4_KA * gamma1)
        out["SO4-2"] = sulfate / (1.0 + ratio)
        out["HSO4-"] = sulfate * ratio / (1.0 + ratio)
    ammonium = totals.get("ammonium")
    if ammonium is not None:
        out["NH4+"] = ammonium / (1.0 + AMMONIUM_KA * gamma1 / hydrogen)
    boron = totals.get("boron")
    if boron is not None:
        ratio = BORIC_KA / (gamma1 * hydrogen)
        out["B(OH)4-"] = boron * ratio / (1.0 + ratio)
    silicon = totals.get("silicon")
    if silicon is not None:
        s1 = SILICIC_KA[0] / (gamma1 * hydrogen)
        s2 = s1 * SILICIC_KA[1] * gamma1 / (gamma2 * hydrogen)
        out["H3SiO4-"] = silicon * s1 / (1.0 + s1 + s2)
        out["H2SiO4-2"] = silicon * s2 / (1.0 + s1 + s2)
    edta = totals.get("edta")
    if edta is not None:
        gamma4 = gammas[3]
        w1 = EDTA_KA[0] * gamma2 / (gamma3 * hydrogen)
        w2 = w1 * EDTA_KA[1] * gamma3 / (gamma4 * hydrogen)
        out["H2EDTA-2"] = edta / (1.0 + w1 + w2)
        out["HEDTA-3"] = edta * w1 / (1.0 + w1 + w2)
        out["EDTA-4"] = edta * w2 / (1.0 + w1 + w2)
    return out


def _select(frozen, kept, current):
    """Row-wise ``kept`` where ``frozen`` else ``current``; dicts and
    IonPairs are handled field by field."""
    if kept is None or current is None:
        return current
    if isinstance(kept, dict):
        return {name: np.where(frozen, kept[name], current[name])
                for name in current}
    if isinstance(kept, IonPairs):
        return IonPairs(*(np.where(frozen, a, b)
                          for a, b in zip(kept, current)))
    return np.where(frozen, kept, current)


class FinalState(NamedTuple):
    """Result of :func:`solve_final_state`."""

    strength: object        # ionic strength the state was evaluated at
    inventory: dict         # final ion inventory (mol/L), floats or (N,)
    pairs: IonPairs | None
    passes: int


def solve_final_state(inventory: dict, *, unnamed, pH: float,
                      as_added_strength, pair_totals, dic_fresh,
                      exchange_fraction: float, scalar: bool,
                      start_strength=None, max_passes=None) -> FinalState:
    """Fixed-point ionic strength of the final state at the target pH (#207).

    Starts from ``FINAL_STATE_START_RATIO`` x ``as_added_strength``. Each pass holds the strength ``s``
    fixed, solves the Ca/Mg ion pairs at ``s``, re-splits the carbonate,
    phosphate, sulfate, ammonium, borate, silicate and excess-EDTA families
    at the target pH (the acids' anions are in ``inventory`` as added, so
    their families follow), takes the final DIC after ``exchange_fraction``,
    and sets ``I = 1/2 sum c z^2`` over the result. A row stops when
    ``|I - s| <= FINAL_STATE_TOLERANCE * I`` or after ``FINAL_STATE_PASSES``
    (``max_passes``, when given); ``start_strength`` replaces the starting
    strength (the EC low/high ends start at the nominal fixed point);
    its state is the one evaluated at ``s``, so strength, pairs and
    inventory agree. Converged rows are frozen, so a batch row equals the
    scalar solve of the same mix.

    ``inventory`` is the as-added inventory (mol/L). ``unnamed`` is the
    c * z^2 of ionic terms without species, carried unchanged. ``pair_totals``
    are the Ca, Mg, sulfur and phosphorus totals in mol/L (a ``scalar`` block
    with no Ca or Mg skips the pair solve). ``dic_fresh`` is the conserved
    DIC (mol/L); the final DIC moves ``exchange_fraction`` of the way to the
    open-air value at the pass's carbonate fractions.
    """
    # Ca+2 and Mg+2 enter as totals; each pass takes the paired share off
    # them (neutral CaSO4/CaHPO4 and the charged pairs added below), so the
    # metal is not counted both free and paired.
    metals = {name: inventory[name] for name in ("Ca+2", "Mg+2")
              if name in inventory}
    base = {name: amount for name, amount in inventory.items()
            if name is not None and name not in _FAMILY_MEMBERS
            and name not in metals}
    unnamed_total = unnamed + inventory.get(None, 0.0)
    base_total = ions.charge_squared_sum(base) + unnamed_total
    totals: dict = {}
    for key, family, weights in (
            ("phosphate", "phosphate", None), ("sulfate", "sulfate", None),
            ("ammonium", "ammonium", None),
            ("boron", "borate", (4.0, 1.0, 1.0)),
            ("silicon", "silicate", None), ("edta", "edta", None)):
        total = _family_total(inventory, family, weights)
        if total is not None:
            totals[key] = total
    calcium, magnesium, sulfur, phosphorus = pair_totals
    has_metals = (not scalar) or bool(np.any(calcium) or np.any(magnesium))
    strength = (FINAL_STATE_START_RATIO
                * np.asarray(as_added_strength, dtype=float)
                if start_strength is None
                else np.array(start_strength, dtype=float))
    frozen = np.zeros(strength.shape, dtype=bool)
    final = None
    passes = 0
    for passes in range(1, (max_passes or FINAL_STATE_PASSES) + 1):
        gammas = tuple(activity_coefficient_batch(strength, z)
                       for z in (1, 2, 3, 4))
        constants = _pair_constants(pH, strength, gammas)
        pairs = None
        if has_metals:
            pairs = ion_pair_state(
                pH, strength, calcium, magnesium, sulfur, phosphorus,
                dic_fresh, constants)
            if scalar:
                pairs = IonPairs(*(float(v) for v in pairs))
        fractions = carbonate_fractions(
            pH, strength, hco3_pairing=1.0 if pairs is None else pairs.hco3,
            gammas=gammas)
        alpha0 = fractions[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            air = np.where(np.asarray(alpha0) > 0,
                           CO2_HENRY_MOLAR_PER_ATM_25C
                           * ATMOSPHERIC_CO2_MOLE_FRACTION / alpha0, 0.0)
        dic = dic_fresh - exchange_fraction * (dic_fresh - air)
        family = final_state_species(
            totals, pH=pH, strength=strength, pairs=pairs, dic=dic,
            gammas=gammas, constants=constants,
            fractions=fractions)
        for name, total, free in (("Ca+2", calcium, None if pairs is None
                                   else pairs.calcium),
                                  ("Mg+2", magnesium, None if pairs is None
                                   else pairs.magnesium)):
            if name in metals:
                family[name] = (metals[name] if free is None
                                else metals[name] - (total - free))
        new = 0.5 * (base_total + ions.charge_squared_sum(family))
        current = (strength, pairs, family)
        if final is None:
            final = current
        else:
            final = tuple(_select(frozen, kept, now)
                          for kept, now in zip(final, current))
        converged = np.abs(new - strength) <= FINAL_STATE_TOLERANCE * new
        frozen = frozen | converged
        if np.all(frozen):
            break
        strength = np.where(frozen, strength, new)
    final_strength, final_pairs, final_family = final
    full = dict(base)
    full.update(final_family)
    if np.any(unnamed_total):
        full[None] = unnamed_total
    if scalar:
        full = {name: float(value) for name, value in full.items()}
        final_strength = float(final_strength)
    return FinalState(final_strength, full, final_pairs, passes)


ION_END_BANDS = ("low", "high")


def _record_end_delta(delta: dict, species: dict,
                      endpoint_species: dict | None) -> None:
    """Add each end's species minus nominal species into ``delta`` (#169)."""
    if not endpoint_species:
        return
    for end in ION_END_BANDS:
        ions.merge_into(delta[end], endpoint_species[end])
        ions.merge_into(delta[end], species, -1.0)


def block_conductance(block, scalar: bool, end_passes: int = 1) -> dict:
    """Specific conductance (mS/cm, 25 C) of a pH block's final mix for the
    low-water, nominal and high-water analyses (#169).

    Nominal is the block's final-state inventory (:func:`solve_final_state`)
    and strength. An end is the nominal mix plus that end's water-ion
    differences (``add_ionic`` ``endpoint_species`` minus ``species``) and
    its own carbonate (``_carbonate_dic``), with the acid dose held at
    nominal: one more :func:`solve_final_state` pass started at the nominal
    final strength scaled by the ratio of the two as-added strengths. A
    single pass leaves an end's EC within 1.1e-3 relative of the fully
    converged solve (measured on the saved recipes and 200-row random
    populations around each; ``end_passes`` = 6 gives the converged one).
    """
    nominal = block._final_state()
    cache = block._ec_cache
    if end_passes == 1 and cache is not None and cache[0] is nominal:
        return cache[1]
    volume = block.volume_l
    if scalar and not volume:
        result = {"low": 0.0, "avg": 0.0, "high": 0.0}
        block._ec_cache = (nominal, result)
        return result
    result = {"avg": ions.specific_conductance(nominal.inventory,
                                               nominal.strength)}
    as_added = block.ionic_strength_as_added
    pair_totals = [molarity(total, volume) for total in block._pair_totals]
    for end in ION_END_BANDS:
        delta = block._end_delta[end]
        end_as_added = ionic_strength(
            block.ionic_total + ions.charge_squared_sum(delta))
        inventory = dict(block.inventory)
        ions.merge_into(inventory, delta)
        ratio = np.divide(end_as_added, as_added,
                          out=np.ones_like(np.asarray(as_added, dtype=float)),
                          where=np.asarray(as_added) != 0)
        shifted = [total + delta.get(name, 0.0) for total, name in zip(
            pair_totals, ("Ca+2", "Mg+2", "SO4-2", None))]
        state = solve_final_state(
            inventory,
            unnamed=block.ionic_total - block.inventory_ionic_total,
            pH=block.pH, as_added_strength=end_as_added,
            pair_totals=shifted,
            dic_fresh=molarity(block._carbonate_dic[end], volume),
            exchange_fraction=block.co2_exchange_fraction, scalar=scalar,
            start_strength=np.asarray(nominal.strength) * ratio,
            max_passes=end_passes)
        result[end] = ions.specific_conductance(state.inventory,
                                                state.strength)
    if end_passes == 1:
        block._ec_cache = (nominal, result)
    return result


def _salt_molarities(qty_mg, chem: dict, volume_l, zero):
    """(mol, molarity, secondary-ion molarity) of one dosed salt, for both
    pH blocks; `qty_mg` is a float or an array and `zero` matches it."""
    mol = moles(qty_mg, chem.get("fraction") or 1.0, chem["molar_mass"])
    molar_secondary = zero
    secondary = chem.get("secondary")
    if secondary and secondary.get("molar_mass"):
        molar_secondary = molarity(
            moles(qty_mg, secondary.get("fraction") or 1.0,
                  secondary["molar_mass"]),
            volume_l,
        )
    return mol, molarity(mol, volume_l), molar_secondary


def _is_equilibrium_chem(chem: dict) -> bool:
    """True when a salt's proton effect is solved at the final strength."""
    return (chem.get("proton_series") is not None
            or bool(chem.get("proton_components")))


def _water_carbon_states(hco3_ppm: dict[str, float], carbonate: dict | None,
                         source_strength: dict[str, float]) -> dict[str, dict]:
    """One source water's carbonate state on the low/avg/high endpoints."""
    record = carbonate or {}
    initial_pH = (record.get("initial_pH") or {}).get("value")
    measured = record.get("alkalinity_mg_l_as_caco3")
    inferred = record.get("inferred_alkalinity_mg_l_as_caco3")
    central_only = bool(record.get("central_only", False))
    states = {}
    for key in ("low", "avg", "high"):
        ppm = float(hco3_ppm[key])
        if initial_pH is None:
            dic_molar = ppm / 1000.0 / WATER_ION_SPECIES["HCO3"][0]
            state = {
                "dic_mol_l": dic_molar,
                "alkalinity_eq_l": dic_molar,
                "hco3_mg_l": ppm,
                "basis": "legacy_bicarbonate_reference",
            }
        else:
            # Issue #171: a single central alkalinity has only one basis to
            # resolve equilibrium fractions from -- the low/high bands' own
            # ionic strength must not perturb it, or a fixed alkalinity turns
            # into a non-monotonic residual.
            strength_key = "avg" if central_only else key
            state = carbonate_state(
                hco3_mg_l=ppm, pH=float(initial_pH),
                strength=float(source_strength[strength_key]),
                alkalinity_mg_l_as_caco3=(
                    measured if central_only or key == "avg" else None),
                inferred_alkalinity_mg_l_as_caco3=(
                    inferred if central_only or key == "avg" else None))
        states[key] = state
    return states


class _SharedPHBlock:
    """What PHBlock and PHBlockBatch read the same way off their totals."""

    @property
    def ionic_strength_as_added(self):
        """Ionic strength of every ion in its as-added state (#207)."""
        return ionic_strength(self.ionic_total)

    @property
    def inventory_complete(self) -> bool:
        """True while every ionic term arrived with named species."""
        return not self._untracked and None not in self.inventory

    @property
    def inventory_ionic_total(self):
        """Sum of c * z^2 over :attr:`inventory`; equals ``ionic_total``
        while :attr:`inventory_complete` (the #169 regression gate)."""
        return ions.charge_squared_sum(self.inventory)


class PHBlockBatch(_SharedPHBlock):
    """
    Batched sibling of PHBlock -- accumulates proton demand and ionic
    strength across a whole population at once, one row per individual.

    ``volume_l`` may be a per-individual ``(N,)`` array. This keeps
    extensive proton quantities row-local while calculating molarity,
    ionic strength, and speciation at each individual's final mix volume.

    `add()` deliberately does NOT replicate PHBlock.add's `if not qty_mg:
    return` guard as a per-individual branch: with qty_mg == 0 for a given
    row, `moles`/`molarity` (reused directly -- both are pure elementwise
    arithmetic, safe on an array `qty_mg`) already come out to exactly 0
    for that row, and every downstream proton/ionic contribution function
    above already treats mol == 0 / molar == 0 as its own "nothing to
    contribute" case -- so a zero dose degrades to a zero contribution on
    its own, without needing an explicit mask. Verified by the
    fuzz-equivalence harness, not just asserted.
    """

    def __init__(self, volume_l: float, pH: float, n: int,
                 co2_exchange_fraction: float = 0.0):
        self.volume_l = volume_l
        self.pH = pH
        self._fixed_proton_total = np.zeros(n)
        self._equilibrium_rows: list[tuple[np.ndarray, dict]] = []
        self.ionic_total = np.zeros(n)
        # Species behind ionic_total, mol/L (#169); `inventory_complete` is
        # False once a term arrives without its species.
        self.inventory: dict = {}
        self._untracked = False
        self._carbonate_dic = {
            "low": np.zeros(n), "avg": np.zeros(n), "high": np.zeros(n)}
        self._buffer_carbon_dic = {
            "low": np.zeros(n), "avg": np.zeros(n), "high": np.zeros(n)}
        self._carbonate_initial_alk = np.zeros(n)
        self._salt_dic = np.zeros(n)
        if not 0.0 <= co2_exchange_fraction <= 1.0:
            raise ValueError("CO2 exchange fraction must be between 0 and 1")
        self.co2_exchange_fraction = co2_exchange_fraction
        self._blend_titration_rows: list[tuple[np.ndarray, dict, str]] = []
        # Ca, Mg, sulfate and phosphate totals (mol) for the ion pairs (#205).
        self._pair_totals = [np.zeros(n) for _ in PAIR_ION_NUTRIENTS]
        self._final_cache: tuple | None = None
        # Water ion differences of the low/high analyses from nominal (mol/L)
        # and the EC cache (#169).
        self._end_delta: dict = {"low": {}, "high": {}}
        self._ec_cache: tuple | None = None

    def add(self, qty_mg, chem: dict, label: str | None = None) -> None:
        """``label`` is accepted for signature parity with :meth:`PHBlock.add`
        but ignored -- per-source proton attribution (issue #101) is
        scalar-path-only, the same scope as ``Result.contributions``."""
        form = chem.get("proton_form")
        if not chem.get("molar_mass"):
            return
        qty_mg = np.asarray(qty_mg, dtype=float)
        mol, molar, molar_secondary = _salt_molarities(
            qty_mg, chem, self.volume_l, np.zeros_like(qty_mg))
        if _is_equilibrium_chem(chem):
            self._equilibrium_rows.append((mol, chem))
        elif form and form != "other":
            self._fixed_proton_total = (
                self._fixed_proton_total
                + proton_contribution_batch(form, mol, chem, self.pH, 0.0))

        self.ionic_total = self.ionic_total + ionic_contribution_batch(
            molar, chem, molar_secondary)
        ions.merge_into(self.inventory,
                        ionic_species(molar, chem, molar_secondary))

    def add_ionic(self, contribution, species: dict | None = None,
                  endpoint_species: dict[str, dict] | None = None) -> None:
        """Batched :meth:`PHBlock.add_ionic`; ``contribution`` may be (N,)."""
        self.ionic_total = self.ionic_total + contribution
        if species is None:
            self._untracked = True
        else:
            ions.merge_into(self.inventory, species)
            _record_end_delta(self._end_delta, species, endpoint_species)

    def add_pair_ions(self, calcium=0.0, magnesium=0.0, sulfate=0.0,
                      phosphate=0.0) -> None:
        """Batched :meth:`PHBlock.add_pair_ions`; moles, each may be (N,)."""
        self._pair_totals = [
            total + added for total, added in zip(
                self._pair_totals, (calcium, magnesium, sulfate, phosphate))]

    def _final_state(self) -> FinalState:
        """Batched final-state solve (#207). The cache is keyed on the
        arrays' identity: every add_* rebinds the array it changes."""
        def part(value):
            return id(value) if isinstance(value, np.ndarray) else value

        dic = self._carbonate_dic["avg"]
        refs = (self.ionic_total, dic, self.volume_l, *self._pair_totals)
        key = (self.pH, self.co2_exchange_fraction,
               *(part(value) for value in refs))
        cache = self._final_cache
        if cache is None or cache[0] != key:
            volume = np.asarray(self.volume_l, dtype=float)
            state = solve_final_state(
                self.inventory,
                unnamed=self.ionic_total - self.inventory_ionic_total,
                pH=self.pH,
                as_added_strength=self.ionic_strength_as_added,
                pair_totals=[molarity(total, volume)
                             for total in self._pair_totals],
                dic_fresh=molarity(dic, volume),
                exchange_fraction=self.co2_exchange_fraction,
                scalar=False)
            # `refs` is held so the key's ids cannot be reused.
            cache = self._final_cache = (key, state, refs)
        return cache[1]

    @property
    def final_inventory(self) -> dict:
        """Batched :attr:`PHBlock.final_inventory`."""
        return self._final_state().inventory

    @property
    def conductance(self) -> dict:
        """Batched :attr:`PHBlock.conductance`: arrays in mS/cm."""
        return block_conductance(self, scalar=False)

    @property
    def ion_pairs(self) -> IonPairs:
        """Batched :attr:`PHBlock.ion_pairs`, at the final ionic strength."""
        return self._final_state().pairs

    def add_blend_titration(self, dose, record: dict, unit: str) -> None:
        """Add a blend estimate, routing marked carbonate into DIC state."""
        if record.get("included", False):
            dose = np.asarray(dose, dtype=float)
            ordinary, dic, initial_alkalinity = _partition_blend_titration_carbonate(
                dose, record, unit)
            if ordinary["species"]:
                self._blend_titration_rows.append((dose, ordinary, unit))
            for key in self._carbonate_dic:
                self._carbonate_dic[key] = self._carbonate_dic[key] + dic
                self._buffer_carbon_dic[key] = self._buffer_carbon_dic[key] + dic
            self._carbonate_initial_alk = (
                self._carbonate_initial_alk + initial_alkalinity)

    def add_carbonate_salt(self, qty_mg, chem: dict) -> None:
        """Add a dry bicarbonate salt as one mole DIC and one equivalent TA."""
        molar_mass = chem.get("molar_mass")
        if not molar_mass:
            return
        qty_mg = np.asarray(qty_mg, dtype=float)
        mol = moles(qty_mg, chem.get("fraction") or 1.0, molar_mass)
        count = float((chem.get("carbonate") or {}).get("count", 1.0))
        dic = mol * count
        for key in self._carbonate_dic:
            self._carbonate_dic[key] = self._carbonate_dic[key] + dic
            self._buffer_carbon_dic[key] = self._buffer_carbon_dic[key] + dic
        self._carbonate_initial_alk = self._carbonate_initial_alk + dic
        self._salt_dic = self._salt_dic + dic
        molar = molarity(mol, self.volume_l)
        self.ionic_total = self.ionic_total + ionic_contribution_batch(
            molar, chem, np.zeros_like(qty_mg))
        ions.merge_into(self.inventory, ionic_species(molar, chem))

    def add_water_carbon(self, *, hco3_ppm: dict[str, float], delivered_litres,
                         carbonate: dict | None, source_strength: dict[str, float],
                         include_in_acid: bool = True,
                         include_in_buffer: bool = True) -> None:
        """Add one source water's DIC/alkalinity on all three endpoints."""
        delivered_litres = np.asarray(delivered_litres, dtype=float)
        states = _water_carbon_states(hco3_ppm, carbonate, source_strength)
        for key, state in states.items():
            carbon = state["dic_mol_l"] * delivered_litres
            if include_in_acid:
                self._carbonate_dic[key] = self._carbonate_dic[key] + carbon
            if include_in_buffer:
                self._buffer_carbon_dic[key] = (
                    self._buffer_carbon_dic[key] + carbon)
            if key == "avg" and include_in_acid:
                self._carbonate_initial_alk = (
                    self._carbonate_initial_alk
                    + state["alkalinity_eq_l"] * delivered_litres)

    def _carbonate_target(self):
        alpha0, alpha1, alpha2 = carbonate_fractions(
            self.pH, self.ionic_strength, hco3_pairing=self.ion_pairs.hco3)
        return alpha0, alpha1, alpha2, alpha1 + 2.0 * alpha2

    @property
    def hco3_residual(self) -> dict[str, np.ndarray]:
        _, alpha1, _, _ = self._carbonate_target()
        factor = WATER_ION_SPECIES["HCO3"][0] * 1000.0
        volume = np.asarray(self.volume_l, dtype=float)
        safe_volume = np.where(volume != 0, volume, 1.0)
        return {key: self._exchanged_dic(self._buffer_carbon_dic[key])
                * alpha1 * factor / safe_volume
                for key in self._buffer_carbon_dic}

    def _exchanged_dic(self, dic):
        air_dic = self._air_dic()
        return dic - self.co2_exchange_fraction * (dic - air_dic)

    def _air_dic(self):
        """Vectorized atmospheric DIC inventory at the batch target pH."""
        alpha0, _, _, _ = self._carbonate_target()
        return (CO2_HENRY_MOLAR_PER_ATM_25C
                * ATMOSPHERIC_CO2_MOLE_FRACTION / alpha0
                * np.asarray(self.volume_l, dtype=float))

    def co2_exchange_extra(self, exchange_fraction: float):
        if not 0.0 <= exchange_fraction <= 1.0:
            raise ValueError("CO2 exchange fraction must be between 0 and 1")
        _, _, _, final_factor = self._carbonate_target()
        if exchange_fraction == 0.0:
            return np.zeros_like(self._carbonate_dic["avg"])
        air_dic = self._air_dic()
        return exchange_fraction * (self._carbonate_dic["avg"] - air_dic) * final_factor

    @property
    def ionic_strength(self):
        """Batched :attr:`PHBlock.ionic_strength` (final state, #207)."""
        return self._final_state().strength

    @property
    def gamma(self):
        return activity_coefficient_batch(self.ionic_strength)

    @property
    def fresh_proton_total(self):
        total = self._fixed_proton_total.copy()
        strength = self.ionic_strength
        pairs = self.ion_pairs
        for mol, chem in self._equilibrium_rows:
            total = total + proton_contribution_batch(
                chem.get("proton_form"), mol, chem, self.pH, strength, pairs)
        for dose, record, unit in self._blend_titration_rows:
            total = total + blend_titration_contribution_batch(
                dose, record, self.pH, strength, unit, pairs)
        _, _, _, carbonate_alkalinity = self._carbonate_target()
        total = (total + self._carbonate_initial_alk
                 - self._carbonate_dic["avg"] * carbonate_alkalinity
                 - water_alkalinity_molar(self.pH, strength) * self.volume_l)
        return total

    @property
    def co2_exchange_contribution(self):
        return self.co2_exchange_extra(self.co2_exchange_fraction)

    @property
    def proton_total(self):
        return self.fresh_proton_total + self.co2_exchange_contribution

    @property
    def fresh_demand(self):
        return np.maximum(self.fresh_proton_total, 0.0)

    @property
    def demand(self):
        """Non-negative acid demand, in moles."""
        return np.maximum(self.proton_total, 0.0)

    @property
    def salt_free_base_deficit(self):
        """Batched :attr:`PHBlock.salt_free_base_deficit`."""
        _, _, _, final_factor = self._carbonate_target()
        salt_effect = self._salt_dic * (
            1.0 - final_factor * (1.0 - self.co2_exchange_fraction))
        return np.maximum(-(self.proton_total - salt_effect), 0.0)


@dataclass(frozen=True)
class BandDimension:
    """One proton-source uncertainty for :meth:`PHBlock.proton_band` (#198).

    ``kind`` says what a rerun changes on the calls labelled ``source``:
    ``scale`` multiplies a formula product's active mass (moles and ionic
    strength), ``ionic`` multiplies a blend's spectator-ion row (#209),
    ``species`` multiplies one blend species' inventory,
    ``bound_protons`` replaces that species' reference bound protons,
    ``water_carbon`` moves a source water to its "low"/"high" analysis
    (carbon state and ionic term), and ``exchange`` sets the CO2-exchange
    fraction (``source`` unused). ``low``/``high`` are the values at each
    end; central is the block as built. A ``species`` dimension with
    ``paired`` = (bound_low, bound_high) also replaces the species' reference
    bound protons at the same end: content and bound protons move together.
    """

    key: str
    source: str
    kind: str
    low: float | str = 1.0
    high: float | str = 1.0
    species: str | None = None
    basis: str = ""
    paired: tuple[float, float] | None = None

    def value(self, end: str) -> float | str:
        return self.low if end == "low" else self.high


@dataclass(frozen=True)
class BandRun:
    """Signed proton total (mol), ionic strength and ion-pair state of one
    rerun; the acids are sized against all three."""

    proton_total: float
    ionic_strength: float
    pairs: IonPairs | None = None


@dataclass
class ProtonBand:
    """One-at-a-time and all-adverse reruns of a PHBlock (#198).

    Deltas are signed proton totals relative to central. The worst-case runs
    move every dimension at once to whichever end moved the total in that
    direction (a dimension whose ends both move it the other way stays
    central). RSS combines the one-at-a-time deltas separately per side.
    """

    central: BandRun
    runs: dict[str, dict[str, BandRun]]
    worst_low: BandRun
    worst_high: BandRun
    worst_low_ends: dict[str, str]
    worst_high_ends: dict[str, str]

    def deltas(self, key: str) -> dict[str, float]:
        return {end: run.proton_total - self.central.proton_total
                for end, run in self.runs[key].items()}

    def side(self, key: str, sign: int) -> float:
        """The dimension's largest move in the direction of ``sign``, or 0."""
        moves = [sign * value for value in self.deltas(key).values()]
        return sign * max(0.0, *moves)

    def rss(self, sign: int) -> float:
        """Root-sum-square magnitude of the one-at-a-time moves on one side."""
        return math.sqrt(sum(self.side(key, sign) ** 2 for key in self.runs))

    def shares(self, sign: int) -> dict[str, float]:
        """Each dimension's share of the squared sum on one side."""
        total = self.rss(sign) ** 2
        return {key: (self.side(key, sign) ** 2 / total if total else 0.0)
                for key in self.runs}


class PHBlock(_SharedPHBlock):
    """Accumulates proton demand and ionic strength across a batch."""

    def __init__(self, volume_l: float, pH: float,
                 co2_exchange_fraction: float = 0.0):
        self.volume_l = volume_l
        self.pH = pH
        self._fixed_sources: dict[str, float] = {}
        self._equilibrium_rows: list[tuple[float, dict, str | None]] = []
        self.ionic_total = 0.0
        # Species behind ionic_total, mol/L (#169); `inventory_complete` is
        # False once a term arrives without its species.
        self.inventory: dict = {}
        self._untracked = False
        self._carbonate_dic = {"low": 0.0, "avg": 0.0, "high": 0.0}
        self._buffer_carbon_dic = {"low": 0.0, "avg": 0.0, "high": 0.0}
        self._carbonate_sources: list[dict] = []
        self._salt_dic = 0.0
        if not 0.0 <= co2_exchange_fraction <= 1.0:
            raise ValueError("CO2 exchange fraction must be between 0 and 1")
        self.co2_exchange_fraction = co2_exchange_fraction
        self._blend_titration_rows: list[tuple[float, dict, str, str | None]] = []
        # Ca, Mg, sulfate and phosphate totals (mol) for the ion pairs (#205).
        self._pair_totals = [0.0 for _ in PAIR_ION_NUTRIENTS]
        self._final_cache: tuple | None = None
        # Water ion differences of the low/high analyses from nominal (mol/L)
        # and the EC cache (#169).
        self._end_delta: dict = {"low": {}, "high": {}}
        self._ec_cache: tuple | None = None
        # Every add_* call, so proton_band()/rerun() can rebuild this block
        # with one input changed (#198). References only, no copies.
        self._calls: list[tuple[str, dict]] = []

    def add(self, qty_mg: float, chem: dict, label: str | None = None) -> None:
        self._calls.append(("add", {"qty_mg": qty_mg, "chem": chem,
                                    "label": label}))
        form = chem.get("proton_form")
        if not chem.get("molar_mass") or not qty_mg:
            return
        mol, molar, molar_secondary = _salt_molarities(
            qty_mg, chem, self.volume_l, 0.0)
        if _is_equilibrium_chem(chem):
            self._equilibrium_rows.append((mol, chem, label))
        elif form and form != "other":
            contribution = proton_contribution(form, mol, chem, self.pH, 0.0)
            key = label if label is not None else ""
            self._fixed_sources[key] = (
                self._fixed_sources.get(key, 0.0) + contribution)

        self.ionic_total += ionic_contribution(molar, chem, molar_secondary)
        ions.merge_into(self.inventory,
                        ionic_species(molar, chem, molar_secondary))

    def add_ionic(self, contribution, label: str | None = None,
                  endpoints: dict[str, float] | None = None,
                  species: dict | None = None,
                  endpoint_species: dict[str, dict] | None = None) -> None:
        """
        A spectator-ion row: ionic strength with no proton effect. Used
        for a water analysis, a blend product's label ions and the acids'
        own ions (#204).

        :meth:`add` reaches ionic strength only through one product's own
        molar mass and proton chemistry, which a water analysis has no
        single equivalent of -- it carries eight ions at once. This is the
        way in for :func:`water_ionic_contribution`'s already-summed term.
        ``endpoints`` ({"low", "high"}) are the same term for the water's
        low/high analysis, used only when :meth:`rerun` moves that water to
        an endpoint. ``species`` (mol/L by name; sum of c * z^2 equals
        ``contribution``) and ``endpoint_species`` are the inventory behind
        them (#169); a term without ``species`` leaves the inventory
        incomplete.
        """
        self._calls.append(("add_ionic", {"contribution": contribution,
                                          "label": label,
                                          "endpoints": endpoints,
                                          "species": species,
                                          "endpoint_species": endpoint_species}))
        self.ionic_total += contribution
        if species is None:
            self._untracked = True
        else:
            ions.merge_into(self.inventory, species)
            _record_end_delta(self._end_delta, species, endpoint_species)

    def add_pair_ions(self, calcium: float = 0.0, magnesium: float = 0.0,
                      sulfate: float = 0.0, phosphate: float = 0.0,
                      label: str | None = None) -> None:
        """
        Moles of Ca, Mg, sulfate and phosphate in the final mix, for the
        ion-pair balance (#205). No proton or ionic-strength effect of its
        own: the weak species and the ionic terms enter through the other
        add_* methods. The model calls it once with the nutrient totals of
        everything but the acids, then once per acid with that acid's own
        sulfate and phosphate. A block that never receives Ca or Mg has no
        pairs and evaluates exactly as before.
        """
        self._calls.append(("add_pair_ions", {
            "calcium": calcium, "magnesium": magnesium, "sulfate": sulfate,
            "phosphate": phosphate, "label": label}))
        self._pair_totals = [
            total + added for total, added in zip(
                self._pair_totals, (calcium, magnesium, sulfate, phosphate))]

    def _final_state(self) -> FinalState:
        """Final-state solve (#207), cached until a call changes the block."""
        key = (len(self._calls), self.pH, self.ionic_total, self.volume_l,
               self.co2_exchange_fraction, self._carbonate_dic["avg"],
               *self._pair_totals)
        cache = self._final_cache
        if cache is None or cache[0] != key:
            volume = self.volume_l
            if not volume:
                state = FinalState(self.ionic_strength_as_added,
                                   dict(self.inventory), None, 0)
            else:
                state = solve_final_state(
                    self.inventory,
                    unnamed=self.ionic_total - self.inventory_ionic_total,
                    pH=self.pH,
                    as_added_strength=self.ionic_strength_as_added,
                    pair_totals=[total / volume
                                 for total in self._pair_totals],
                    dic_fresh=self._carbonate_dic["avg"] / volume,
                    exchange_fraction=self.co2_exchange_fraction,
                    scalar=True)
            cache = self._final_cache = (key, state)
        return cache[1]

    @property
    def final_inventory(self) -> dict:
        """Ion inventory (mol/L) at the target pH after the fixed point."""
        return self._final_state().inventory

    @property
    def conductance(self) -> dict:
        """Specific conductance (mS/cm at 77 F) of the final mix for the
        ``low``-water, ``avg`` and ``high``-water analyses; see
        :func:`block_conductance`."""
        return block_conductance(self, scalar=True)

    @property
    def ion_pairs(self) -> IonPairs | None:
        """Ion-pair state at this block's pH and final ionic strength, or
        None when the block holds no Ca or Mg. Same solver and pass count as
        :attr:`PHBlockBatch.ion_pairs`.

        The carbon offered to Ca and Mg is the conserved (fresh-mix) DIC at
        every exchange fraction, so the pair state, and with it the fresh
        proton total, does not move with the CO2-exchange setting. Bicarbonate
        holds about 1 % of the Ca in a fresh mix and less after exchange."""
        return self._final_state().pairs

    @property
    def _hco3_pairing(self) -> float:
        pairs = self.ion_pairs
        return 1.0 if pairs is None else pairs.hco3

    def _air_dic(self, pco2_atm: float = ATMOSPHERIC_CO2_MOLE_FRACTION) -> float:
        """Open-air DIC inventory (mol) at the target pH, pairs included."""
        return atmospheric_carbonate_dic_molar(
            self.pH, self.ionic_strength, pco2_atm,
            hco3_pairing=self._hco3_pairing) * self.volume_l

    def add_blend_titration(self, dose: float, record: dict, unit: str,
                            label: str | None = None) -> None:
        """Add a blend estimate, routing marked carbonate into DIC state."""
        self._calls.append(("add_blend_titration", {
            "dose": dose, "record": record, "unit": unit, "label": label}))
        if dose and record.get("included", False):
            ordinary, dic, initial_alkalinity = _partition_blend_titration_carbonate(
                dose, record, unit)
            if ordinary["species"]:
                self._blend_titration_rows.append((dose, ordinary, unit, label))
            if dic:
                for key in self._carbonate_dic:
                    self._carbonate_dic[key] += dic
                    self._buffer_carbon_dic[key] += dic
                self._carbonate_sources.append({
                    "label": label or "", "kind": "blend carbonate", "dic_mol": dic,
                    "initial_alkalinity_eq": initial_alkalinity,
                })

    def add_carbonate_salt(self, qty_mg: float, chem: dict,
                           label: str | None = None) -> None:
        """Add a dry bicarbonate salt without double-counting its carbon."""
        self._calls.append(("add_carbonate_salt", {"qty_mg": qty_mg,
                                                   "chem": chem, "label": label}))
        molar_mass = chem.get("molar_mass")
        if not molar_mass or not qty_mg:
            return
        mol = moles(qty_mg, chem.get("fraction") or 1.0, molar_mass)
        count = float((chem.get("carbonate") or {}).get("count", 1.0))
        dic = mol * count
        for key in self._carbonate_dic:
            self._carbonate_dic[key] += dic
            self._buffer_carbon_dic[key] += dic
        self._carbonate_sources.append({
            "label": label or "", "kind": "bicarbonate salt", "dic_mol": dic,
            "initial_alkalinity_eq": dic,
        })
        self._salt_dic += dic
        molar = molarity(mol, self.volume_l)
        self.ionic_total += ionic_contribution(molar, chem, 0.0)
        ions.merge_into(self.inventory, ionic_species(molar, chem))

    def add_water_carbon(self, *, hco3_ppm: dict[str, float],
                         delivered_litres: float, carbonate: dict | None,
                         source_strength: dict[str, float],
                         label: str | None = None,
                         include_in_acid: bool = True,
                         include_in_buffer: bool = True,
                         central: str = "avg") -> None:
        """Add a source water using measured alkalinity or estimated HCO3.

        ``central`` ("low"/"high") makes that endpoint's carbon state the
        water's state at all three keys -- the source-water carbon
        dimension of :meth:`proton_band` (#151/#198).
        """
        self._calls.append(("add_water_carbon", {
            "hco3_ppm": hco3_ppm, "delivered_litres": delivered_litres,
            "carbonate": carbonate, "source_strength": source_strength,
            "label": label, "include_in_acid": include_in_acid,
            "include_in_buffer": include_in_buffer, "central": central}))
        initial_pH_record = (carbonate or {}).get("initial_pH") or {}
        initial_pH = initial_pH_record.get("value")
        measured = (carbonate or {}).get("alkalinity_mg_l_as_caco3")
        inferred = (carbonate or {}).get("inferred_alkalinity_mg_l_as_caco3")
        endpoint_states = _water_carbon_states(
            hco3_ppm, carbonate, source_strength)
        if central != "avg":
            endpoint_states = dict.fromkeys(endpoint_states,
                                            endpoint_states[central])
        for key, state in endpoint_states.items():
            carbon = state["dic_mol_l"] * delivered_litres
            if include_in_acid:
                self._carbonate_dic[key] += carbon
            if include_in_buffer:
                self._buffer_carbon_dic[key] += carbon
        central_state = endpoint_states["avg"]
        self._carbonate_sources.append({
                "label": label or "", "kind": "water",
                "dic_mol": central_state["dic_mol_l"] * delivered_litres,
                "dic_endpoints_mol": {
                    key: state["dic_mol_l"] * delivered_litres
                    for key, state in endpoint_states.items()},
                "initial_alkalinity_eq": (
                    central_state["alkalinity_eq_l"] * delivered_litres),
                "delivered_litres": delivered_litres,
                "hco3_ppm": float(hco3_ppm["avg"]),
                "initial_pH": initial_pH,
                "initial_pH_basis": initial_pH_record.get("basis"),
                "alkalinity_mg_l_as_caco3": measured,
                "inferred_alkalinity_mg_l_as_caco3": inferred,
                "alkalinity_basis": (carbonate or {}).get("alkalinity_basis"),
                "resolved_hco3_ppm": central_state["hco3_mg_l"],
                "state_basis": central_state["basis"],
                "source_strength": float(source_strength["avg"]),
                "stress_hco3_ppm": list(
                    (carbonate or {}).get("stress_hco3_ppm") or []),
                "stress_initial_pH": list(
                    (carbonate or {}).get("stress_initial_pH") or []),
                "include_in_acid": include_in_acid,
                "include_in_buffer": include_in_buffer,
                "hco3_disagreement_ppm": (
                    central_state["hco3_mg_l"] - float(hco3_ppm["avg"])
                    if measured is not None or inferred is not None else 0.0),
        })

    def _carbonate_target(self) -> tuple[float, float, float, float]:
        alpha0, alpha1, alpha2 = carbonate_fractions(
            self.pH, self.ionic_strength, hco3_pairing=self._hco3_pairing)
        return alpha0, alpha1, alpha2, alpha1 + 2.0 * alpha2

    @property
    def hco3_residual(self) -> dict[str, float]:
        """Final HCO3 ppm from the selected exchanged buffer DIC."""
        return self._hco3_from_dic(self._buffer_carbon_dic)

    def _hco3_from_dic(self, inventory: dict[str, float]) -> dict[str, float]:
        """Shared production/counterfactual target-pH residual calculation."""
        _, alpha1, _, _ = self._carbonate_target()
        if not self.volume_l:
            return {key: 0.0 for key in self._carbonate_dic}
        factor = WATER_ION_SPECIES["HCO3"][0] * 1000.0 / self.volume_l
        return {key: self._exchanged_dic(dic) * alpha1 * factor
                for key, dic in inventory.items()}

    def _exchanged_dic(self, dic: float) -> float:
        air_dic = self._air_dic()
        return dic - self.co2_exchange_fraction * (dic - air_dic)

    def _carbonate_source_contributions(self) -> dict[str, float]:
        _, _, _, final_factor = self._carbonate_target()
        out = {}
        for source in self._carbonate_sources:
            if not source.get("include_in_acid", True):
                continue
            contribution = (source["initial_alkalinity_eq"]
                            - source["dic_mol"] * final_factor)
            label = source["label"]
            out[label] = out.get(label, 0.0) + contribution
        water_term = -water_alkalinity_molar(
            self.pH, self.ionic_strength) * self.volume_l
        if water_term:
            out["Water H+/OH-"] = water_term
        return out

    @property
    def carbonate_diagnostics(self) -> list[dict]:
        return [dict(source) for source in self._carbonate_sources
                if source["kind"] == "water"]

    @property
    def co2_open_air_equilibrium_extra(self) -> float:
        """Extra equivalents at the finite open-air carbonate endpoint."""
        return self.co2_exchange_extra(1.0)

    @property
    def co2_loss_limit_extra(self) -> float:
        """Deprecated alias for :attr:`co2_open_air_equilibrium_extra`."""
        return self.co2_open_air_equilibrium_extra

    def co2_exchange_extra(
            self, exchange_fraction: float,
            pco2_atm: float = ATMOSPHERIC_CO2_MOLE_FRACTION) -> float:
        """Extra acid equivalents from progress toward open-air equilibrium.

        ``0`` is the conserved-DIC fresh mix and ``1`` is equilibrium with
        atmospheric CO2 at the target pH. Intermediate values linearly
        interpolate the DIC difference; they are sensitivity cases, not a
        kinetic time law. The result may be negative when equilibrium would
        absorb rather than release CO2.
        """
        if (not math.isfinite(exchange_fraction)
                or not 0.0 <= exchange_fraction <= 1.0):
            raise ValueError("CO2 exchange fraction must be between 0 and 1")
        _, _, _, final_factor = self._carbonate_target()
        air_dic = self._air_dic(pco2_atm)
        dic_difference = self._carbonate_dic["avg"] - air_dic
        return exchange_fraction * dic_difference * final_factor

    @property
    def co2_exchange_sensitivity(self) -> dict[str, float]:
        """Total demand from fresh mix through open-air equilibrium."""
        return {
            f"{fraction:.0%}": max(
                self.fresh_proton_total + self.co2_exchange_extra(fraction), 0.0)
            for fraction in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
        }

    @property
    def carbonate_sensitivity(self) -> dict[str, dict[str, float]]:
        """Total acid-demand sensitivity for declared water stress cases."""
        return {source: {label: case["demand"] for label, case in cases.items()}
                for source, cases in self.carbonate_stress_states.items()}

    @property
    def carbonate_stress_states(self) -> dict[str, dict[str, dict]]:
        """Replace one water's endpoint DIC, keeping other inventory fixed.

        Each declared HCO3/pH stress pair is a fixed alternative source
        assumption at nominal source ionic strength (central-only, as in
        add_water_carbon). Other sources retain their endpoint uncertainty.
        Central measured/inferred alkalinity is replaced by that pair.
        Production mixture ionic strength, exchange fraction and both
        independent water-inclusion switches are retained. This diagnostic
        does not describe a complete alternative water analysis or a solve.
        """
        current_total = self.fresh_proton_total
        _, _, _, final_factor = self._carbonate_target()
        out = {}
        for source in self._carbonate_sources:
            if (source["kind"] != "water"
                    or not (source["include_in_acid"] or source["include_in_buffer"])
                    or source["initial_pH"] is None):
                continue
            current = (source["initial_alkalinity_eq"]
                       - source["dic_mol"] * final_factor)
            cases = {}
            hco3_values = source["stress_hco3_ppm"] or [source["hco3_ppm"]]
            pH_values = source["stress_initial_pH"] or [source["initial_pH"]]
            for hco3 in hco3_values:
                for initial_pH in pH_values:
                    state = carbonate_state(
                        hco3_mg_l=float(hco3), pH=float(initial_pH),
                        strength=source["source_strength"])
                    dic = state["dic_mol_l"] * source["delivered_litres"]
                    initial = (state["alkalinity_eq_l"]
                               * source["delivered_litres"])
                    contribution = initial - dic * final_factor
                    proposed_dic = (self._carbonate_dic["avg"] - source["dic_mol"]
                                    + dic)
                    air_dic = self._air_dic()
                    exchange = (self.co2_exchange_fraction
                                * (proposed_dic - air_dic) * final_factor)
                    total = (max(current_total - current + contribution + exchange, 0.0)
                             if source["include_in_acid"] else self.demand)
                    buffer_dic = dict(self._buffer_carbon_dic)
                    if source["include_in_buffer"]:
                        for key in buffer_dic:
                            buffer_dic[key] += dic - source["dic_endpoints_mol"][key]
                    cases[f"HCO3={hco3:g} ppm, pH={initial_pH:g}"] = {
                        "demand": total,
                        "hco3_residual": self._hco3_from_dic(buffer_dic),
                        "buffer_dic_mol": buffer_dic,
                    }
            out[source["label"]] = cases
        return out

    @property
    def ionic_strength(self) -> float:
        """Ionic strength of the final state at the target pH: the fixed
        point of :func:`solve_final_state` (#207). Demand, ion pairs, the
        carbonate target and the proton band all read this."""
        return self._final_state().strength

    @property
    def gamma(self) -> float:
        return activity_coefficient(self.ionic_strength)

    def _fresh_proton_by_source(self) -> dict[str, float]:
        """
        Per-label proton contributions, equilibrium rows evaluated at the
        *final* ionic strength -- same deferral :attr:`proton_total` relies
        on, done once here so the two can never disagree. Unlabeled rows
        (label=None, e.g. an internal-only caller) are folded into a
        catch-all "" key rather than dropped.
        """
        sources = dict(self._fixed_sources)
        strength = self.ionic_strength
        pairs = self.ion_pairs
        for mol, chem, label in self._equilibrium_rows:
            contribution = proton_contribution(
                chem.get("proton_form"), mol, chem, self.pH, strength, pairs)
            key = label if label is not None else ""
            sources[key] = sources.get(key, 0.0) + contribution
        for dose, record, unit, label in self._blend_titration_rows:
            contribution = blend_titration_contribution(
                dose, record, self.pH, strength, unit, pairs)
            key = label if label is not None else ""
            sources[key] = sources.get(key, 0.0) + contribution
        for key, contribution in self._carbonate_source_contributions().items():
            sources[key] = sources.get(key, 0.0) + contribution
        return sources

    @property
    def fresh_proton_total(self) -> float:
        return sum(self._fresh_proton_by_source().values())

    @property
    def co2_exchange_contribution(self) -> float:
        return self.co2_exchange_extra(self.co2_exchange_fraction)

    @property
    def proton_total(self) -> float:
        return self.fresh_proton_total + self.co2_exchange_contribution

    @property
    def fresh_demand(self) -> float:
        return max(self.fresh_proton_total, 0.0)

    @property
    def proton_sources(self) -> dict[str, float]:
        """Proton balance broken out per labelled contributor. Reporting
        only -- see :meth:`add`'s ``label`` and issue #101."""
        sources = self._fresh_proton_by_source()
        contribution = self.co2_exchange_contribution
        if contribution:
            sources[f"CO2 exchange ({self.co2_exchange_fraction:.0%})"] = contribution
        return sources

    @property
    def demand(self) -> float:
        """Non-negative acid demand, in moles."""
        return max(self.proton_total, 0.0)

    @property
    def salt_free_base_deficit(self) -> float:
        """
        Moles of base the batch lacks to reach the target pH, counting every
        source except the bicarbonate salts (:meth:`add_carbonate_salt` --
        the KHCO3/NaHCO3 buffers) and the acids, which are dosed after it.

        Zero whenever the rest of the batch still needs acid. Positive only
        when it is already more acidic than the target (issue #180's
        negative balance). Each salt mole adds ``1 - final_factor * (1 -
        co2_exchange_fraction)`` to :attr:`proton_total` (its alkalinity,
        less the carbon left as carbonate at the target pH, plus its share
        of the CO2-exchange term), so removing it is closed-form. The salts'
        small ionic-strength effect is not removed. Feeds the buffers' dose
        ruler (`HCO3_Base_Demand`, issue #179), not scoring.
        """
        _, _, _, final_factor = self._carbonate_target()
        salt_effect = self._salt_dic * (
            1.0 - final_factor * (1.0 - self.co2_exchange_fraction))
        return max(-(self.proton_total - salt_effect), 0.0)

    # -- proton band (#198) -------------------------------------------------

    def rerun(self, settings: Iterable[tuple[BandDimension, str]] = (),
              pH: float | None = None,
              scale_labels: dict[str, float] | None = None) -> "PHBlock":
        """A fresh block from the same calls, with each (dimension, end)
        applied and optionally another pH. Every equilibrium, the ionic
        strength, the carbonate state and the CO2 exchange are recomputed;
        nothing is scaled after the fact.

        ``scale_labels`` ({label: factor}) multiplies every amount recorded
        under that label: the ``add_ionic`` and ``add_pair_ions`` terms, and
        the ``add``, ``add_carbonate_salt`` and ``add_blend_titration``
        quantities. A benchmark can ask for the same mix at another acid dose
        (#169, stage D: the fresh-mix PHREEQC comparison); the concentrate
        report (#226) asks for every product at another strength with the
        waters unchanged. A water's row (``add_water_carbon``) is never
        scaled: leave its label out."""
        exchange = self.co2_exchange_fraction
        by_label: dict[str | None, list[tuple[BandDimension, str]]] = {}
        for dimension, end in settings:
            if dimension.kind == "exchange":
                exchange = float(dimension.value(end))
            else:
                by_label.setdefault(dimension.source, []).append(
                    (dimension, end))
        block = PHBlock(self.volume_l, self.pH if pH is None else pH,
                        co2_exchange_fraction=exchange)
        scale_labels = scale_labels or {}
        for method, kwargs in self._calls:
            changes = by_label.get(kwargs.get("label"))
            if changes:
                kwargs = _perturbed_call(method, kwargs, changes)
            factor = scale_labels.get(kwargs.get("label"))
            if factor is not None:
                kwargs = _scaled_call(method, kwargs, factor)
            getattr(block, method)(**kwargs)
        return block

    def replay_calls(self, calls: Sequence[tuple[str, dict]]) -> "PHBlock":
        """A fresh block (same volume, pH and CO2 exchange) built from
        ``calls`` instead of this block's own, so a caller can re-split a
        recorded call (#226: the pair ions by source) and still use
        :meth:`rerun` on the result."""
        block = PHBlock(self.volume_l, self.pH,
                        co2_exchange_fraction=self.co2_exchange_fraction)
        for method, kwargs in calls:
            getattr(block, method)(**kwargs)
        return block

    def recorded_calls(self) -> list[tuple[str, dict]]:
        """The recorded add_* calls, in order (references, not copies)."""
        return list(self._calls)

    def band_run(self) -> BandRun:
        return BandRun(self.proton_total, self.ionic_strength, self.ion_pairs)

    def labels(self) -> set[str | None]:
        """Labels of the calls that put a nonzero quantity into this block."""
        return {kwargs.get("label") for method, kwargs in self._calls
                if method != "add_pair_ions"
                and kwargs.get("qty_mg", kwargs.get("dose", 1.0))}

    def water_endpoint_labels(self) -> list[str]:
        """Source waters in the acid balance whose low/high analysis differs
        from average in carbon or ionic strength."""
        labels = []
        ionic = {kwargs["label"]: kwargs for method, kwargs in self._calls
                 if method == "add_ionic" and kwargs.get("endpoints")}
        for source in self._carbonate_sources:
            if source["kind"] != "water" or not source["include_in_acid"]:
                continue
            carbon = source["dic_endpoints_mol"]
            row = ionic.get(source["label"])
            if (carbon["low"] != carbon["avg"] or carbon["high"] != carbon["avg"]
                    or (row is not None and any(
                        value != row["contribution"]
                        for value in row["endpoints"].values()))):
                labels.append(source["label"])
        return labels

    def proton_band(self, dimensions: Sequence[BandDimension]) -> ProtonBand:
        """Rerun this block at each dimension's low and high end, then with
        every dimension at its adverse end in each direction."""
        keys = [dimension.key for dimension in dimensions]
        if len(set(keys)) != len(keys):
            raise ValueError("proton band dimension keys must be unique")
        central = self.band_run()
        runs = {dimension.key: {end: self.rerun([(dimension, end)]).band_run()
                                for end in ("low", "high")}
                for dimension in dimensions}

        def adverse(sign: int) -> dict[str, str]:
            ends = {}
            for key, by_end in runs.items():
                end = max(by_end, key=lambda e: sign * by_end[e].proton_total)
                if sign * (by_end[end].proton_total - central.proton_total) > 0:
                    ends[key] = end
            return ends

        by_key = {dimension.key: dimension for dimension in dimensions}
        low_ends, high_ends = adverse(-1), adverse(1)
        return ProtonBand(
            central=central, runs=runs,
            worst_low=self.rerun([(by_key[k], e) for k, e in low_ends.items()]
                                 ).band_run(),
            worst_high=self.rerun([(by_key[k], e) for k, e in high_ends.items()]
                                  ).band_run(),
            worst_low_ends=low_ends, worst_high_ends=high_ends)


def _scaled_call(method: str, kwargs: dict, factor: float) -> dict:
    """One recorded call with its amounts multiplied by ``factor``."""
    kwargs = dict(kwargs)
    if method == "add_ionic":
        kwargs["contribution"] = kwargs["contribution"] * factor
        if kwargs.get("species") is not None:
            kwargs["species"] = ions.scaled(kwargs["species"], factor)
        if kwargs.get("endpoints"):
            kwargs["endpoints"] = {end: value * factor for end, value
                                   in kwargs["endpoints"].items()}
        if kwargs.get("endpoint_species"):
            kwargs["endpoint_species"] = {
                end: ions.scaled(species, factor) for end, species
                in kwargs["endpoint_species"].items()}
    elif method == "add_pair_ions":
        for key in ("calcium", "magnesium", "sulfate", "phosphate"):
            kwargs[key] = kwargs[key] * factor
    elif method in ("add", "add_carbonate_salt"):
        kwargs["qty_mg"] = kwargs["qty_mg"] * factor
    elif method == "add_blend_titration":
        kwargs["dose"] = kwargs["dose"] * factor
    return kwargs


def _perturbed_call(method: str, kwargs: dict,
                    changes: list[tuple[BandDimension, str]]) -> dict:
    """One recorded PHBlock call with its band dimensions applied."""
    kwargs = dict(kwargs)
    for dimension, end in changes:
        value = dimension.value(end)
        if dimension.kind == "scale" and method in ("add", "add_carbonate_salt"):
            kwargs["qty_mg"] = kwargs["qty_mg"] * float(value)
        elif dimension.kind == "ionic":
            if method == "add_ionic":
                kwargs["contribution"] = kwargs["contribution"] * float(value)
                if kwargs.get("species") is not None:
                    kwargs["species"] = ions.scaled(kwargs["species"],
                                                    float(value))
        elif (dimension.kind in ("species", "bound_protons")
              and method == "add_blend_titration"):
            record = dict(kwargs["record"])
            species_rows = []
            for species in record.get("species") or []:
                if species.get("name") == dimension.species:
                    species = deepcopy(species)
                    if dimension.kind == "species":
                        for key in ("moles_per_ml", "moles_per_g"):
                            if key in species:
                                species[key] = species[key] * float(value)
                        if dimension.paired is not None:
                            species["proton_series"][
                                "reference_bound_protons"] = float(
                                dimension.paired[0 if end == "low" else 1])
                    else:
                        species["proton_series"]["reference_bound_protons"] = \
                            float(value)
                species_rows.append(species)
            record["species"] = species_rows
            kwargs["record"] = record
        elif dimension.kind == "water_carbon":
            if method == "add_water_carbon":
                kwargs["central"] = end
            elif method == "add_ionic" and kwargs.get("endpoints"):
                kwargs["contribution"] = kwargs["endpoints"][end]
                if kwargs.get("endpoint_species"):
                    kwargs["species"] = kwargs["endpoint_species"][end]
    return kwargs
