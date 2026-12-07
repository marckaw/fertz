"""
Ion inventory and conductance (issue #169, with #207's ionic strength).

An *inventory* is a dict ``{species name: mol/L}`` whose values are floats
(scalar path) or ``(N,)`` arrays (batch path). The pH block builds one beside
its ionic-strength sum, so every term of ``PHBlock.ionic_total`` has a named
species behind it. Sum of c * z^2 over the inventory equals ``ionic_total`` to
rounding; ``tests`` hold that to 1e-12 relative on every saved recipe.

Species table
-------------
``SPECIES`` maps a name to :class:`Species` (charge, tracer diffusion
coefficient ``dw`` in m^2/s at 25 C and PHREEQC's two ion-size parameters).
The values are the first ``-dw`` numbers of ``phreeqc-pipeline/vendor/phreeqc.dat``
(PHREEQC v3.7.3); ``dw_a`` and ``dw_a2`` default to PHREEQC's own defaults
(1.6 and 4.73) where the database line gives only ``dw``. A species whose
``dw`` is ``None`` has no conductance in PHREEQC either (it skips them), so it
carries charge for the ionic strength and nothing for EC. Molar masses are not
kept: the inventory is in mol/L and no consumer needs them.

Conductance
-----------
:func:`specific_conductance` ports ``Phreeqc::calc_SC()`` (phreeqc3 v3.7.3,
``src/basicsubs.cpp``) at 25 C, where PHREEQC's viscosity ratio is 1 and the
``dw_t`` temperature factor is 1. For each charged species::

    ka = DH_B * a2 * sqrt(I) / (1 + I**0.75)
    ff = exp(-a * DH_A * |z| * sqrt(I) / (1 + ka))
    SC = sum( m * z**2 * dw * ff )  *  F**2 / (R * T)

with ``m`` in mol/kg water (PHREEQC's molality; here mol/L divided by
``WATER_DENSITY_KG_L``), F in C/mol, R*T in J/mol. SI units give S/m; the
function returns mS/cm (x 10). ``I`` is the ionic strength the caller passes;
PHREEQC uses its own ``mu``. This uses the model's I, not PHREEQC's.

Organic ions
------------
Gluconate, glycinate, the EDTA and EDDHA complexes and the unlisted counter-ion
pool share one ``ORGANIC_ION_DW``: acetate's limiting conductivity, 40.9
S cm^2/mol (CRC Handbook of Chemistry and Physics, Vanysek, "Ionic
Conductivity and Diffusion at Infinite Dilution"; read via
https://www.aqion.de/sd/77?page=5, retrieved 2026-11-19), which gives
D = lambda R T / F^2 = 1.089e-9 m^2/s. No sourced gluconate, glycinate or
chelate value was found. Larger ions diffuse slower, so this proxy is an upper
bound on their conductance; the build report gives their EC share per recipe.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# SI constants (CODATA 2018), as PHREEQC's F_C_MOL and R_KJ_DEG_MOL.
FARADAY_C_MOL = 96485.33212
GAS_CONSTANT_J_MOL_K = 8.314462618
TEMPERATURE_K = 298.15
# Debye-Hueckel constants PHREEQC uses at 25 C (kg^0.5 mol^-0.5; A, and B in
# 1/Angstrom per sqrt(mol/kg)). Checked against PHREEQC's SC on 10 mM KCl in
# tests/test_ec.py.
DH_A = 0.5114
DH_B = 0.3288
DEFAULT_DW_A = 1.6      # PHREEQC defaults where phreeqc.dat gives no value
DEFAULT_DW_A2 = 4.73
# Mass of water per litre of solution at the strengths this model sees
# (mol/L -> mol/kg water). 25 C pure water is 0.99705 kg/L.
WATER_DENSITY_KG_L = 0.99705

# Acetate: lambda0 = 40.9 S cm^2/mol -> D = 40.9e-4 R T / F^2 (see docstring).
ORGANIC_ION_DW = 40.9e-4 * GAS_CONSTANT_J_MOL_K * TEMPERATURE_K / FARADAY_C_MOL ** 2

# z^2 per equivalent of a blend's unlisted counter-ion (#209); duplicated by
# chemistry.UNLISTED_ION_FILL, which sets the pool's charge magnitude.
UNLISTED_CHARGE = 1.5


class Species(NamedTuple):
    charge: float
    dw: float | None = None         # m^2/s at 25 C; None = no conductance
    dw_a: float | None = None       # PHREEQC -dw 3rd value
    dw_a2: float | None = None      # PHREEQC -dw 4th value


_O = ORGANIC_ION_DW
SPECIES: dict[str, Species] = {
    # phreeqc.dat v3.7.3 -dw lines (dw, dw_t omitted, dw_a, dw_a2).
    "H+": Species(1, 9.31e-9, 0.46, 1e-10),
    "OH-": Species(-1, 5.27e-9, 0.52, 1e-10),
    "Ca+2": Species(2, 0.793e-9, 3.4, 24.6),
    "Mg+2": Species(2, 0.705e-9, 2.4, 13.7),
    "Na+": Species(1, 1.33e-9, 1.52, 3.70),
    "K+": Species(1, 1.96e-9, 2.5, 21.0),
    "NH4+": Species(1, 1.98e-9, 0.95, 4.53),
    "Cl-": Species(-1, 2.03e-9, 1.6, 6.9),
    "SO4-2": Species(-2, 1.07e-9, 2.08, 13.4),
    "NO3-": Species(-1, 1.9e-9, 1.85, 3.85),
    "HCO3-": Species(-1, 1.18e-9, 1.43, 1e-10),
    "CO3-2": Species(-2, 0.955e-9, 1.12, 2.84),
    "Fe+2": Species(2, 0.719e-9),
    "Mn+2": Species(2, 0.688e-9),
    "Zn+2": Species(2, 0.715e-9),
    "Cu+2": Species(2, 0.733e-9),
    "Co+2": Species(2, 0.688e-9),        # no PHREEQC value: Mn+2's, a proxy
    "H2PO4-": Species(-1, 0.846e-9),
    "HPO4-2": Species(-2, 0.69e-9),
    "PO4-3": Species(-3, 0.612e-9),
    "HSO4-": Species(-1, 1.33e-9),
    "CaHCO3+": Species(1, 5.06e-10),
    "MgHCO3+": Species(1, 4.78e-10),
    "CaH2PO4+": Species(1),
    "MgH2PO4+": Species(1),
    # Neutral species: kept so a family's total can be summed.
    "H3PO4": Species(0), "NH3": Species(0), "H3BO3": Species(0, 1.1e-9),
    "H4SiO4": Species(0, 1.10e-9), "CaSO4": Species(0), "MgSO4": Species(0),
    "CaHPO4": Species(0), "MgHPO4": Species(0),
    # No PHREEQC -dw (PHREEQC leaves them out of SC).
    "S2O3-2": Species(-2), "MoO4-2": Species(-2), "Mo7O24-6": Species(-6),
    "B4O7-2": Species(-2), "B(OH)4-": Species(-1),
    "H3SiO4-": Species(-1), "H2SiO4-2": Species(-2),
    # Organic anions, complexes and the unlisted pool: one proxy diffusivity.
    "C6H11O7-": Species(-1, _O), "C2H4NO2-": Species(-1, _O),
    "EDTA-4": Species(-4, _O), "HEDTA-3": Species(-3, _O),
    "H2EDTA-2": Species(-2, _O),
    "FeEDTA-2": Species(-2, _O), "MnEDTA-2": Species(-2, _O),
    "ZnEDTA-2": Species(-2, _O), "CuEDTA-2": Species(-2, _O),
    "FeEDDHA-1": Species(-1, _O),
    "unlisted+": Species(UNLISTED_CHARGE, _O),
    "unlisted-": Species(-UNLISTED_CHARGE, _O),
}

# An ion of a product built or edited without species names (#169, stage C):
# one generic species per integer charge, at the organic proxy diffusivity.
# Its EC is an estimate; the ionic strength is exact.
for _z in range(1, 7):
    SPECIES[f"ion+{_z}"] = Species(_z, _O)
    SPECIES[f"ion-{_z}"] = Species(-_z, _O)


def generic_name(charge: float) -> str | None:
    """Generic species name for an unnamed ion of this charge, or None when
    the charge is not an integer from -6 to 6 (zero included)."""
    if charge != int(charge) or not 0 < abs(charge) <= 6:
        return None
    return f"ion{int(charge):+d}"


# Dissolved ion of each water-analysis nutrient (chemistry.WATER_ION_SPECIES).
WATER_SPECIES_NAMES = {
    "Ca": "Ca+2", "Mg": "Mg+2", "Na": "Na+", "K": "K+", "Cl": "Cl-",
    "S": "SO4-2", "NO3": "NO3-", "HCO3": "HCO3-",
}
# Blend label ions (chemistry.BLEND_ION_SPECIES / BLEND_TRACE_ION_SPECIES).
BLEND_SPECIES_NAMES = {
    "Ca": "Ca+2", "Mg": "Mg+2", "Na": "Na+", "K": "K+", "Cl": "Cl-",
    "S": "SO4-2", "NO3": "NO3-", "NH4": "NH4+",
    "Fe": "Fe+2", "Mn": "Mn+2", "Zn": "Zn+2", "Cu": "Cu+2", "Co": "Co+2",
    "Mo": "MoO4-2",
}
# Phosphate series states by charge, protonated first (H3PO4 ... PO4-3).
PHOSPHATE_STATE_NAMES = ("H3PO4", "H2PO4-", "HPO4-2", "PO4-3")


def charge(name: str) -> float:
    return SPECIES[name].charge


def add_to(inventory: dict, name: str | None, amount) -> None:
    """``inventory[name] += amount`` (mol/L), creating the entry. The key
    ``None`` holds the c * z^2 (not a concentration) of ions that carry no
    species name; an inventory with that key is incomplete."""
    if name is not None and name not in SPECIES:
        raise KeyError(f"unknown species {name!r}")
    previous = inventory.get(name)
    inventory[name] = amount if previous is None else previous + amount


def merge_into(inventory: dict, other: dict, scale=1.0) -> None:
    """Add every species of ``other`` (times ``scale``) into ``inventory``."""
    for name, amount in other.items():
        add_to(inventory, name, amount * scale)


def scaled(inventory: dict, factor) -> dict:
    return {name: amount * factor for name, amount in inventory.items()}


def charge_squared_sum(inventory: dict):
    """Sum of c * z^2 over ``inventory`` (the un-halved ionic-strength sum)."""
    total = 0.0
    for name, amount in inventory.items():
        if name is None:
            total = total + amount
            continue
        z = SPECIES[name].charge
        if z:
            total = total + amount * (z * z)
    return total


def net_charge(inventory: dict):
    """Sum of c * z (equivalents/L, cations positive)."""
    total = 0.0
    for name, amount in inventory.items():
        if name is None:
            continue
        z = SPECIES[name].charge
        if z:
            total = total + amount * z
    return total


# Species the benchmark's PHREEQC mix does not hold (issue #169, stage D). That
# mix is rebuilt from the nutrient totals of Ca, Mg, Na, K, NH4, Cl, S, N, P, C,
# B and Si, so the trace metals, Mo and thiosulfate (as S) are absent, and the
# organic proxy-diffusivity ions (chelates, the unlisted pool, generic ions) are
# replaced by the nitrate that closes PHREEQC's charge balance.
_NOT_IN_PHREEQC_MIX = frozenset({
    "Fe+2", "Mn+2", "Zn+2", "Cu+2", "Co+2", "MoO4-2", "Mo7O24-6", "S2O3-2"})


def phreeqc_comparable(inventory: dict) -> dict:
    """The inventory a PHREEQC mix built from the nutrient totals would hold:
    species outside that mix are dropped (see ``_NOT_IN_PHREEQC_MIX`` and the
    ``ORGANIC_ION_DW`` ions) and nitrate takes up the charge they carried, as
    the benchmark's ``N(5) charge`` does. Scalar or batch values. Used only
    to compare like with like against PHREEQC; the model itself keeps every
    species."""
    kept = {}
    for name, amount in inventory.items():
        if name is None or name in _NOT_IN_PHREEQC_MIX:
            continue
        if SPECIES[name].dw == ORGANIC_ION_DW:
            continue
        kept[name] = amount
    # Dropped anions raise nitrate; dropped cations would lower it.
    nitrate = kept.get("NO3-", 0.0) + net_charge(kept)
    if np.any(np.asarray(nitrate) < 0):
        raise ValueError("phreeqc_comparable: nitrate would go negative")
    kept["NO3-"] = nitrate
    return kept


def specific_conductance(inventory: dict, strength):
    """Specific conductance in mS/cm at 25 C; see the module docstring.

    ``inventory`` values are mol/L (float or ``(N,)``); ``strength`` is the
    ionic strength (mol/L) the diffusivity correction uses. Species without a
    ``dw`` (and neutral ones) add nothing, as in PHREEQC.
    """
    strength = np.asarray(strength, dtype=float)
    root = np.sqrt(strength)
    denominator = 1.0 + strength ** 0.75
    prefactor = FARADAY_C_MOL ** 2 / (GAS_CONSTANT_J_MOL_K * TEMPERATURE_K)
    # Species with equal (|z|, a, a2) share one diffusivity correction ff.
    groups: dict[tuple, object] = {}
    for name, amount in inventory.items():
        if name is None:
            continue
        species = SPECIES[name]
        if not species.dw or not species.charge:
            continue
        z = abs(species.charge)
        key = (z,
               DEFAULT_DW_A if species.dw_a is None else species.dw_a,
               DEFAULT_DW_A2 if species.dw_a2 is None else species.dw_a2)
        term = amount * (z * z) * species.dw
        groups[key] = term if key not in groups else groups[key] + term
    total = 0.0
    for (z, a, a2), weighted in groups.items():
        ka = DH_B * a2 * root / denominator
        ff = np.exp(-a * DH_A * z * root / (1.0 + ka))
        total = total + weighted * ff
    # PHREEQC's molality m = c / water density; its 1e7 F^2/(R T) factor equals
    # F^2/(R T) [S m^2/mol / (m^2/s)] x 1000 (kg water -> m^3) x 1e4 (S/m ->
    # uS/cm). Here: S/m = prefactor * 1000 * sum(m z^2 dw ff), x10 -> mS/cm.
    value = total / WATER_DENSITY_KG_L * prefactor * 1000.0 * 10.0
    return float(value) if np.ndim(value) == 0 else value


def ec_text(ec: dict) -> str:
    """``EC (77 F): 1.05 mS/cm (low water 0.98, high 1.12)`` for display."""
    return (f"EC (77 \u00b0F): {ec['avg']:.2f} mS/cm "
            f"(low water {ec['low']:.2f}, high water {ec['high']:.2f})")


def ec_band_status(ec: dict, minimum, maximum) -> str:
    """``"no band set"`` when both ends are null, else ``"pass"`` when the
    low-water EC is at or above ``minimum`` and the high-water EC at or
    below ``maximum`` (the same two checks ``quality.band.EC`` scores), else
    ``"fail"`` with the end that misses."""
    if minimum is None and maximum is None:
        return "no band set"
    misses = []
    if minimum is not None and ec["low"] < minimum:
        misses.append(f"low-water EC below EC_Min {minimum:g}")
    if maximum is not None and ec["high"] > maximum:
        misses.append(f"high-water EC above EC_Max {maximum:g}")
    return "fail: " + "; ".join(misses) if misses else "pass"


__all__ = [
    "ec_text", "ec_band_status",
    "SPECIES", "Species", "charge", "add_to", "merge_into", "scaled",
    "charge_squared_sum", "net_charge", "specific_conductance", "generic_name",
    "ORGANIC_ION_DW", "WATER_SPECIES_NAMES", "BLEND_SPECIES_NAMES",
    "PHOSPHATE_STATE_NAMES",
]
