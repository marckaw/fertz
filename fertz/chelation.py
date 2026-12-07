"""
EDTA chelation diagnostic (issue #134). Display only: nothing here is scored,
and nothing reads it inside `evaluate_batch` or a solver loop. It runs on the
scalar path from one `Result` that carries per-product contributions
(`evaluate(breakdown=True)`).

Two separate questions, kept separate on purpose:

* Stoichiometry: how much EDTA the metals that arrive as salts need
  ("demand"), how much the four Na4EDTA stock vials supply ("supply"), and
  the difference ("net to add" or "excess").
* Equilibrium: how much of each metal actually stays on EDTA against Ca and
  Mg at a given pH, and the highest feed pH at which Fe stays chelated.

Counted metals are Fe, Mn, Zn, Cu and Co. Ca and Mg only compete. Fe is
Fe(III) (aerated feed). Fe, Mn, Zn, Cu, Co carried as DTPA or EDDHA chelates
are inert here: they leave both the demand and the equilibrium totals.
A blend metal labelled EDTA-chelated brings its own EDTA (1:1 by default).
Unknown forms count as unchelated salt.

Only ferrihydrite can precipitate. Other solids (MnHPO4 showed saturation with
a shaky log K), phosphate, carbonate and sulfate complexes, soil surfaces and
soil Fe/Al exchange are outside this model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy.optimize import brentq

from . import chemistry

COUNTED_METALS = ("Fe", "Mn", "Zn", "Cu", "Co")
COMPETITORS = ("Ca", "Mg")
BANDS = ("low", "avg", "high")

# g/mol. Fixed here, like model.ACID_STOCK_ATOMIC_WEIGHTS, so a result does
# not drift with a periodic-table package.
ATOMIC_MASS = {"Fe": 55.845, "Mn": 54.938, "Zn": 65.38, "Cu": 63.546,
               "Co": 58.933, "Ca": 40.078, "Mg": 24.305}

# Settings (data/defaults.json): name -> (lower bound, upper bound).
SETTING_BOUNDS = {
    "Na4EDTA_Molar_Mass": (380.17, 470.0),
    "EDTA_Chelated_Target": (0.50, 0.99),
    "Root_Zone_pH": (5.0, 7.5),
}

PH_SCAN_LOW = 4.5
PH_SCAN_HIGH = 8.0
PH_SCAN_STEP = 0.05
PH_LIMIT_STEP = 0.01

# Log K at 25 C, I = 0, from docs/sources/minteq-v4-phreeqc-v3.7.3.dat
# (minteq.v4.dat shipped with PHREEQC v3.7.3), SOLUTION_SPECIES and PHASES
# blocks; each entry is cited by its reaction text.
#
# Y4- protonation, "nH+ + Edta-4 = Hn(Edta)": n -> log K.
LOG_K_PROTONATION = {1: 10.948, 2: 17.221, 3: 20.34, 4: 22.5}

# Divalent metal complexes "M+2 + Edta-4 + nH+ = MHn(Edta)": metal ->
# (charge, {n: log K}).
LOG_K_COMPLEXES = {
    "Mn": (2, {0: 15.6, 1: 19.1}),
    "Zn": (2, {0: 18.0, 1: 21.4}),
    "Cu": (2, {0: 20.5, 1: 24.0, 2: 26.2}),
    "Co": (2, {0: 18.1657, 1: 21.5946, 2: 23.4986}),
    "Ca": (2, {0: 12.42, 1: 15.9}),
    "Mg": (2, {0: 10.57, 1: 14.97}),
}

# Fe(III). "Fe+3 + Edta-4 + nH2O = Fe(OH)n(Edta)... + nH+" is keyed by the
# proton exponent n_h (negative for each water that loses a proton).
LOG_K_FE_EDTA = {0: 27.7, 1: 29.2, -1: 19.9, -2: 9.85}
# "Fe+3 + kH2O = Fe(OH)k + kH+": k -> log K.
LOG_K_FE_HYDROLYSIS = {1: -2.187, 2: -4.594, 3: -12.56, 4: -21.588}
# Phase Ferrihydrite, "Fe(OH)3 + 3H+ = Fe+3 + 3H2O".
LOG_K_FERRIHYDRITE = 3.191

_Y_CHARGE = -4


def validate_setting(name: str, value) -> float:
    """The setting's value, or ValueError when outside its bounds."""
    low, high = SETTING_BOUNDS[name]
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    return float(value)


def read_settings(parameters) -> dict[str, float]:
    """Validated chelation settings plus the feed pH, from a parameter table."""
    settings = {}
    for name in SETTING_BOUNDS:
        if name not in parameters:
            raise ValueError(f"{name} is missing from the parameters")
        settings[name] = validate_setting(name, parameters[name])
    feed = parameters.get("pH")
    if (isinstance(feed, bool) or not isinstance(feed, (int, float))
            or not math.isfinite(feed)):
        raise ValueError("pH is missing from the parameters")
    settings["pH"] = float(feed)
    return settings


# -- equilibrium ------------------------------------------------------------


@dataclass(frozen=True)
class _Species:
    """One dissolved species per mol of free metal and, for a complex, per
    mol of free Y4-: [species] = coeff * [M] * [Y]**n_y."""

    log_k: float
    n_h: int          # exponent of a_H in the mass action term
    charge: float     # species charge
    n_y: int          # 1 for an EDTA complex, 0 for a hydroxo species


def _species_table(metal: str) -> tuple[float, list[_Species]]:
    """(metal charge, every dissolved species of the metal besides its free ion)."""
    if metal == "Fe":
        table = [_Species(LOG_K_FE_HYDROLYSIS[k], -k, 3 - k, 0)
                 for k in LOG_K_FE_HYDROLYSIS]
        table += [_Species(log_k, n_h, 3 + _Y_CHARGE + n_h, 1)
                  for n_h, log_k in LOG_K_FE_EDTA.items()]
        return 3, table
    charge, complexes = LOG_K_COMPLEXES[metal]
    return charge, [_Species(log_k, n, charge + _Y_CHARGE + n, 1)
                    for n, log_k in complexes.items()]


@dataclass(frozen=True)
class Equilibrium:
    """One equilibrium solve. Fractions are of each metal's total."""

    ph: float
    ionic_strength: float
    chelated: dict[str, float]        # EDTA-bound share, counted metals
    precipitated: dict[str, float]    # ferrihydrite share (Fe only)
    free_edta_fraction: float         # free + protonated Y of the total EDTA
    ca_mg_edta_fraction: float        # EDTA bound to Ca and Mg


def equilibrium(totals: dict[str, float], edta_total: float, ph: float,
                ionic_strength: float) -> Equilibrium:
    """Speciate `totals` (mol/L of Fe(III), Mn, Zn, Cu, Co, Ca, Mg; absent =
    0) against `edta_total` (mol/L) at pH `ph`, Davies activities at
    `ionic_strength`. Fe(III) above ferrihydrite saturation precipitates."""
    gamma = lambda z: chemistry.activity_coefficient(ionic_strength, z)  # noqa: E731
    a_h = 10.0 ** -ph
    g_y = gamma(_Y_CHARGE)

    # [Y]-independent protonation factor of the free ligand.
    protonation = 1.0 + sum(
        10.0 ** k * a_h ** n * g_y / gamma(_Y_CHARGE + n)
        for n, k in LOG_K_PROTONATION.items())

    metals = {}
    for metal in COUNTED_METALS + COMPETITORS:
        total = float(totals.get(metal, 0.0) or 0.0)
        if total <= 0:
            continue
        charge, table = _species_table(metal)
        g_m = gamma(charge)
        # Coefficients of the species sums, for [M] free in mol/L.
        no_ligand = 1.0
        ligand_terms = []
        for sp in table:
            coeff = (10.0 ** sp.log_k * a_h ** sp.n_h * g_m / gamma(sp.charge))
            if sp.n_y:
                coeff *= g_y
                ligand_terms.append(coeff)
            else:
                no_ligand += coeff
        cap = None
        if metal == "Fe":
            # a_Fe3+ = Ks * a_H^3 at ferrihydrite saturation.
            cap = 10.0 ** LOG_K_FERRIHYDRITE * a_h ** 3 / g_m
        metals[metal] = (total, no_ligand, ligand_terms, cap)

    def free_metal(metal, y):
        total, no_ligand, ligand_terms, cap = metals[metal]
        free = total / (no_ligand + sum(ligand_terms) * y)
        return min(free, cap) if cap is not None else free

    def edta_bound(y):
        return sum(free_metal(m, y) * sum(v[2]) * y
                   for m, v in metals.items())

    if edta_total <= 0 or not metals:
        return Equilibrium(
            ph, ionic_strength,
            {m: 0.0 for m in COUNTED_METALS if m in metals},
            _precipitated(metals, free_metal, 0.0), 1.0 if edta_total > 0 else 0.0, 0.0)

    def residual(log_y):
        y = 10.0 ** log_y
        return y * protonation + edta_bound(y) - edta_total

    low = math.log10(edta_total) - 40.0
    high = math.log10(edta_total)
    log_y = brentq(residual, low, high, xtol=1e-12, rtol=1e-12, maxiter=500)
    y = 10.0 ** log_y

    chelated = {}
    for metal in COUNTED_METALS:
        if metal not in metals:
            continue
        total = metals[metal][0]
        chelated[metal] = free_metal(metal, y) * sum(metals[metal][2]) * y / total
    ca_mg = sum(free_metal(m, y) * sum(metals[m][2]) * y
                for m in COMPETITORS if m in metals)
    return Equilibrium(
        ph, ionic_strength, chelated, _precipitated(metals, free_metal, y),
        y * protonation / edta_total, ca_mg / edta_total)


def _precipitated(metals, free_metal, y) -> dict[str, float]:
    if "Fe" not in metals:
        return {}
    total, no_ligand, ligand_terms, _cap = metals["Fe"]
    dissolved = free_metal("Fe", y) * (no_ligand + sum(ligand_terms) * y)
    return {"Fe": max(0.0, 1.0 - dissolved / total)}


def fe_edta_ph_limit(totals: dict[str, float], edta_total: float,
                     ionic_strength: float, target: float) -> tuple[str, float | None]:
    """The highest pH in 4.5-8.0 at which at least `target` of the Fe is on
    EDTA. Returns (kind, pH): kind is "limit" (pH is the value, to 0.01),
    "above" (still chelated at 8.0), "below" (not at 4.5) or "none" (no Fe
    or no EDTA)."""
    if not totals.get("Fe", 0.0) or edta_total <= 0:
        return "none", None

    def meets(ph):
        return (equilibrium(totals, edta_total, ph, ionic_strength)
                .chelated.get("Fe", 0.0) >= target)

    steps = int(round((PH_SCAN_HIGH - PH_SCAN_LOW) / PH_SCAN_STEP))
    grid = [PH_SCAN_HIGH - i * PH_SCAN_STEP for i in range(steps + 1)]
    if meets(grid[0]):
        return "above", PH_SCAN_HIGH
    for upper, lower in zip(grid, grid[1:]):
        if meets(lower):
            # `upper` fails, `lower` meets: bisect to the 0.01 step.
            while upper - lower > PH_LIMIT_STEP * 1.01:
                mid = 0.5 * (upper + lower)
                if meets(mid):
                    lower = mid
                else:
                    upper = mid
            return "limit", round(lower, 2)
    return "below", PH_SCAN_LOW


# -- stoichiometry and the report ---------------------------------------


def _is_salt(product, metal: str) -> bool:
    """Whether `product` brings `metal` as an unchelated salt."""
    return metal not in (product.chelates or {})


@dataclass
class ChelationReport:
    """Everything the Ratios-tab block shows. Amounts are mol/L (the block
    converts to umol/L and ppm Na4EDTA)."""

    settings: dict[str, float]
    ionic_strength: float
    # band -> metal -> {product: mol/L of metal arriving as salt}
    demand_sources: dict[str, dict[str, dict[str, float]]]
    # band -> {stock product: mol/L of EDTA}
    supply_sources: dict[str, dict[str, float]]
    # Equilibrium inputs, average water (mol/L).
    totals: dict[str, float]
    edta_total: float
    stock_edta: float
    blend_edta: float
    at_feed_ph: Equilibrium
    at_root_zone_ph: Equilibrium
    ph_limit: tuple[str, float | None]
    notes: list[str] = field(default_factory=list)

    def demand(self, band: str) -> float:
        return sum(v for per_metal in self.demand_sources[band].values()
                   for v in per_metal.values())

    def supply(self, band: str) -> float:
        return sum(self.supply_sources[band].values())

    def net(self, band: str) -> float:
        return max(0.0, self.demand(band) - self.supply(band))

    def excess(self, band: str) -> float:
        return max(0.0, self.supply(band) - self.demand(band))

    def ppm_na4edta(self, mol_per_l: float) -> float:
        return mol_per_l * self.settings["Na4EDTA_Molar_Mass"] * 1000.0


def analyze(result, products, parameters=None) -> ChelationReport:
    """Build the report from a `Result` evaluated with `breakdown=True`.

    `products` is the formulation's product list (`Formulation.products`);
    `parameters` defaults to `result.parameters`. Raises ValueError for an
    out-of-bounds setting or a result without contribution tables."""
    parameters = result.parameters if parameters is None else parameters
    settings = read_settings(parameters)
    tables = {"avg": result.contributions, "low": result.contributions_low,
              "high": result.contributions_high}
    if any(table is None for table in tables.values()):
        raise ValueError("the result carries no per-product contributions "
                         "(evaluate with breakdown=True)")
    by_name = {product.name: product for product in products}
    molar_mass = settings["Na4EDTA_Molar_Mass"]

    def mol_per_l(ppm: float, metal: str) -> float:
        return ppm / ATOMIC_MASS[metal] / 1000.0

    demand_sources: dict[str, dict] = {}
    supply_sources: dict[str, dict] = {}
    for band in BANDS:
        per_metal: dict[str, dict[str, float]] = {m: {} for m in COUNTED_METALS}
        supply: dict[str, float] = {}
        for name, nutrients in tables[band].items():
            product = by_name.get(name)
            if product is None:
                continue
            for metal in COUNTED_METALS:
                ppm = nutrients.get(metal, 0.0) or 0.0
                if ppm > 0 and _is_salt(product, metal):
                    per_metal[metal][name] = mol_per_l(ppm, metal)
            if product.edta_mg_per_salt_mg:
                # Salt-equivalent dose: the stock's own metal over its label
                # fraction, so the vial's EDTA scales with its metal.
                anchor = (product.anchor or {}).get("nutrient")
                fraction = product.label_composition.get(anchor, 0.0)
                ppm_metal = nutrients.get(anchor, 0.0) or 0.0
                if anchor in ATOMIC_MASS and fraction > 0 and ppm_metal > 0:
                    salt_ppm = ppm_metal / fraction
                    supply[name] = (salt_ppm * product.edta_mg_per_salt_mg
                                    / molar_mass / 1000.0)
        demand_sources[band] = {m: v for m, v in per_metal.items() if v}
        supply_sources[band] = supply

    # Equilibrium inputs at average water: every counted metal except what
    # DTPA or EDDHA holds, plus Ca and Mg; EDTA from stocks and EDTA blends.
    totals = {m: 0.0 for m in COUNTED_METALS}
    blend_edta = 0.0
    for name, nutrients in tables["avg"].items():
        product = by_name.get(name)
        if product is None:
            continue
        for metal in COUNTED_METALS:
            ppm = nutrients.get(metal, 0.0) or 0.0
            if ppm <= 0:
                continue
            entry = (product.chelates or {}).get(metal)
            if entry is not None and entry.get("agent") != "EDTA":
                continue
            moles = mol_per_l(ppm, metal)
            totals[metal] += moles
            if entry is not None:
                blend_edta += moles * float(entry.get("ligand_per_metal", 1.0))
    for metal in COMPETITORS:
        totals[metal] = mol_per_l(result.ppm.get(metal, 0.0) or 0.0, metal)
    stock_edta = sum(supply_sources["avg"].values())
    edta_total = stock_edta + blend_edta

    notes = []
    for name in tables["avg"]:
        product = by_name.get(name)
        assumed = [m for m, e in (getattr(product, "chelates", None) or {}).items()
                   if "assumed" in str(e.get("source", "")).lower()]
        if assumed:
            notes.append(f"{name}: chelate form of {', '.join(sorted(assumed))} "
                         "is assumed, not read from a label.")

    strength = result.ionic_strength
    feed = equilibrium(totals, edta_total, settings["pH"], strength)
    root = equilibrium(totals, edta_total, settings["Root_Zone_pH"], strength)
    limit = fe_edta_ph_limit(totals, edta_total, strength,
                             settings["EDTA_Chelated_Target"])
    return ChelationReport(
        settings=settings, ionic_strength=strength,
        demand_sources=demand_sources, supply_sources=supply_sources,
        totals=totals, edta_total=edta_total, stock_edta=stock_edta,
        blend_edta=blend_edta, at_feed_ph=feed, at_root_zone_ph=root,
        ph_limit=limit, notes=notes)
