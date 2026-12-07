"""Ion inventory and EC (issue #169, #207). Stage A: species table, product
species names, and the as-added regression gate. Stage B: the final-state
ionic strength (fixed point, family splits, pairs, scalar/batch parity).
Stage C: EC low/nominal/high, the quality.band.EC term, bounds, display text.
Stage D: PHREEQC mu and SC fixture (gates 2-4).
Run: python3 test_ec.py"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from fertz.paths import data_dir
from fertz import Formulation, chemistry, ions
from fertz.parameters import ParameterSet, validate_ec_setting
from fertz.recipes import SAVED_RECIPES, resolve_chain

ROOT = Path(__file__).parent
DATA = data_dir()
FAILURES: list[str] = []


def check(condition: bool, message: str) -> bool:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        FAILURES.append(message)
    return condition


def _formulation(name: str) -> Formulation:
    return Formulation.load(DATA, overrides=resolve_chain(DATA, name))


def _records():
    for path in sorted((DATA / "products").glob("*.json")):
        if path.name == "_order.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        yield path.stem, (record[0] if isinstance(record, list) else record)


def _name_charge(name: str) -> int:
    match = re.search(r"([+-])(\d*)$", name)
    return int(match.group(2) or 1) * (1 if match.group(1) == "+" else -1)


def test_species_table() -> None:
    ok = all(_name_charge(n) == s.charge for n, s in ions.SPECIES.items()
             if n[-1] in "+-" and n not in ("unlisted+", "unlisted-"))
    check(ok, "species names end in their charge (SPECIES charge agrees)")
    check(abs(ions.ORGANIC_ION_DW - 1.089e-9) < 2e-12,
          f"organic proxy dw = acetate's {ions.ORGANIC_ION_DW:.4g} m2/s")


def test_product_species_keys() -> None:
    bad = []
    for stem, record in _records():
        chem = record.get("chemistry") or {}
        if record.get("kind") == "water" or not chem.get("ions"):
            continue
        if record.get("kind") == "acid":
            continue
        for ion in chem["ions"]:
            name = ion.get("species")
            if (name not in ions.SPECIES
                    or abs(ions.SPECIES[name].charge) != abs(ion["charge"])):
                bad.append((stem, ion))
    check(not bad, f"every product ion has a species of the same |z| {bad[:2]}")


def test_acid_species() -> None:
    bad = []
    for stem, record in _records():
        chem = record.get("chemistry") or {}
        spec = chem.get("acid_speciation")
        if not spec:
            continue
        steps = spec["steps"]
        names = spec.get("species") or []
        charges = ([steps[0]["protonated_charge"]]
                   + [s["deprotonated_charge"] for s in steps]
                   if steps else [-spec["strong_protons"]])
        if [ions.SPECIES[n].charge for n in names] != charges:
            bad.append(stem)
        for comp in chem.get("secondary_acid_components") or []:
            pair = comp.get("species")
            if not pair or (ions.SPECIES[pair[0]].charge,
                            ions.SPECIES[pair[1]].charge) != (
                    comp["protonated_charge"], comp["deprotonated_charge"]):
                bad.append(stem + " secondary")
    check(not bad, f"acid species names match their state charges {bad}")


def test_blend_species_sum() -> None:
    worst = 0.0
    for name in SAVED_RECIPES:
        for product in _formulation(name).products:
            if product.blend_ionic_per_unit:
                total = ions.charge_squared_sum(product.blend_ion_species)
                worst = max(worst, abs(total / product.blend_ionic_per_unit - 1))
    check(worst < 1e-12, f"blend species sum c*z^2 = blend_ionic_per_unit ({worst:.1e})")


def test_as_added_regression() -> None:
    """Gate 1: the as-added inventory reproduces today's I to 1e-12."""
    for name in SAVED_RECIPES:
        f = _formulation(name)
        x = np.array(f.initial_vector(), float)
        f.evaluate(list(x))
        block = f.pH_block
        scalar = abs(block.inventory_ionic_total / block.ionic_total - 1)
        stack = np.tile(x, (3, 1)) * np.array([[1.0], [0.9], [1.1]])
        f.evaluate_batch(stack)
        batch_block = f.pH_block_batch
        batch = float(np.max(np.abs(
            batch_block.inventory_ionic_total / batch_block.ionic_total - 1)))
        check(block.inventory_complete and batch_block.inventory_complete
              and scalar < 1e-12 and batch < 1e-12,
              f"{name}: as-added inventory complete; I gap scalar {scalar:.1e}, "
              f"batch {batch:.1e}")
    # A perturbed replay keeps the inventory and ionic_total in step.
    f = _formulation("LEAFY-100")
    f.evaluate(list(f.initial_vector()))
    block = f.pH_block.rerun()
    check(abs(block.inventory_ionic_total / block.ionic_total - 1) < 1e-12,
          "rerun() block keeps inventory and ionic_total in step")


def test_conductance_reference() -> None:
    """PHREEQC v3.7.3 SC at 25 C: 10 mM KCl 1395.2, 5 mM Ca(NO3)2 1124.4 uS/cm."""
    kcl = ions.specific_conductance({"K+": 0.01, "Cl-": 0.01}, 0.01) * 1000
    canit = ions.specific_conductance({"Ca+2": 0.005, "NO3-": 0.01}, 0.015) * 1000
    check(abs(kcl / 1395.2 - 1) < 0.03, f"10 mM KCl {kcl:.1f} uS/cm vs PHREEQC 1395.2")
    check(abs(canit / 1124.4 - 1) < 0.03, f"5 mM Ca(NO3)2 {canit:.1f} vs 1124.4")


def _solved(name: str, scale: float = 1.0):
    """Evaluate a saved recipe's vector (scaled) and return its scalar block."""
    f = _formulation(name)
    x = np.array(f.initial_vector(), float) * scale
    f.evaluate(list(x))
    return f, x, f.pH_block


def test_final_state_fixed_point() -> None:
    """#207: I is the fixed point of the final-state transform, below the
    as-added I (carbonate leaves as CO2 exchange and pairs form), and the
    block's own inventory, pairs and strength agree."""
    for name in SAVED_RECIPES:
        _, _, block = _solved(name)
        state = block._final_state()
        recomputed = (ions.charge_squared_sum(state.inventory)
                      + (block.ionic_total - block.inventory_ionic_total)) / 2
        gap = abs(recomputed / block.ionic_strength - 1)
        check(gap < 2 * chemistry.FINAL_STATE_TOLERANCE
              and state.passes <= chemistry.FINAL_STATE_PASSES,
              f"{name}: fixed point converged in {state.passes} passes, "
              f"residual {gap:.1e}")
        ratio = block.ionic_strength / block.ionic_strength_as_added
        check(0.85 < ratio < 1.0,
              f"{name}: final I {block.ionic_strength:.5f} is "
              f"{(1 - ratio) * 100:.1f} % below as-added "
              f"{block.ionic_strength_as_added:.5f}")


def test_final_state_scalar_batch() -> None:
    """Scalar and batch final-state I, pairs and inventory agree to 1e-9."""
    for name in SAVED_RECIPES:
        f = _formulation(name)
        x = np.array(f.initial_vector(), float)
        scales = (1.0, 0.9, 1.1)
        f.evaluate_batch(np.tile(x, (len(scales), 1))
                         * np.array(scales)[:, None])
        batch = f.pH_block_batch
        worst = 0.0
        for row, scale in enumerate(scales):
            g = _formulation(name)
            g.evaluate(list(x * scale))
            block = g.pH_block
            worst = max(worst, abs(batch.ionic_strength[row]
                                   / block.ionic_strength - 1))
            for species, amount in block.final_inventory.items():
                if species is None:
                    continue
                reference = float(amount)
                got = float(np.asarray(batch.final_inventory[species])[row])
                worst = max(worst, abs(got - reference)
                            / max(abs(reference), 1e-9))
        check(worst < 1e-9, f"{name}: scalar vs batch final state {worst:.1e}")


def test_final_state_families() -> None:
    """Families re-split at the target pH; element totals are conserved."""
    for name in SAVED_RECIPES:
        _, _, block = _solved(name)
        added, final = block.inventory, block.final_inventory
        pH = block.pH
        # Ammonium: [NH3]/[NH4+] = Ka gamma1 / a(H+), so NH4+ / total N =
        # 1 / (1 + Ka gamma1 10^pH).
        if "NH4+" in added:
            gamma1 = float(chemistry.activity_coefficient_batch(
                block.ionic_strength, 1))
            alpha = 1.0 / (1.0 + chemistry.AMMONIUM_KA * gamma1 * 10.0 ** pH)
            ratio = float(final["NH4+"]) / float(added["NH4+"])
            check(abs(ratio - alpha) < 1e-9 and ratio > 0.999,
                  f"{name}: NH4+ share {ratio:.5f} (Ka 10^-9.25, gamma1 "
                  f"{gamma1:.3f} gives {alpha:.5f})")
        # Phosphate: H2PO4- dominates at pH 6; PO4-3 is negligible.
        check(float(final["H2PO4-"]) > 5 * float(final["HPO4-2"])
              and float(final["PO4-3"]) < 1e-6 * float(final["H2PO4-"]),
              f"{name}: phosphate at pH {pH:g} is H2PO4- dominated")
        # Carbonate: no as-added HCO3- survives; HCO3- >> CO3-2 at pH 6.
        check(float(final["HCO3-"]) > 1e3 * float(final["CO3-2"]),
              f"{name}: carbonate re-split at pH {pH:g}")
        # Free Ca and Mg plus their charged pairs never exceed the as-added
        # totals (neutral pairs take the rest).
        for metal, pairs in (("Ca+2", ("CaHCO3+", "CaH2PO4+")),
                             ("Mg+2", ("MgHCO3+", "MgH2PO4+"))):
            if metal not in added:
                continue
            kept = float(final[metal]) + sum(float(final[p]) for p in pairs)
            check(0.9 * float(added[metal]) < kept <= float(added[metal]) * (
                1 + 1e-12), f"{name}: {metal} + charged pairs conserved "
                f"({kept / float(added[metal]):.4f} of as-added)")
        # The #209 unlisted pool keeps its as-added amount (decision 4).
        for pool in ("unlisted-", "unlisted+"):
            if pool in added:
                check(float(final[pool]) == float(added[pool]),
                      f"{name}: {pool} pool unchanged")


def test_final_state_net_charge() -> None:
    """The closing charge balance is reported, not forced. Measured +0.11 to
    +0.36 meq/L cation excess on the saved recipes (5-9 meq/L each side)."""
    for name in SAVED_RECIPES:
        _, _, block = _solved(name)
        net = float(ions.net_charge(block.final_inventory)) * 1000.0
        positive = sum(float(amount) * ions.SPECIES[k].charge
                       for k, amount in block.final_inventory.items()
                       if k in ions.SPECIES and ions.SPECIES[k].charge > 0
                       ) * 1000.0
        check(abs(net) < 0.05 * positive,
              f"{name}: net charge {net:+.3f} meq/L of {positive:.2f} meq/L cations")


def test_final_state_thiosulfate_sulfate() -> None:
    """#169 review: the pair balance counts thiosulfate S as sulfate (#212),
    so the final state must not subtract that paired amount from the sulfate
    family alone. A thiosulfate-led mix gave SO4-2 -0.28 mM before the fix."""
    inventory = {"Ca+2": 4e-3, "NO3-": 4e-3, "K+": 6.6e-3,
                 "S2O3-2": 3e-3, "SO4-2": 0.3e-3}
    strength = chemistry.ionic_strength(ions.charge_squared_sum(inventory))
    state = chemistry.solve_final_state(
        inventory, unnamed=0.0, pH=6.0, as_added_strength=strength,
        pair_totals=[4e-3, 0.0, 3.3e-3, 0.0], dic_fresh=1e-4,
        exchange_fraction=0.9, scalar=True)
    sulfate = state.inventory["SO4-2"] + state.inventory["HSO4-"]
    check(0.0 < sulfate < 0.3e-3,
          f"thiosulfate-led mix: free sulfate {sulfate * 1e3:.4f} mM "
          "within (0, 0.3) mM")


def _breakdown_ec(result) -> float:
    return dict(result.breakdown)["quality.band.EC"]


def test_ec_low_nominal_high() -> None:
    """Result.ec / BatchResult.ec: ordered, scalar == batch, one-pass ends
    within 2e-3 of the converged ones."""
    for name in SAVED_RECIPES:
        f = _formulation(name)
        x = np.array(f.initial_vector(), float)
        result = f.evaluate(list(x))
        ec = result.ec
        check(0.4 < ec["avg"] < 1.3 and ec["low"] < ec["avg"] < ec["high"],
              f"{name}: EC low {ec['low']:.4f} < nominal {ec['avg']:.4f} < "
              f"high {ec['high']:.4f} mS/cm")
        batch = f.evaluate_batch(np.tile(x, (4, 1))
                                 * np.array([[1.0], [1.0], [0.9], [1.1]]))
        gap = max(abs(float(batch.ec[k][0]) / ec[k] - 1) for k in ec)
        check(gap < 1e-9, f"{name}: EC scalar vs batch {gap:.1e}")
        row = batch.row(3)
        g = _formulation(name)
        scaled = g.evaluate(list(x * 1.1))
        gap = max(abs(row.ec[k] / scaled.ec[k] - 1) for k in ec)
        check(gap < 1e-9, f"{name}: EC batch row 3 vs scalar at 1.1x {gap:.1e}")
        converged = chemistry.block_conductance(f.pH_block, True, end_passes=6)
        gap = max(abs(ec[k] / converged[k] - 1) for k in ec)
        check(gap < 2e-3, f"{name}: one-pass EC ends vs converged {gap:.1e}")


def test_ec_band_term() -> None:
    """quality.band.EC: 0 on every saved recipe (EC_Max 2.5 does not bind),
    positive with a binding ceiling or floor, scalar == batch, null = off."""
    for name in SAVED_RECIPES:
        f = _formulation(name)
        x = np.array(f.initial_vector(), float)
        base = f.evaluate(list(x), breakdown=True)
        check(_breakdown_ec(base) == 0.0, f"{name}: quality.band.EC is 0")
        ceiling = base.ec["high"] * 0.8
        for pins, label in (({"EC_Max": ceiling}, "ceiling"),
                            ({"EC_Min": base.ec["low"] * 1.25}, "floor")):
            g = _formulation(name)
            for key, value in pins.items():
                g.parameter_set.pin(key, value)
            result = g.evaluate(list(x), breakdown=True)
            term = _breakdown_ec(result)
            batch = g.evaluate_batch(np.tile(x, (2, 1)))
            check(term > 0 and abs(result.quality - base.quality - term)
                  < 1e-9, f"{name}: binding EC {label} adds {term:.4f}")
            check(abs(float(batch.quality[0]) - result.quality) < 1e-9,
                  f"{name}: binding EC {label}, batch quality == scalar")
        h = _formulation(name)
        h.parameter_set.pin("EC_Max", None)
        off = h.evaluate(list(x), breakdown=True)
        offb = h.evaluate_batch(np.tile(x, (2, 1)))
        check(_breakdown_ec(off) == 0.0 and abs(float(offb.quality[0])
              - off.quality) < 1e-9, f"{name}: null EC_Max = no ceiling, scalar == batch")
        zero = _formulation(name)
        zero.parameter_set.pin("EC_Max", base.ec["high"] * 0.5)
        zero.parameter_set.pin("EC_W", 0)
        check(_breakdown_ec(zero.evaluate(list(x), breakdown=True)) == 0.0,
              f"{name}: EC_W 0 switches the term off")
    f = _formulation("LEAFY-100")
    x = np.array(f.initial_vector(), float)
    f.parameter_set.pin("EC_Max", 0.9)
    result = f.evaluate(list(x * 1.3), breakdown=True)
    check(result.ec["high"] > 0.9 and _breakdown_ec(result) > 0,
          "a 1.3x stronger LEAFY-100 exceeds the ceiling and is penalized")


def test_ec_settings() -> None:
    """Defaults, bounds, null handling and the EC_Min < EC_Max rule."""
    defaults = json.loads((DATA / "defaults.json").read_text(encoding="utf-8"))
    check(defaults["EC_Max"]["value"] == 2.5 and defaults["EC_Min"]["value"]
          is None and defaults["EC_W"]["value"] == 5 == defaults["N_Abs_W"]["value"],
          "defaults: EC_Max 2.5, EC_Min null, EC_W 5 (= N_Abs_W)")
    for name, value in (("EC_Max", -0.1), ("EC_Max", 5.1), ("EC_W", 100.5),
                        ("EC_W", None), ("EC_Max", float("nan")),
                        ("EC_Min", True), ("EC_Min", "1")):
        try:
            validate_ec_setting(name, value)
        except ValueError:
            continue
        check(False, f"{name}={value!r} must be rejected")
    check(validate_ec_setting("EC_Min", None) is None
          and validate_ec_setting("EC_Max", 0) == 0
          and validate_ec_setting("EC_W", 100) == 100, "bounds edges and null accepted")
    parameters = ParameterSet({"EC_Max": {"value": 2.5},
                               "EC_Min": {"value": None}})
    for pin in (("EC_Min", 2.5), ("EC_Min", 3.0)):
        try:
            parameters.pin(*pin)
        except ValueError:
            continue
        check(False, f"pin {pin} must fail (EC_Min >= EC_Max)")
    parameters.pin("EC_Min", 1.0)
    try:
        parameters.pin("EC_Max", 0.5)
    except ValueError:
        check(True, "EC_Max below EC_Min is rejected")
    else:
        check(False, "EC_Max below EC_Min is rejected")
    layers = {"A": {"EC_Min": {"value": 3}, "EC_Max": {"value": 4}},
              "B": {"EC_Min": {"value": 3}}}
    check(ParameterSet({"EC_Max": {"value": 2.5}, "EC_Min": {"value": None}},
                       layers).apply("A")._values["EC_Min"] == 3,
          "a layer that moves both bounds is judged as a pair")
    try:
        ParameterSet({"EC_Max": {"value": 2.5}, "EC_Min": {"value": None}},
                     layers).apply("B")
    except ValueError:
        check(True, "a layer floor above the inherited ceiling is rejected")
    else:
        check(False, "a layer floor above the inherited ceiling is rejected")


def test_ec_unnamed_ions() -> None:
    """A product ion without a species name rides as a generic ion of its
    charge (organic diffusivity); a non-integer charge stays under None."""
    chem = {"ions": [{"count": 1, "charge": 1}, {"count": 1, "charge": -2}]}
    inventory = chemistry.ionic_species(0.01, chem)
    check(set(inventory) == {"ion+1", "ion-2"}
          and abs(ions.charge_squared_sum(inventory) - 0.01 * 5) < 1e-15,
          "unnamed ions become generic species and keep c*z^2")
    check(ions.specific_conductance(inventory, 0.025) > 0,
          "a generic ion conducts")
    odd = chemistry.ionic_species(0.01, {"ions": [{"count": 1, "charge": 1.5}]})
    check(set(odd) == {None}, "a non-integer charge stays unnamed (key None)")


def test_ec_text() -> None:
    ec = {"low": 0.98, "avg": 1.05, "high": 1.12}
    check(ions.ec_text(ec) == "EC (77 \u00b0F): 1.05 mS/cm (low water 0.98, high water 1.12)",
          "ec_text format")
    check(ions.ec_band_status(ec, None, None) == "no band set", "no band set")
    check(ions.ec_band_status(ec, None, 2.5) == "pass"
          and ions.ec_band_status(ec, 0.9, 2.5) == "pass", "band pass")
    check(ions.ec_band_status(ec, 1.0, None).startswith("fail")
          and ions.ec_band_status(ec, None, 1.1).startswith("fail"), "band fail")


FIXTURE = ROOT / "tests/fixtures/issue169-phreeqc-ec-reference.json"


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _model_state(name: str, exchange: float, ratio: float) -> dict:
    """Model I and EC (mS/cm) of a saved recipe at ``exchange`` with its acid
    scaled by ``ratio``: the full inventory and the PHREEQC-comparable one."""
    f = _formulation(name)
    result = f.evaluate(f.initial_vector())
    acids = [p.name for p in f.products
             if p.kind == "acid" and result.doses.get(p.name)]
    block = f.pH_block.rerun(scale_labels={a: ratio for a in acids})
    block.co2_exchange_fraction = exchange
    inventory = block.final_inventory
    comparable = ions.phreeqc_comparable(inventory)
    c_strength = 0.5 * ions.charge_squared_sum(comparable)
    return {"full": (block.ionic_strength,
                     ions.specific_conductance(inventory, block.ionic_strength)),
            "comparable": (c_strength,
                           ions.specific_conductance(comparable, c_strength)),
            "net_meq": ions.net_charge(inventory) * 1e3}


def test_phreeqc_recipes() -> None:
    """Gates 2 and 3: model I and EC within 3 % of PHREEQC's mu and SC on the
    3 saved recipes, fresh and at the recipe's exchange. The comparison is
    like with like: the PHREEQC mix lacks chelates, trace metals, Mo and the
    unlisted pool, so the model inventory drops them and lets nitrate close
    the charge (ions.phreeqc_comparable). The full inventory is held to the
    same limit as well, as the number a user sees."""
    fixture = _fixture()
    tol = fixture["tolerance_relative"]
    for row in fixture["recipes"]:
        for key in ("fresh", "exchanged"):
            state = row[key]
            model = _model_state(row["recipe"],
                                 state["co2_exchange_fraction"],
                                 state["acid_ratio_to_exchanged"])
            mu = state["phreeqc"]["ionic_strength"]
            sc = state["phreeqc"]["sc_uS_cm"] / 1000.0
            for basis in ("comparable", "full"):
                strength, ec = model[basis]
                check(abs(strength / mu - 1) < tol,
                      f"{row['recipe']} {key} I ({basis}) {strength:.5f} vs "
                      f"PHREEQC {mu:.5f} ({strength / mu - 1:+.2%})")
                check(abs(ec / sc - 1) < tol,
                      f"{row['recipe']} {key} EC ({basis}) {ec:.4f} vs "
                      f"PHREEQC {sc:.4f} mS/cm ({ec / sc - 1:+.2%})")
            check(abs(model["net_meq"]) < 0.05,
                  f"{row['recipe']} {key}: model net charge "
                  f"{model['net_meq']:+.3f} meq/L (acid scaled to PHREEQC's)")


def test_phreeqc_standards() -> None:
    """Gate 4: pure salts at pH 7, 25 C. The model's inventory runs through
    the final-state solver (pairs included: MgSO4 unpaired would read 1095
    uS/cm against PHREEQC's 831), then the conductance port."""
    fixture = _fixture()
    tol = fixture["tolerance_relative"]
    for case in fixture["standards"]:
        pair = case["pair_totals_mol_l"]
        inventory = dict(case["inventory_mol_l"])
        state = chemistry.solve_final_state(
            dict(inventory), unnamed=0.0, pH=7.0,
            as_added_strength=0.5 * ions.charge_squared_sum(inventory),
            pair_totals=[pair["calcium"], pair["magnesium"],
                         pair["sulfur"], pair["phosphorus"]],
            dic_fresh=0.0, exchange_fraction=0.0, scalar=True)
        ec = ions.specific_conductance(state.inventory, state.strength) * 1000
        phreeqc = case["phreeqc"]["sc_uS_cm"]
        check(abs(ec / phreeqc - 1) < tol,
              f"{case['name']}: model {ec:.1f} vs PHREEQC {phreeqc:.1f} "
              f"uS/cm ({ec / phreeqc - 1:+.2%})")
        mu = case["phreeqc"]["ionic_strength"]
        check(abs(state.strength / mu - 1) < tol,
              f"{case['name']}: model I {state.strength:.5f} vs PHREEQC "
              f"{mu:.5f}")
        if case["standard_sc_uS_cm"]:
            standard = case["standard_sc_uS_cm"]
            check(abs(ec / standard - 1) < tol,
                  f"{case['name']}: model {ec:.1f} vs the {standard:.0f} "
                  f"uS/cm standard ({ec / standard - 1:+.2%})")


def test_comparable_inventory() -> None:
    """phreeqc_comparable drops what the PHREEQC mix lacks, closes charge
    with nitrate and keeps everything else untouched."""
    inventory = {"K+": 0.004, "NO3-": 0.003, "FeEDDHA-1": 0.001,
                 "Fe+2": 0.0005, "unlisted-": 0.0002, "Ca+2": 0.001}
    comparable = ions.phreeqc_comparable(inventory)
    check(set(comparable) == {"K+", "NO3-", "Ca+2"},
          "comparable inventory keeps K+, NO3-, Ca+2 only")
    check(abs(ions.net_charge(comparable)) < 1e-15,
          "comparable inventory is charge balanced")
    check(comparable["K+"] == 0.004 and comparable["Ca+2"] == 0.001,
          "comparable inventory leaves the other species unchanged")


def main() -> int:
    for test in (test_species_table, test_product_species_keys,
                 test_acid_species, test_blend_species_sum,
                 test_as_added_regression, test_conductance_reference,
                 test_final_state_fixed_point, test_final_state_scalar_batch,
                 test_final_state_families, test_final_state_net_charge,
                 test_final_state_thiosulfate_sulfate,
                 test_ec_low_nominal_high, test_ec_band_term,
                 test_ec_settings, test_ec_unnamed_ions, test_ec_text,
                 test_comparable_inventory, test_phreeqc_recipes,
                 test_phreeqc_standards):
        test()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
