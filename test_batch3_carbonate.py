"""Fixed-vector batch-3 contracts; no live search or recipe writes.

    .venv/bin/python test_batch3_carbonate.py
"""

from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np

from fertz.paths import data_dir
from fertz import chemistry
from fertz.model import Formulation
from fertz.recipes import resolve_chain


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def negative_balance():
    f = Formulation.load(data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
    for p in f.products:
        if p.kind == "buffer":
            f.parameter_set.pin(p.parameter, 0)
    # Agsil off too: the #220 re-solve's 1359 mg Agsil 16H carries enough
    # silicate alkalinity that LEAFY-100 needs acid even at pH 8 (the user,
    # 2026-11-23: keep the case independent of the saved Agsil dose).
    f.parameter_set.pin("P_Agsil_16H", 0)
    for pH in (6, 7, 8):
        f.parameter_set.pin("pH", pH)
        f._apply_settings_from_parameters()
        vector = f.initial_vector()
        r = f.evaluate(vector)
        batch = f.evaluate_batch(np.array([vector, vector])).row(1)
        close(batch.proton_total, r.proton_total)
        close(batch.demand, r.demand)
        close(batch.score, r.score)
        assert batch.proton_balance_warning == r.proton_balance_warning
        if pH == 8:
            # Re-derived for the final-state ionic strength (#207): was -0.0011244570373544274.
            # Re-derived again for the LEAFY-100 layer re-solved 2026-11-20
            # (plantz #192 step 7): was -0.00109668. Again for the user's
            # 2026-11-22 LEAFY-100 Mo/borax/Zn edit (700e45b, -0.00226163) and
            # the #220 RO H2O (Inferred) recalibration: was -0.00226565.
            # Again for the #220 step 4 re-solve with Agsil pinned off:
            # was -0.00260923.
            # The final-state solve stops at 1e-5 (FINAL_STATE_TOLERANCE), so
            # the pin holds to 6 digits, not to rounding.
            np.testing.assert_allclose(r.proton_total, -0.00610405, rtol=1e-5)
            assert r.demand == 0
            assert all(r.doses[p.name] == 0 for p in f.products if p.kind == "acid")
            warning = r.proton_balance_warning
            assert warning is not None
            assert "6.1041 meq of base" in warning
            assert "target pH is not established" in warning
        else:
            assert r.proton_total > 0 and r.proton_balance_warning is None
    # A salt-free deficit alone is not the warning trigger: existing buffers
    # can correct it. Exact zero also produces no warning.
    f.parameter_set.pin("P_KHCO3", 1)
    f.parameter_set.pin("P_Buffer_Total", 1)
    r = f.evaluate(f.initial_vector())
    assert r.parameters["HCO3_Base_Demand"] > 0
    assert r.proton_total > 0 and r.proton_balance_warning is None
    assert replace(r, proton_total=0).proton_balance_warning is None
    print("PASS #180 negative/positive/zero/corrected balances, scalar/batch parity")


def counterfactual_physics():
    # Rebuild complete PHBlocks independently for every stress pair. The
    # unchanged water, dry salt and blend carbonate must survive replacement.
    for acid, buffer, exchange, volume in product(
            (False, True), (False, True), (0, 0.9, 1), (2, 5)):
        def make(hco3, initial_pH, measured=False):
            block = chemistry.PHBlock(volume, 6.2, exchange)
            block.ionic_total = 0.04
            block.add_water_carbon(
                hco3_ppm={"low": 10, "avg": 20, "high": 30},
                delivered_litres=0.7, carbonate={"initial_pH": {"value": 7}},
                source_strength={"low": 0.001, "avg": 0.002, "high": 0.003},
                label="Other")
            carbonate = {"initial_pH": {"value": initial_pH},
                         "central_only": True,
                         "stress_hco3_ppm": [5, 120],
                         "stress_initial_pH": [6.3, 8]}
            if measured:
                carbonate.update(central_only=True, alkalinity_mg_l_as_caco3=40)
            block.add_water_carbon(
                hco3_ppm=hco3, delivered_litres=0.4, carbonate=carbonate,
                source_strength={"low": 0.004, "avg": 0.008, "high": 0.012},
                label="Replaced", include_in_acid=acid, include_in_buffer=buffer)
            block.add_carbonate_salt(100, {"molar_mass": 84.0066}, label="Salt")
            block.add_blend_titration(1, {"included": True, "species": [{
                "type": "carbonate", "moles_per_ml": 0.0001,
                "proton_series": {
                    "Ka": list(chemistry.CARBONATE_KA),
                    "charges": list(chemistry.CARBONATE_SERIES_CHARGES),
                    "reference_bound_protons": 0}}]}, "mL", label="Blend")
            return block

        production = make({"low": 25, "avg": 45, "high": 65}, 7.5, measured=True)
        cases = production.carbonate_stress_states.get("Replaced", {})
        assert bool(cases) == (acid or buffer)
        for hco3, pH in product((5, 120), (6.3, 8)):
            if not cases:
                continue
            case = cases[f"HCO3={hco3:g} ppm, pH={pH:g}"]
            rebuilt = make(dict.fromkeys(("low", "avg", "high"), hco3), pH)
            # The stress state keeps the production mix's final I (documented);
            # the independent rebuild solves its own, up to 0.7 % apart (#207).
            # Measured demand difference <= 3.1e-4 relative; exact before #207.
            np.testing.assert_allclose(case["demand"], rebuilt.demand,
                                       rtol=1e-3, atol=1e-12)
            for key in ("low", "avg", "high"):
                # Production-I alpha1 in the case vs the rebuild's own (#207).
                np.testing.assert_allclose(
                    case["hco3_residual"][key], rebuilt.hco3_residual[key],
                    rtol=1e-3, atol=1e-12)
                # Independent inventory/exchange/speciation arithmetic.
                # The block speciates at its own final-state I (#207), not the
                # as-added 0.02 it was built with.
                strength = rebuilt.ionic_strength
                alpha1 = chemistry.carbonate_fractions(6.2, strength)[1]
                air = chemistry.atmospheric_carbonate_dic_molar(6.2, strength) * volume
                dic = rebuilt._buffer_carbon_dic[key]
                hand = ((1 - exchange) * dic + exchange * air) * alpha1
                hand *= chemistry.WATER_ION_SPECIES["HCO3"][0] * 1000 / volume
                close(rebuilt.hco3_residual[key], hand)
                close(case["buffer_dic_mol"][key], dic)
        if exchange == 1 and cases:
            values = [c["hco3_residual"]["avg"] for c in cases.values()]
            close(values, values[0])
    print("PASS #175 source replacement, measured basis, both switches, exchange, dilution, retained carbon")


def stress_status():
    f = Formulation.load(data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
    r = f.evaluate(f.initial_vector())
    before = deepcopy((r.doses, r.ppm, r.score))
    # Place the production mix below a band while the upper stress case
    # crosses it. A zero score weight must not suppress direct diagnostics.
    source, cases = next(iter(r.carbonate_stress.items()))
    label, worst = max(cases.items(), key=lambda pair: pair[1].hco3_residual["high"])
    assert worst.hco3_residual["high"] > r.hco3_residual["high"]
    ceiling = (worst.hco3_residual["high"] + r.hco3_residual["high"]) / 2
    f.parameter_set.pin("HCO3_Max", ceiling)
    f.parameter_set.pin("HCO3_Toxic", ceiling)
    f.parameter_set.pin("HCO3_W", 0)
    r = f.evaluate(f.initial_vector())
    case = r.carbonate_stress[source][label]
    assert {b.kind for b in case.breaches if b.label == "HCO3"} == {"ceiling", "toxic", "ratio"}
    assert all(case.hco3_residual["low"] <= case.hco3_residual[key]
               <= case.hco3_residual["high"] for key in ("low", "avg", "high"))
    close(case.totals["HCO3"], case.hco3_residual["avg"])
    close(case.deltas["HCO3"], case.hco3_residual["avg"] - r.ppm["HCO3"])
    f.parameter_set.pin("HCO3_Min", case.hco3_residual["low"] + 1)
    r = f.evaluate(f.initial_vector())
    assert any(b.kind == "band" and b.label == "HCO3"
               for b in r.carbonate_stress[source][label].breaches)
    # The direct diagnostic itself cannot mutate doses, totals or scores.
    original = Formulation.load(data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
    rr = original.evaluate(original.initial_vector())
    original._carbonate_stress(original.pH_block, rr.doses, rr.ppm,
                               rr.ppm_low, rr.ppm_high, rr.proportions, rr.parameters)
    assert (rr.doses, rr.ppm, rr.score) == before
    print("PASS #175 residual band/ceiling/toxicity, zero-weight visibility, reporting-only behavior")


if __name__ == "__main__":
    negative_balance()
    counterfactual_physics()
    stress_status()
