"""Issue #198 phase 4: pH / acid-dose band and staged dosing contracts.

No solve: constructed PHBlocks and the five saved fixed vectors only. Run:
`.venv/bin/python test_proton_band.py`.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

from fertz.paths import data_dir
from fertz import chemistry
from fertz.chemistry import BandDimension, PHBlock
from fertz.model import Formulation, derive_acid_stock
from fertz.proton_band import STAGE_PH_STATES, STRIP_BIN_PH, predicted_pH
from fertz.recipes import chains

CHAINS = chains(data_dir())
KOH = {"fraction": 1, "molar_mass": 56.11, "proton_form": "direct"}


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-15)


def evaluate(recipe: str):
    formulation = Formulation.load(data_dir(), overrides=CHAINS[recipe])
    return formulation, formulation.evaluate(formulation.initial_vector())


def test_single_source_analytic() -> None:
    """A strong base with no ionic term: delta = mol x (s - 1) exactly."""
    block = PHBlock(10.0, 6.0, co2_exchange_fraction=0.9)
    block.add(100.0, KOH, label="KOH")
    dimension = BandDimension("KOH content", "KOH", "scale", 0.95, 1.08)
    band = block.proton_band([dimension])
    mol = 100.0 / 56.11 / 1000.0
    deltas = band.deltas("KOH content")
    assert close(deltas["low"], mol * (0.95 - 1.0))
    assert close(deltas["high"], mol * (1.08 - 1.0))
    # One dimension: worst case and RSS are the same move.
    assert close(band.worst_high.proton_total - band.central.proton_total,
                 band.rss(1))
    assert close(band.central.proton_total - band.worst_low.proton_total,
                 band.rss(-1))
    assert band.shares(1) == {"KOH content": 1.0}


def test_exchange_and_bound_protons_analytic() -> None:
    """CO2 exchange: (f - f_c) x the open-air extra. Blend bound protons:
    -inventory x (reference' - reference). The paired Resinator dimension
    equals its content and bound-proton moves applied together at the same
    end. SUCCZ-60's own block."""
    formulation, result = evaluate("SUCCZ-60")
    block = result.proton_band_inputs.pH_block
    sources = result.proton_source_bands
    exchange = sources["CO2 exchange"]
    extra = block.co2_exchange_extra(1.0)
    for end in ("low", "high"):
        expected = (exchange[end] - block.co2_exchange_fraction) * extra
        # Not exact since #207: the exchange fraction changes the final DIC and
        # so the final I (by design); measured 2e-4 / 7e-5 from the linear identity.
        assert close(exchange[f"delta_{end}"], expected, 1e-3), (end, expected)

    resinator = formulation.by_name["Resinator"]
    species = resinator.blend_titration["species"][0]
    inventory = result.doses["Resinator"] * species["moles_per_ml"]
    reference = species["proton_series"]["reference_bound_protons"]
    paired = sources["Resinator phosphate content + bound protons"]
    assert "Resinator phosphate bound protons" not in sources
    assert "Resinator phosphate content" not in sources
    bound_only = BandDimension("b", "Resinator", "bound_protons",
                               *paired["paired"], species="phosphate")
    content_only = BandDimension("c", "Resinator", "species", paired["low"],
                                 paired["high"], species="phosphate")
    band = block.proton_band([bound_only])
    for end in ("low", "high"):
        expected = -inventory * (bound_only.value(end) - reference)
        assert close(band.deltas("b")[end], expected, 1e-9), (end, expected)
        joint = block.rerun([(content_only, end), (bound_only, end)])
        assert close(paired[f"delta_{end}"],
                     joint.proton_total - block.proton_total), end
    # the user's 2026-10-12 figures were about -0.25 / +0.010 meq. With the
    # Ca/Mg pairs (#205) phosphate holds fewer protons at pH 6, so the
    # high end (more phosphate, more bound protons) no longer adds demand:
    # re-derived -0.232 / -0.027 meq. SUCCZ-60 re-solved 2026-11-20 (plantz
    # #192 step 7) has a smaller Resinator share (0.936 -> 0.799):
    # -0.199 / -0.0216 meq. The #220 step 4 re-solve raised it again
    # (0.799 -> 0.997): -0.246 / -0.0316 meq.
    assert -0.259e-3 < paired["delta_low"] < -0.234e-3, paired["delta_low"]
    assert -0.0365e-3 < paired["delta_high"] < -0.027e-3, paired["delta_high"]


def test_strength_dose_analytic() -> None:
    """Acid strength moves only the dose: dose_c / factor - dose_c."""
    _, result = evaluate("SUCCZ-60")
    dose = result.acid_dose_band["H2SO4 (60.3%)"]
    strength = result.proton_source_bands["H2SO4 (60.3%) strength"]
    assert strength["delta_low"] == strength["delta_high"] == 0.0
    for end, factor in (("low", 0.96), ("high", 1.04)):
        assert close(strength[f"dose_delta_{end}"]["H2SO4 (60.3%)"],
                     dose["central"] / factor - dose["central"])
    # Worst dose = worst demand over the molarity band.
    stock = derive_acid_stock(
        Formulation.load(data_dir()).by_name["H2SO4 (60.3%)"].acid_stock)
    assert close(dose["molarity"], stock.molarity)
    assert dose["worst_high"] > dose["central"] / 0.96 > dose["central"]


def test_zero_width_collapses() -> None:
    """A zero-width dimension reruns to central bit-for-bit; no dimensions
    give a band equal to central; a stock without strength_range adds none."""
    _, result = evaluate("SUCCZ-60")
    block = result.proton_band_inputs.pH_block
    assert block.rerun().proton_total == block.proton_total
    assert block.rerun().ionic_strength == block.ionic_strength
    for label in block.labels():
        if label:
            flat = BandDimension("flat", label, "scale", 1.0, 1.0)
            band = block.proton_band([flat])
            assert band.deltas("flat") == {"low": 0.0, "high": 0.0}
    empty = block.proton_band([])
    assert empty.worst_low == empty.worst_high == empty.central
    assert empty.rss(1) == empty.rss(-1) == 0.0
    # H2SO4 93.2 % and HCl (0/0, SDS point value / hazard band) and ph Down
    # (no strength_range) give no dimension.
    formulation = Formulation.load(data_dir())
    for name in ("H2SO4 (93.2%)", "HCl"):
        strength = formulation.by_name[name].proton_band["strength"]
        assert strength["low"] == strength["high"] == 1.0, name
    assert not (formulation.by_name["ph Down"].proton_band or {}).get("strength")
    for name in ("H2SO4 (93.2%)", "HCl", "ph Down"):
        assert f"{name} strength" not in result.proton_source_bands
    # A product without evidence (no proton_band) never becomes a dimension.
    keys = result.proton_source_bands
    for product in formulation.products:
        if not product.proton_band:
            assert not any(info["source"] == product.name
                           and info["kind"] in ("scale", "species")
                           for info in keys.values()), product.name


def test_worst_at_least_rss() -> None:
    for recipe in CHAINS:
        _, result = evaluate(recipe)
        band = result.demand_band
        assert band["worst_low"] <= band["rss_low"] <= band["central"] \
            <= band["rss_high"] <= band["worst_high"], (recipe, band)
        for name, dose in result.acid_dose_band.items():
            assert dose["worst_low"] <= dose["rss_low"] <= dose["central"] \
                <= dose["rss_high"] <= dose["worst_high"], (recipe, name, dose)
        print(f"  {recipe}: demand {band['central'] * 1000:.4f} meq, worst "
              f"{band['worst_low'] * 1000:.4f}-{band['worst_high'] * 1000:.4f}, "
              f"RSS {band['rss_low'] * 1000:.4f}-{band['rss_high'] * 1000:.4f}")


def test_resinator_matches_bounds_tool() -> None:
    """The paired Resinator dimension's bound protons are analyze_product_bounds'
    MKP+KOH label-equality values at the derived composition low (low end)
    and high (high end); the reference lies between them."""
    try:
        import analyze_product_bounds as bounds_tool
    except ImportError:  # a private analysis script that is not in the public repo
        print("  skipped: analyze_product_bounds.py is not in this repository")
        return
    formulation, result = evaluate("SUCCZ-60")
    resinator = formulation.by_name["Resinator"]
    protons = []
    for table in (resinator.composition_low, resinator.composition,
                  resinator.composition_high):
        assert table is not None
        case = bounds_tool.bounds([bounds_tool.MKP, bounds_tool.KOH],
                                  {"P": table["P"], "K": table["K"]},
                                  "label_equality", 6.0, 0.0)
        witness = case["min"]["witness_mass_fractions"]
        mkp = witness["KH2PO4"] / bounds_tool.MKP["mass"]
        koh = witness.get("KOH", 0.0) / bounds_tool.KOH["mass"]
        protons.append(2 - koh / mkp)
    paired = result.proton_source_bands[
        "Resinator phosphate content + bound protons"]["paired"]
    assert abs(paired[0] - protons[0]) < 1e-9
    assert abs(paired[1] - protons[2]) < 1e-9
    reference = (resinator.blend_titration["species"][0]["proton_series"]
                 ["reference_bound_protons"])
    assert paired[0] <= reference <= paired[1]


def test_staged_dosing() -> None:
    for recipe in CHAINS:
        formulation, result = evaluate(recipe)
        stages = result.acid_dose_stages
        if not result.acid_dose_band:
            assert stages == []
            continue
        assert stages[0]["label"].startswith("Initial")
        assert stages[1]["label"].startswith("Expected")
        assert abs(stages[1]["predicted_pH"] - formulation.settings.pH) < 1e-5
        names = list(stages[0]["cumulative"])
        for name in names:
            band = result.acid_dose_band[name]
            assert close(stages[0]["cumulative"][name], band["worst_low"])
            assert close(stages[1]["cumulative"][name], band["central"])
            assert close(stages[-1]["cumulative"][name], band["rss_high"], 1e-9)
            assert all(stage["add"][name] >= 0 for stage in stages)
        pHs = [stage["predicted_pH"] for stage in stages]
        assert pHs[0] >= pHs[1]
        # #203: every stage carries fresh / rested / air pH, ordered
        # (losing CO2 raises pH), and each curve steps below one strip bin.
        block = result.proton_band_inputs.pH_block
        for stage in stages:
            assert stage["exchange_fraction"] == block.co2_exchange_fraction
            # At full exchange (HYDRO's aerated reservoir) the rested
            # solution is the open-air one, so those two pHs are equal.
            assert stage["predicted_pH_fresh"] < stage["predicted_pH"]
            if block.co2_exchange_fraction < 1.0:
                assert stage["predicted_pH"] < stage["predicted_pH_air"]
            else:
                assert stage["predicted_pH"] == stage["predicted_pH_air"]
        for key, _ in STAGE_PH_STATES:
            curve = [stage[key] for stage in stages]
            assert all(a > b for a, b in zip(curve, curve[1:]))
            assert all(abs(a - b) < STRIP_BIN_PH
                       for a, b in zip(curve[1:], curve[2:]))
        assert all(stage.get("within_bin", True) for stage in stages)
        print(f"  {recipe}: {len(stages) - 2} increments of "
              f"{stages[-1]['add'][names[0]]:.4f} mL, pH "
              f"{pHs[0]:.3f} -> {pHs[1]:.3f} -> {pHs[-1]:.3f}")


def test_stage_pH_states() -> None:
    """#203: each state's pH is a root of that state's own balance -- the
    block rebuilt at that pH and exchange fraction asks for exactly the
    acid added -- and the issue's audited fresh-mix values hold."""
    # Re-derived with the Ca/Mg ion pairs (#205) and again with the final-state
    # ionic strength (#207: LEAFY-100 fresh 5.21 -> 5.22, SUCCZ-60 unchanged);
    # PHREEQC's fresh pH at the same doses is 5.23 and 5.13
    # (benchmark_saved_recipes.py). The 2026-11-20 re-solves (plantz #192
    # step 7) moved LEAFY-100 fresh 5.22 -> 5.21 and SUCCZ-60 air 6.39 ->
    # 6.40; PHREEQC's fresh pH at the new doses is still 5.23 and 5.13.
    # The #220 RO H2O (Inferred) recalibration (2026-11-22, less RO alkalinity,
    # smaller doses) moved LEAFY-100 5.21/6.27 -> 5.22/6.26 and SUCCZ-60
    # 5.12/6.40 -> 5.13/6.39; PHREEQC's fresh pH not rerun for it. The #220
    # step 4 re-solve (2026-11-23) moved SUCCZ-60 air 6.39 -> 6.38.
    audited = {"LEAFY-100": (5.22, 6.00, 6.26), "SUCCZ-60": (5.13, 6.00, 6.38)}
    for recipe, expected in audited.items():
        _, result = evaluate(recipe)
        inputs = result.proton_band_inputs
        block = inputs.pH_block
        molarities = {name: info["molarity"]
                      for name, info in result.acid_dose_band.items()}
        for stage in result.acid_dose_stages:
            for key, fraction in STAGE_PH_STATES:
                pH = stage[key]
                if fraction is None:
                    fraction = block.co2_exchange_fraction
                rebuilt = PHBlock(block.volume_l, pH,
                                  co2_exchange_fraction=fraction)
                for method, kwargs in block._calls:
                    getattr(rebuilt, method)(**kwargs)
                added = sum(
                    stage["cumulative"][product.name]
                    * molarities[product.name] / 1000.0
                    * chemistry.acid_proton_equivalents(
                        pH, rebuilt.ionic_strength, product.chemistry,
                        rebuilt.ion_pairs)
                    for product, _ in inputs.acids)
                # 1e-6 pH bisection tolerance against the curve's slope.
                assert abs(rebuilt.proton_total - added) < 1e-7, (
                    recipe, stage["label"], key)
        central = result.acid_dose_stages[1]
        got = tuple(round(central[key], 2) for key, _ in STAGE_PH_STATES)
        assert got == expected, (recipe, got)
        print(f"  {recipe}: central dose pH fresh/rested/air {got}")
    # A block with no exchange set: fresh and rested coincide.
    _, result = evaluate("SUCCZ-60")
    inputs = result.proton_band_inputs
    molarities = {name: info["molarity"]
                  for name, info in result.acid_dose_band.items()}
    dose = result.acid_dose_stages[1]["cumulative"]
    still = inputs.pH_block.rerun(
        [(BandDimension("x", "", "exchange", 0.0, 0.0), "low")])
    assert predicted_pH(still, inputs, dose, molarities) == predicted_pH(
        still, inputs, dose, molarities, 0.0)


def test_central_unchanged_and_lazy() -> None:
    """The band reads the evaluation's block; it never changes the result,
    and the batch path carries none."""
    formulation, result = evaluate("SUCCZ-60-ACID")
    before = (dict(result.doses), result.demand, result.quality)
    assert "proton_band_report" not in result.__dict__   # not computed yet
    assert result.demand_band["central"] == result.demand
    assert (dict(result.doses), result.demand, result.quality) == before
    assert result.proton_band_inputs.pH_block.demand == result.demand
    batch = formulation.evaluate_batch([formulation.initial_vector()])
    assert not hasattr(batch, "demand_band")


def test_blend_ion_range() -> None:
    """#209: a dosed blend's spectator-ion row is a band dimension running
    from the low composition with a monovalent unlisted ion to the high
    composition with a divalent one; only ionic strength moves."""
    formulation = Formulation.load(
        data_dir(), overrides=chains(data_dir())["LEAFY-100"])
    # Dosed explicitly: a re-solve may drop it (the 2026-11-20 LEAFY-100
    # layer doses none); 0.1557 is its share in the layer before that.
    formulation.parameter_set.pin("P_FloraNova_Bloom", 0.15565509296748578)
    result = formulation.evaluate(formulation.initial_vector())
    product = next(p for p in formulation.products
                   if p.name == "FloraNova Bloom")
    assert result.doses.get(product.name, 0.0) > 0
    low, high = product.blend_ionic_range
    density = product.density_g_ml
    central = chemistry.blend_ionic_per_gram(
        product.composition, product.blend_titration, density)
    assert math.isclose(product.blend_ionic_per_unit, density * central)
    assert math.isclose(low * central, chemistry.blend_ionic_per_gram(
        product.composition_low, product.blend_titration, density, 1.0))
    assert math.isclose(high * central, chemistry.blend_ionic_per_gram(
        product.composition_high, product.blend_titration, density, 2.0))
    assert low < 1.0 < high
    report = result.proton_band_report
    source = report.proton_source_bands["FloraNova Bloom ions"]
    assert source["kind"] == "ionic" and (source["low"], source["high"]) == (
        low, high)
    dimension = next(d for d in report.dimensions
                     if d.key == "FloraNova Bloom ions")
    block = formulation.pH_block
    row = next(kwargs["contribution"] for method, kwargs in block._calls
               if method == "add_ionic" and kwargs["label"] == product.name)
    for end, factor in (("low", low), ("high", high)):
        rerun = block.rerun([(dimension, end)])
        expected_shift = 0.5 * row * (factor - 1.0)
        assert math.isclose(
            rerun.ionic_strength_as_added - block.ionic_strength_as_added,
            expected_shift, rel_tol=1e-9)
        # The final-state I (#207) follows it, damped by the extra ion pairing
        # the added strength causes (measured 2.1 % low, 2.1 % high).
        assert math.isclose(rerun.ionic_strength - block.ionic_strength,
                            expected_shift, rel_tol=5e-2)
    # More ionic strength lowers the demand slightly; the effect is small.
    assert source["delta_high"] < 0 < source["delta_low"]
    assert abs(source["delta_high"]) < 1e-3 * result.demand
    # A blend without a composition range still spans the two fill ends.
    si_tech = next(p for p in formulation.products if p.name == "Si Tech")
    floragro = next(p for p in formulation.products if p.name == "FloraGro")
    assert si_tech.blend_ionic_range == (1.0, 1.0)   # hydroxide: no open charge
    assert floragro.blend_ionic_range[0] < 1.0 < floragro.blend_ionic_range[1]


def test_water_carbon_endpoint() -> None:
    """A water moved to its low/high analysis reruns with that endpoint's
    carbon state everywhere (central_only waters have no width)."""
    _, result = evaluate("SUCCZ-60")
    block = result.proton_band_inputs.pH_block
    for label in block.water_endpoint_labels():
        dimension = BandDimension("w", label, "water_carbon", "low", "high")
        for end in ("low", "high"):
            rerun = block.rerun([(dimension, end)])
            source = next(s for s in rerun._carbonate_sources
                          if s["label"] == label)
            original = next(s for s in block._carbonate_sources
                            if s["label"] == label)
            assert close(source["dic_mol"],
                         original["dic_endpoints_mol"][end])


def test_batch_log_report() -> None:
    """The committed log validates; a synthetic batch at the central dose
    predicts the target pH, and its band position is reported."""
    try:
        import report_batch_log as tool
    except ImportError:  # a private analysis script that is not in the public repo
        print("  skipped: report_batch_log.py is not in this repository")
        return
    log = Path(__file__).resolve().parent / "data/batch_log.json"
    committed = tool.validate(tool.load_log(log))
    assert "No batches logged yet" in tool.render(committed)
    with tempfile.TemporaryDirectory() as folder, patch.object(
            tool, "log_path", lambda: Path(folder) / "batch_log.json"):
        assert tool.load_log() == {"batches": []}
    _, result = evaluate("SUCCZ-60")
    band = result.acid_dose_band["H2SO4 (60.3%)"]
    batch = {"date": "2026-10-12", "recipe": "SUCCZ-60", "gallons": 6.0,
             "target_pH": 6.0, "acid": "H2SO4 (60.3%)",
             "additions": [{"cumulative_ml": band["central"], "strip_pH": 6.25},
                           {"cumulative_ml": band["worst_high"] + 0.1,
                            "strip_pH": 5.5}]}
    tool.validate({"batches": [batch]})
    report = tool.evaluate_batch(batch)
    first = report["rows"][0]
    assert abs(first["predicted_pH"] - 6.0) < 1e-5
    assert abs(first["residual"] - 0.25) < 1e-5 and not first["within_half_bin"]
    assert report["position"] == "OUTSIDE the worst-case band"
    assert "| 6.25 | 6.00 | +0.25 | no |" in tool.render([batch])
    for broken in ({**batch, "chain": ["SUCCZ"]},
                   {**batch, "additions": [{"cumulative_ml": 1.0, "strip_pH": 6},
                                           {"cumulative_ml": 0.5, "strip_pH": 6}]}):
        try:
            tool.validate({"batches": [broken]})
        except ValueError:
            continue
        raise AssertionError(broken)


def buffer_formulation(evidence=None, **patch):
    """SUCCZ-60 with both bicarbonate buffers on and P_Buffer_Total = 1 (the
    saved recipes dose neither), plus its vector with both dosed (#201)."""
    product_patch = {name: dict(patch.get(name, {})) for name in BUFFERS}
    if evidence is not None:
        for name in BUFFERS:
            product_patch[name]["composition_evidence"] = evidence[name]
    formulation = Formulation.load(data_dir(), overrides=CHAINS["SUCCZ-60"],
                                   product_patch=product_patch)
    for name in BUFFERS:
        formulation.parameter_set.pin(
            formulation.by_name[name].enable_parameter, True)
    formulation.parameter_set.pin("P_Buffer_Total", 1.0)
    names = [p.name for p in formulation.free_products()]
    vector = formulation.initial_vector()
    for name in BUFFERS:
        vector[names.index(name)] = 0.3
    return formulation, vector


BUFFERS = ("NaHCO3", "KHCO3")
RECORDS = {name: json.load(open(data_dir() / "products" / f"{slug}.json"))
           for name, slug in (("NaHCO3", "nahco3"), ("KHCO3", "khco3"))}
SPEC = {"NaHCO3": (0.99, 1.005), "KHCO3": (0.99, 1.015)}


def test_buffer_evidence_derivation() -> None:
    """#201: spec assay x 0-2 % uptake, central = spec midpoint x water
    midpoint (pure-compound cap included), labels untouched."""
    formulation, vector = buffer_formulation()
    for name in BUFFERS:
        record = RECORDS[name]
        product = formulation.by_name[name]
        evidence = record["composition_evidence"]
        assert evidence["content"]["basis"] == "spec"
        assert evidence["water"]["uptake"] == {"low": 0.0, "high": 0.02}
        flag = {"NaHCO3": "INFERRED", "KHCO3": "BRAND UNVERIFIED"}[name]
        assert flag in json.dumps(evidence), name
        assert record["chemistry"]["fraction"] == 1
        assert product.chemistry["fraction"] == 1
        low, high = SPEC[name]
        cap = 1.0 / (record["purity"] * 1)
        s = (min((low + high) / 2.0, cap), min(low, cap), min(high, cap))
        f = (1.0 - 0.02, 1.0 - 0.01, 1.0)
        central = s[0] * f[1]
        assert close(product.purity, record["purity"] * central), name
        # Records no longer carry the unsourced 0.99.
        assert record["purity"] == 1
        assert product.composition == record["composition"]
        assert product.label_composition == record["composition"]
        scale = product.proton_band["titratable"]
        assert close(scale["low"], s[1] * f[0] / central)
        assert close(scale["high"], s[2] * f[2] / central)
        for key, value in product.composition.items():
            assert (product.composition_low[key] <= value
                    <= product.composition_high[key]), (name, key)
            assert close(product.composition_low[key], value * scale["low"])
            assert close(product.composition_high[key], value * scale["high"])
        # No gram carries more active compound than the pure salt.
        assert product.purity * scale["high"] <= 1.0 + 1e-12, name
    assert close(formulation.by_name["NaHCO3"].purity, 0.9975 * 0.99)
    assert close(formulation.by_name["KHCO3"].purity, 0.99)
    # Both buffers enter the band as `scale` dimensions when dosed.
    result = formulation.evaluate(vector)
    assert all(result.doses[name] > 0 for name in BUFFERS), result.doses
    bands = result.proton_source_bands
    for name in BUFFERS:
        row = bands[f"{name} content"]
        assert row["kind"] == "scale" and row["source"] == name
        assert row["low"] < 1.0 < row["high"] and row["basis"]
        assert row["delta_low"] < 0.0 < row["delta_high"]


def test_buffer_uptake_invariance_and_analytic_delta() -> None:
    """#201: a different uptake window changes the dose (water mass) but not
    the active mass, DIC, alkalinity, nutrient or acid result; the band
    delta is mol x (s - 1) x (1 - final_factor (1 - exchange)) plus a
    sub-percent ionic-strength term."""
    runs = []
    for window in ((0.0, 0.0), (0.0, 0.02), (0.05, 0.10)):
        evidence = {}
        for name in BUFFERS:
            record = RECORDS[name]["composition_evidence"]
            evidence[name] = dict(record, water={"uptake": {
                "low": window[0], "high": window[1]}})
        formulation, vector = buffer_formulation(evidence)
        result = formulation.evaluate(vector)
        runs.append((window, formulation, result))
    base_result = runs[0][2]
    for window, formulation, result in runs:
        f_c = 1.0 - sum(window) / 2.0
        for name in BUFFERS:
            product = formulation.by_name[name]
            expected = RECORDS[name]["composition_evidence"]["content"]
            assert close(product.purity, min(
                sum(SPEC[name]) / 2.0, 1.0) * f_c), (name, window)
            active = result.doses[name] * product.purity
            ref = base_result.doses[name] * runs[0][1].by_name[name].purity
            assert close(active, ref), (name, window)
            assert expected
        block = result.proton_band_inputs.pH_block
        ref_block = base_result.proton_band_inputs.pH_block
        assert close(block._salt_dic, ref_block._salt_dic)
        salts = [src for src in block._carbonate_sources
                 if src["kind"] == "bicarbonate salt"]
        assert sorted(src["label"] for src in salts) == sorted(BUFFERS)
        # One mole of DIC and one equivalent of alkalinity per mole of salt.
        assert all(close(src["dic_mol"], src["initial_alkalinity_eq"])
                   for src in salts)
        assert close(sum(src["initial_alkalinity_eq"] for src in salts),
                     block._salt_dic)
        assert close(result.demand, base_result.demand)
        assert all(close(result.ppm[k], base_result.ppm[k])
                   for k in base_result.ppm)
        assert close(result.hco3_residual["avg"],
                     base_result.hco3_residual["avg"])
    # Analytic band delta on the evaluation's own block.
    formulation, vector = buffer_formulation()
    result = formulation.evaluate(vector)
    block = result.proton_band_inputs.pH_block
    _, _, _, final_factor = block._carbonate_target()
    per_mol = 1.0 - final_factor * (1.0 - block.co2_exchange_fraction)
    for name in BUFFERS:
        product = formulation.by_name[name]
        chem = product.chemistry
        mol = (result.doses[name] * product.purity / chem["molar_mass"]
               / 1000.0)
        row = result.proton_source_bands[f"{name} content"]
        for end in ("low", "high"):
            expected = mol * (row[end] - 1.0) * per_mol
            assert math.isclose(row[f"delta_{end}"], expected,
                                rel_tol=0.01), (name, end, expected,
                                                row[f"delta_{end}"])
    # A bare 1 mg block: the ionic-strength term is 0.3 % of the delta.
    block = PHBlock(10.0, 6.0, co2_exchange_fraction=0.9)
    chem = RECORDS["NaHCO3"]["chemistry"]
    block.add_carbonate_salt(1.0, chem, label="NaHCO3")
    _, _, _, final_factor = block._carbonate_target()
    mol = 1.0 / chem["molar_mass"] / 1000.0
    dimension = BandDimension("NaHCO3 content", "NaHCO3", "scale", 0.98, 1.01)
    deltas = block.proton_band([dimension]).deltas("NaHCO3 content")
    per_mol = 1.0 - final_factor * (1.0 - 0.9)
    assert math.isclose(deltas["low"], mol * (0.98 - 1.0) * per_mol,
                        rel_tol=0.01), deltas
    assert math.isclose(deltas["high"], mol * (1.01 - 1.0) * per_mol,
                        rel_tol=0.01), deltas


def test_high_target_bracket_stays_finite() -> None:
    """Issue #221: at target pH 8 the stage search probes pH 12, where the
    CO2-exchanged curves diverge (open-air DIC grows without bound, I goes
    NaN). The search pulls that end back toward the target, so the band and
    stages compute with no numpy warning; the envelope note still flags pH 8."""
    import warnings
    formulation = Formulation.load(data_dir(), overrides=CHAINS["LEAFY-100"])
    formulation.parameter_set.pin("pH", 8.0)
    formulation._apply_settings_from_parameters()
    result = formulation.evaluate(formulation.initial_vector())
    assert result.proton_total > 0, "fixture must need acid at pH 8"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        band = result.demand_band
        stages = result.acid_dose_stages
    assert all(math.isfinite(float(v)) for v in band.values()), band
    assert band["central"] > 0
    assert stages, "acid at pH 8 must produce dosing stages"
    expected = next(s for s in stages if s["label"] == "Expected (central)")
    assert abs(expected["predicted_pH"] - 8.0) < 1e-3, expected
    # Every stage resolves on all three CO2 states (measured 2026-11-23:
    # central fresh 6.84, open air 8.03); the diverging end must not cost a root.
    for stage in stages:
        for key, _ in STAGE_PH_STATES:
            assert stage[key] is not None, (stage["label"], key)
    assert 6.5 < expected["predicted_pH_fresh"] < 7.5, expected
    assert 7.9 < expected["predicted_pH_air"] < 8.2, expected
    assert result.target_pH_warning is not None


def main() -> None:
    for test in (test_single_source_analytic,
                 test_exchange_and_bound_protons_analytic,
                 test_strength_dose_analytic,
                 test_zero_width_collapses,
                 test_worst_at_least_rss,
                 test_resinator_matches_bounds_tool,
                 test_staged_dosing,
                 test_stage_pH_states,
                 test_central_unchanged_and_lazy,
                 test_blend_ion_range,
                 test_water_carbon_endpoint,
                 test_batch_log_report,
                 test_buffer_evidence_derivation,
                 test_buffer_uptake_invariance_and_analytic_delta,
                 test_high_target_bracket_stays_finite):
        test()
        print(f"{test.__name__}: ok")
    print("issue #198 pH/acid band: ok")


if __name__ == "__main__":
    main()
