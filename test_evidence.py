"""Issue #198: evidence-layered composition derivation contracts.

Phase-2 cases attach evidence through `product_patch` or a copied record;
the phase-3 cases check the populated `data/products` evidence. Run:
`.venv/bin/python test_evidence.py`.
"""
from __future__ import annotations

import json
import math
from copy import deepcopy

from fertz.paths import data_dir
from fertz import evidence
from fertz.model import Formulation, K2O_TO_K, P2O5_TO_P
from fertz.recipes import SAVED_RECIPES, resolve_chain
from fertz.store import load_spec

PRIORS = json.load(open(data_dir() / "composition_priors.json"))
ASSAYS = PRIORS["product_assays"]["records"]
PRIORS = PRIORS["priors"]
RECORDS = {p["name"]: p for p in load_spec(data_dir())["products"]}
TOL = 1e-12


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=TOL, abs_tol=1e-15)


def raises(function, *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


def with_evidence(name: str, block: dict) -> dict:
    raw = deepcopy(RECORDS[name])
    raw["composition_evidence"] = block
    return raw


def maxibloom_evidence(**extra) -> dict:
    samples = ASSAYS["MaxiBloom"]["samples"]
    return dict({"content": {
        "basis": "assay", "prior": {"population": "ky_specialty"},
        "assays": [{k: s[k] for k in ("source", "sample", "year", "values")}
                   for s in samples]}}, **extra)


def endpoints(derived) -> list[dict]:
    return [derived.composition_low, derived.composition,
            derived.composition_high]


def check_oxides_and_n_forms(derived) -> None:
    for table in endpoints(derived):
        for element, oxide, factor in (("P", "P2O5", P2O5_TO_P),
                                       ("K", "K2O", K2O_TO_K)):
            if element in table and oxide in table:
                assert close(table[element], table[oxide] * factor), \
                    (element, table)
        forms = [table[k] for k in evidence.N_FORMS if k in table]
        if forms and "N" in table:
            assert close(sum(forms), table["N"]), table


def check_ordered(derived) -> None:
    low, high = derived.composition_low, derived.composition_high
    assert low is not None and high is not None
    for key, central in derived.composition.items():
        assert low[key] <= central <= high[key], key


def test_maxibloom_central_and_assays() -> None:
    raw = with_evidence("MaxiBloom", maxibloom_evidence())
    derived = evidence.derive(raw, PRIORS)
    rows = PRIORS["ky_specialty"]["nutrients"]
    label = RECORDS["MaxiBloom"]["composition"]
    for key, value in label.items():
        source = {"P": "P2O5", "K": "K2O", "NH4": "N",
                  "NO3": "N"}.get(key, key)
        expected = value * rows[source]["central"]
        assert close(derived.composition[key], expected), key
    low, high = derived.composition_low, derived.composition_high
    assert low is not None and high is not None
    for sample in ASSAYS["MaxiBloom"]["samples"]:
        for key, value in sample["values"].items():
            assert low[key] <= value <= high[key], (sample["sample"], key)
    # Assays widen the range, never move central.
    no_assays = with_evidence("MaxiBloom", {"content": {
        "basis": "prior", "prior": {"population": "ky_specialty"}}})
    assert evidence.derive(no_assays, PRIORS).composition == derived.composition
    # The label is never rewritten: S stays the 4 % guarantee.
    assert raw["composition"]["S"] == 0.04
    check_oxides_and_n_forms(derived)
    check_ordered(derived)
    assert "assay" in derived.range_provenance["S"]


def test_blend_species_scale_with_anchor() -> None:
    raw = with_evidence("MaxiBloom", maxibloom_evidence(
        water={"uptake": {"low": 0.02, "high": 0.08}}))
    derived = evidence.derive(raw, PRIORS)
    rows = PRIORS["ky_specialty"]["nutrients"]
    f_c = 1.0 - 0.05
    before = {s["name"]: s["moles_per_g"] for s in
              RECORDS["MaxiBloom"]["chemistry"]["blend_titration"]["species"]}
    after = {s["name"]: s["moles_per_g"] for s in
             derived.chemistry["blend_titration"]["species"]}
    assert close(after["phosphate"],
                 before["phosphate"] * rows["P2O5"]["central"] * f_c)
    assert close(after["ammonium"],
                 before["ammonium"] * rows["N"]["central"] * f_c)
    # Species and their anchor's composition move by the same factor.
    for species, anchor in (("phosphate", "P"), ("ammonium", "NH4")):
        assert close(after[species] / before[species],
                     derived.composition[anchor]
                     / RECORDS["MaxiBloom"]["composition"][anchor])
    band = derived.proton_band["species"]["phosphate"]
    assert band["low"] < 1.0 < band["high"]
    check_oxides_and_n_forms(derived)
    check_ordered(derived)
    # Titration endpoints are carried and must bracket the reference.
    titrated = with_evidence("MaxiBloom", maxibloom_evidence(titration={
        "reference_bound_protons": {"phosphate": {"low": 1.73, "high": 2.17}}}))
    band = evidence.derive(titrated, PRIORS).proton_band["species"]["phosphate"]
    assert band["reference_bound_protons"] == {"low": 1.73, "high": 2.17}
    outside = with_evidence("MaxiBloom", maxibloom_evidence(titration={
        "reference_bound_protons": {"phosphate": {"low": 1.0, "high": 1.5}}}))
    assert raises(evidence.derive, outside, PRIORS)
    # `paired` marks a species with endpoints; any other name raises.
    paired = with_evidence("MaxiBloom", maxibloom_evidence(titration={
        "reference_bound_protons": {"phosphate": {"low": 1.73, "high": 2.17}},
        "paired": ["phosphate"]}))
    band = evidence.derive(paired, PRIORS).proton_band["species"]["phosphate"]
    assert band["paired"] is True
    for bad in (["ammonium"], "phosphate"):
        unpaired = with_evidence("MaxiBloom", maxibloom_evidence(titration={
            "reference_bound_protons": {"phosphate": {"low": 1.73,
                                                      "high": 2.17}},
            "paired": bad}))
        assert raises(evidence.derive, unpaired, PRIORS), bad


def test_prior_blend_with_urea_and_clamps() -> None:
    # Any labelled record with Urea exercises all three N forms.
    name = next(n for n, r in RECORDS.items()
                if r["composition"].get("Urea") and r.get("kind") == "product"
                and not evidence.is_formula(r))
    raw = with_evidence(name, {"content": {
        "basis": "prior", "prior": {"population": "ky_specialty"}},
        "water": {"uptake": {"low": 0.0, "high": 0.05}}})
    raw["composition_low"] = raw["composition_high"] = None  # phase 3 drops them
    derived = evidence.derive(raw, PRIORS)
    check_oxides_and_n_forms(derived)
    check_ordered(derived)
    # Floors / ceilings clamp every endpoint and keep the order.
    label = RECORDS["MaxiBloom"]["composition"]
    clamped = with_evidence("MaxiBloom", {"content": {
        "basis": "prior", "prior": {"population": "ky_specialty"},
        "stoichiometric_floor": {"S": 0.046167455},
        "stoichiometric_ceiling": {"Mg": label["Mg"] * 1.2}}})
    derived = evidence.derive(clamped, PRIORS)
    low, high = derived.composition_low, derived.composition_high
    assert low is not None and high is not None
    assert close(low["S"], 0.046167455)
    assert derived.composition["S"] >= low["S"]
    assert close(high["Mg"], label["Mg"] * 1.2)
    check_ordered(derived)


def test_formula_effective_purity() -> None:
    record = RECORDS["KNO3"]
    spec = {"content": {"basis": "spec", "spec": {
        "assay": {"low": 0.985, "high": 1.0}, "source": "test"}}}
    plain = evidence.derive(dict(record, composition_evidence=spec), PRIORS,
                            purity=record["purity"])
    assert plain.composition == record["composition"]
    check_ordered(plain)
    recipe = resolve_chain(data_dir(), "SUCCZ-60")
    reference = Formulation.load(data_dir(), overrides=recipe)
    parameters = reference.parameters()
    vector = [parameters.get(p.parameter, 0.0)
              for p in reference.free_products()]
    base = reference.evaluate(vector)
    active = []
    for uptake in ((0.0, 0.0), (0.02, 0.08), (0.1, 0.3)):
        block = dict(spec, water={"uptake": {"low": uptake[0],
                                             "high": uptake[1]}})
        formulation = Formulation.load(
            data_dir(), overrides=recipe,
            product_patch={"KNO3": {"composition_evidence": block}})
        product = formulation.by_name["KNO3"]
        result = formulation.evaluate(vector)
        f_c = 1.0 - 0.5 * sum(uptake)
        assert close(product.purity,
                     record["purity"] * 0.9925 * f_c)
        assert product.composition == record["composition"]
        assert product.label_composition == record["composition"]
        active.append(result.doses["KNO3"] * product.purity)
        # Central nutrient totals and acid demand are moisture-invariant.
        assert all(close(result.ppm[k], base.ppm[k]) for k in base.ppm)
        assert close(result.demand, base.demand)
        assert result.ppm_low["K"] <= result.ppm["K"] <= result.ppm_high["K"]
    assert all(close(a, active[0]) for a in active)


def test_zero_width_evidence_collapses() -> None:
    recipe = resolve_chain(data_dir(), "SUCCZ-60")
    plain = Formulation.load(data_dir(), overrides=recipe, product_patch={
        "KNO3": {"composition_evidence": None},
        "Foliage Pro": {"composition_evidence": None}})
    parameters = plain.parameters()
    vector = [parameters.get(p.parameter, 0.0) for p in plain.free_products()]
    zero = Formulation.load(data_dir(), overrides=recipe, product_patch={
        "KNO3": {"composition_evidence": {
            "content": {"basis": "spec", "spec": {
                "assay": {"low": 1.0, "high": 1.0}, "source": "test"}},
            "water": {"uptake": {"low": 0.0, "high": 0.0}}}},
        "Foliage Pro": {"composition_evidence": {
            "water": {"uptake": {"low": 0.0, "high": 0.0}}}}})
    a, b = plain.evaluate(vector), zero.evaluate(vector)
    assert a.doses == b.doses and a.ppm == b.ppm and a.demand == b.demand
    assert a.quality == b.quality


def test_validation() -> None:
    label = RECORDS["Ca Prills"]["composition"]
    explicit = with_evidence("Ca Prills", {"water": {"uptake": {
        "low": 0.0, "high": 0.02}}})
    explicit["composition_low"] = explicit["composition_high"] = label
    assert raises(evidence.derive, explicit, PRIORS)
    assert raises(Formulation.load, data_dir(), product_patch={"Ca Prills": {
        "composition_low": label, "composition_high": label}})
    inverted = deepcopy(RECORDS["RO H2O"])
    inverted["composition_low"], inverted["composition_high"] = (
        inverted["composition_high"], inverted["composition_low"])
    assert raises(evidence.derive, inverted, PRIORS)
    assert raises(Formulation.load, data_dir(), product_patch={"RO H2O": {
        "composition_low": RECORDS["RO H2O"]["composition_high"]}})
    for bad in ({"content": {"basis": "guess"}},
                {"water": {"uptake": {"low": 0.1, "high": 0.05}}},
                {"water": {"uptake": {"low": 0, "high": 0.1},
                           "efflorescence": {"low": 0, "high": 0.1}}},
                {"unknown": 1},
                {"content": {"basis": "assay",
                             "prior": {"population": "ky_specialty"}}}):
        assert raises(evidence.derive, with_evidence("MaxiBloom", bad),
                      PRIORS), bad
    assert raises(evidence.derive, with_evidence("MaxiBloom", {"content": {
        "basis": "prior", "prior": {"population": "ky_specialty"}}}), None)
    assert raises(evidence.derive, with_evidence("H2SO4 (60.3%)", {
        "water": {"uptake": {"low": 0, "high": 0.01}}}), PRIORS)
    # Acid strength range: validated and carried as a proton-band factor.
    acid = deepcopy(RECORDS["H2SO4 (60.3%)"]["acid_stock"])
    acid["strength_range"] = {"rel_low": -0.04, "rel_high": 0.04,
                              "basis": "test"}
    product = Formulation.load(data_dir(), product_patch={
        "H2SO4 (60.3%)": {"acid_stock": acid}}).by_name["H2SO4 (60.3%)"]
    assert product.proton_band == {"strength": {"low": 0.96, "high": 1.04}}
    acid["strength_range"] = {"rel_low": 0.01, "rel_high": 0.04,
                              "basis": "test"}
    assert raises(Formulation.load, data_dir(), product_patch={
        "H2SO4 (60.3%)": {"acid_stock": acid}})


def test_no_evidence_is_unchanged() -> None:
    formulation = Formulation.load(data_dir())
    for product in formulation.products:
        if product.kind == "buffer_total":
            continue
        record = RECORDS[product.name.removeprefix("Extra ")]
        assert product.label_composition == record["composition"]
        if record.get("composition_evidence") or (
                record.get("acid_stock") or {}).get("strength_range"):
            continue
        assert product.composition == product.label_composition
        assert product.range_provenance == {} and product.proton_band == {}
        assert not product.is_stock


# Phase 3 population by class (#198). Deferred blends keep no evidence
# (#154 stays open for them); ph Down has no sourced strength range, and
# HCl's is 0/0 (SDS hazard band, the user, 2026-10-12).
DEFERRED = ("FloraGro", "Cal Mag", "BioThrive Grow", "BioThrive Bloom",
            "Si Tech", "Expert Plant Food")
STOCKS = ("CuSO4.5H2O.Na4EDTA", "FeSO4.7H2O.Na4EDTA", "MnSO4.H2O.Na4EDTA",
          "ZnSO4.7H2O.Na4EDTA", "(NH4)6Mo7O24.4H2O")


def test_phase3_population() -> None:
    formulation = Formulation.load(data_dir())
    for product in formulation.products:
        low = product.composition_low or {}
        high = product.composition_high or {}
        for key, value in product.composition.items():
            assert low.get(key, value) <= value <= high.get(key, value), \
                (product.name, key)
        record = RECORDS.get(product.name.removeprefix("Extra "))
        if record and record.get("composition_evidence"):
            # Label never rewritten; formula content never above the pure
            # compound before the water/stock factor.
            assert product.label_composition == record["composition"]
            content = record["composition_evidence"].get("content")
            if evidence.is_formula(record) and content \
                    and set(record["composition_evidence"]) == {"content"}:
                fraction = record["chemistry"].get("fraction", 1.0)
                assert product.purity * fraction <= 1.0 + TOL, product.name
    for name in DEFERRED:
        assert "composition_evidence" not in RECORDS[name], name
    for name in STOCKS:
        assert formulation.by_name[name].is_stock, name
    assert not formulation.by_name["FeNa-EDDHA"].is_stock
    for name, strength in (("H2SO4 (60.3%)", (0.96, 1.04)),
                           ("H2SO4 (93.2%)", (1.0, 1.0)),
                           ("HCl", (1.0, 1.0)),
                           ("H3PO4", (1.0, (0.80 * 1.629) / (0.76 * 1.585)))):  # #217
        band = formulation.by_name[name].proton_band["strength"]
        assert close(band["low"], strength[0]) and close(band["high"], strength[1])
    assert "Sunnyside" in RECORDS["HCl"]["acid_stock"]["strength_range"]["basis"]
    assert "strength_range" not in RECORDS["ph Down"]["acid_stock"]
    # The +/-15 % ranges are gone.
    for name in ("Ca Prills", "Mg Prills", "Orchid Food"):
        assert RECORDS[name]["composition_low"] is None, name


def test_phase3_titration_endpoints() -> None:
    """MaxiBloom / Orchid Food / Resinator endpoints recompute from their
    recorded calculations."""
    try:
        import analyze_product_bounds as bounds_tool
    except ImportError:  # a private analysis script that is not in the public repo
        print("  skipped: analyze_product_bounds.py is not in this repository")
        return
    mm = {"N": 14.007, "P": 30.974, "K": 39.098, "Ca": 40.078,
          "Mg": 24.305, "S": 32.06}
    label = ASSAYS["MaxiBloom"]["label"]
    found = []
    for sample in ASSAYS["MaxiBloom"]["samples"]:
        v = sample["values"]
        p = v["P2O5"] * P2O5_TO_P / mm["P"]
        cations = (v["K2O"] * K2O_TO_K / mm["K"] + 2 * v["Ca"] / mm["Ca"]
                   + 2 * v["Mg"] / mm["Mg"])
        n, n_label = v["N"] / mm["N"], label["N"] / mm["N"]
        for nh4 in (0.1 * n, 0.1 * n_label):   # label share / excess as NO3
            z = (cations + nh4 - (n - nh4) - 2 * v["S"] / mm["S"]) / p
            found.append(3 - z)
    maxi = Formulation.load(data_dir()).by_name["MaxiBloom"]
    band = maxi.proton_band["species"]["phosphate"]["reference_bound_protons"]
    assert abs(band["low"] - min(found)) < 1e-6
    assert abs(band["high"] - max(found)) < 1e-6
    assert close(maxi.composition_low["S"], 0.046167455)

    orchid = RECORDS["Orchid Food"]
    phosphate = next(s for s in orchid["chemistry"]["blend_titration"]["species"]
                     if s["name"] == "phosphate")
    band = Formulation.load(data_dir()).by_name["Orchid Food"].proton_band[
        "species"]["phosphate"]["reference_bound_protons"]
    assert close(band["low"], phosphate["proton_series"]["reference_bound_protons"])
    assert close(band["high"] - band["low"],
                 2 * orchid["composition"]["Fe"] / 55.845
                 / phosphate["moles_per_g"])

    resinator = Formulation.load(data_dir()).by_name["Resinator"]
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
    # Paired (the user, 2026-10-12): the ends are the values at composition
    # low / high, not the min/max over all three.
    phosphate_band = resinator.proton_band["species"]["phosphate"]
    band = phosphate_band["reference_bound_protons"]
    assert phosphate_band["paired"] is True
    assert abs(band["low"] - protons[0]) < 1e-9
    assert abs(band["high"] - protons[2]) < 1e-9


def test_fena_eddha_stock_switch() -> None:
    for recipe in SAVED_RECIPES:
        formulation = Formulation.load(
            data_dir(), overrides=resolve_chain(data_dir(), recipe))
        product = formulation.by_name["FeNa-EDDHA"]
        assert product.stock_parameter == "Stock_FeNa_EDDHA"
        assert not formulation.is_stock(product, formulation.parameters())
        assert not product.is_stock
    stock = {"stock": {"weighing_rel": 0.005, "volume_rel": 0.01,
                       "evaporation": {"low": 0.01, "high": 0.03}}}
    formulation = Formulation.load(data_dir(), product_patch={
        "FeNa-EDDHA": {"composition_evidence": stock}})
    product = formulation.by_name["FeNa-EDDHA"]
    # Powder: the stock layer is skipped, leaving a zero-width range.
    assert not product.is_stock and product.purity == 1.0
    assert product.composition_low == product.composition
    formulation.parameter_set.pin("Stock_FeNa_EDDHA", True)
    formulation._apply_settings_from_parameters()
    assert formulation.by_name["FeNa-EDDHA"] is product and product.is_stock
    assert close(product.purity, 1.02)
    assert product.composition_low["Fe"] < product.composition["Fe"] \
        < product.composition_high["Fe"]
    formulation.parameter_set.pin("Stock_FeNa_EDDHA", False)
    formulation._apply_settings_from_parameters()
    assert not product.is_stock and product.purity == 1.0
    assert product.composition_high == product.composition


def main() -> None:
    for test in (test_maxibloom_central_and_assays,
                 test_blend_species_scale_with_anchor,
                 test_prior_blend_with_urea_and_clamps,
                 test_formula_effective_purity,
                 test_zero_width_evidence_collapses,
                 test_validation,
                 test_no_evidence_is_unchanged,
                 test_fena_eddha_stock_switch,
                 test_phase3_population,
                 test_phase3_titration_endpoints):
        test()
        print(f"{test.__name__}: ok")
    print("issue #198 evidence derivation: ok")


if __name__ == "__main__":
    main()
