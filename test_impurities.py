"""Issue #216: impurity metals (`fertz/impurities.py`, the Zn/Mo band fold, the Nutrients "Trace contaminants" section).

.venv/bin/python test_impurities.py      # model checks (no solve)
python3 test_impurities.py               # also the headless GUI check (needs PySide6)
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path

import numpy as np

from fertz.paths import data_dir
from fertz import impurities
from fertz.model import Formulation
from fertz.recipes import chains

DATA = data_dir()
REPORT = str(Path(__file__).parent / "tests/fixtures/delivered-metals-2026-11-21.md")


def records():
    out = {}
    for path in sorted(glob.glob(f"{DATA}/products/*.json")):
        if path.endswith("_order.json"):
            continue
        raw = json.load(open(path))
        out[raw["name"]] = raw
    return out


def valid_record(**changes):
    record = {"name": "T", "kind": "product", "composition": {"K": 0.1},
              "impurities": {"metals": {m: {"status": "no_data"} for m in impurities.PANEL}}}
    record["impurities"].update(changes)
    return record


def raises(record, text):
    try:
        impurities.parse("T", record)
    except ValueError as error:
        assert "T" in str(error) and text in str(error), (text, str(error))
        return
    raise AssertionError(f"no ValueError for {text!r}")


def parse_rules():
    raws = records()
    shipped = 0
    for name, raw in raws.items():
        record = impurities.parse(name, raw)
        if record is not None:
            shipped += 1
            assert set(record.metals) == set(impurities.PANEL), name
    assert shipped == 21, shipped
    assert impurities.parse("T", {"name": "T"}) is None

    raises(valid_record(extra=1), "unknown key")
    raises(valid_record(metals={"Zn": {"status": "no_data"}}), "misses panel")
    metals = {m: {"status": "no_data"} for m in impurities.PANEL}
    raises(valid_record(metals={**metals, "Cr": {"status": "no_data"}}), "outside the panel")
    raises(valid_record(metals={**metals, "Zn": {"low": 2.0, "high": 1.0}}), "low > high")
    raises(valid_record(metals={**metals, "Zn": {"low": -1.0, "high": 1.0}}), "negative")
    raises(valid_record(metals={**metals, "Zn": {"low": 0.0, "high": 1.0, "status": "no_data"}}),
           "numbers and a status")
    raises(valid_record(metals={**metals, "Zn": {"status": "bogus"}}), "status")
    raises(valid_record(metals={**metals, "Zn": {"low": 1.0, "bogus": 2}}), "unknown key")
    raises(valid_record(analog=True), "analog_term")
    # numbers on a water; in_composition on a non-water or an absent element
    water = valid_record(metals={**metals, "Zn": {"low": 0.0, "high": 1.0}})
    water["kind"] = "water"
    raises(water, "water")
    raises(valid_record(metals={**metals, "Zn": {"status": "in_composition"}}), "waters only")
    water = valid_record(metals={**metals, "Zn": {"status": "in_composition"}})
    water["kind"] = "water"
    raises(water, "lacks")
    print("parse: every shipped block accepted, each invalid case rejected: ok")


def data_rules():
    raws = records()
    for name, raw in raws.items():
        record = impurities.parse(name, raw)
        if record is None or raw["kind"] == "water":
            continue
        label = raw["composition"]
        content = (raw.get("composition_evidence") or {}).get("content") or {}
        for element in impurities.BAND_ELEMENTS:
            entry = record.metals[element]
            if not entry.has_numbers or not label.get(element):
                continue
            if record.analog:
                # labelled analog: display only, never enters a band
                assert element not in impurities.band_high(record, label), (name, element)
                continue
            found = [a["values"][element] for a in content.get("assays", [])
                     if element in a["values"]
                     and "registrant-metals-extract.csv" in a["source"]]
            assert len(found) == 1, (name, element)
            assert math.isclose(found[0], entry.high * 1e-6, rel_tol=1e-9), (name, element)
            assert entry.low == entry.high and not entry.limit, (name, element)
            assert content["basis"] == "assay", name
    # the four blends and the unlabelled list
    formulation = Formulation.load(DATA)
    band = {p.name: p.impurity_band_high for p in formulation.products if p.impurity_band_high}
    assert set(band) == {
        "Agsil 16H", "Ca Prills", "Mg Prills", "Resinator", "MaxiBloom", "KNO3", "FeNa-EDDHA",
        "CuSO4.5H2O.Na4EDTA", "MnSO4.H2O.Na4EDTA", "ZnSO4.7H2O.Na4EDTA", "(NH4)6Mo7O24.4H2O",
        "Na2B4O7.10H2O", "H2SO4 (60.3%)", "H2SO4 (93.2%)", "H3PO4"}, sorted(band)
    assert set(band["MaxiBloom"]) == {"Zn"}              # Mo is labelled: an assay instead
    assert set(band["ZnSO4.7H2O.Na4EDTA"]) == {"Mo"}     # Zn is the label
    assert set(band["(NH4)6Mo7O24.4H2O"]) == {"Zn"}      # Mo is the label
    for water in ("Tap H2O", "RO H2O", "RO H2O (Inferred)"):
        assert not any(p.impurity_band_high for p in formulation.products if p.name == water)
    print("data rule: assays match, analog-only labelled entries add nothing to a band: ok")


def hand_fold(formulation, result):
    """Zn/Mo high-end ppm the fold adds at this evaluation, summed from each
    dosed product's own mg/kg figure, independent of the model's code path."""
    litres = formulation.settings.final_litres
    added = {"Zn": 0.0, "Mo": 0.0}
    for p in formulation.products:
        dose = result.doses.get(p.name) or 0.0
        if not dose or not p.impurity_band_high:
            continue
        # The ppm path multiplies the pre-purity quantity (dose x purity), so
        # a figure "as dosed" is divided by purity at the fold (Agsil 0.975).
        if p.kind == "acid":
            mass_mg = dose * p.acid_stock["density"]["g_ml"] * 1000.0
        elif p.unit == "mL":
            mass_mg = dose * (p.density_g_ml or 1.0) * 1000.0
        else:
            mass_mg = dose
        for element, fraction in p.impurity_band_high.items():
            added[element] += mass_mg * fraction / litres
    return added


def evaluated(recipe, clear=False, pins=None):
    f = Formulation.load(DATA, overrides=chains(DATA)[recipe])
    for name, value in (pins or {}).items():
        f.parameter_set.pin(name, value)
    if clear:
        for p in f.products:
            p.impurity_band_high = {}
    return f, f.evaluate(f.initial_vector(), breakdown=True)


def band_fold():
    f, new = evaluated("SUCCZ-60-ACID")
    _, old = evaluated("SUCCZ-60-ACID", clear=True)
    added = hand_fold(f, new)
    # rel_tol 1e-5: the hand sum uses each recorded dose, which the dispensing
    # rounding (#115) moves by up to ~3e-7 relative from the unrounded dose the
    # ppm path multiplies.
    for element in ("Zn", "Mo"):
        assert math.isclose(new.ppm_high[element] - old.ppm_high[element], added[element],
                            rel_tol=1e-5, abs_tol=1e-15), (element, new.ppm_high[element], old.ppm_high[element], added)
        assert new.ppm[element] == old.ppm[element]               # central unchanged
        assert new.ppm_low[element] == old.ppm_low[element]       # low unchanged
    assert added["Zn"] > 0 and added["Mo"] > 0
    # H3PO4's analog Zn share, hand-computed from dose, density and final_litres
    h3po4 = next(p for p in f.products if p.name == "H3PO4")
    dose = new.doses["H3PO4"]
    zn_high = 5.0e-6 * 76.0 / 85.0      # 85 % analog scaled to 76 % (#217, the user, 2026-12-03)
    share = dose * 1.585 * 1000.0 * zn_high / f.settings.final_litres
    assert math.isclose(new.contributions_high["H3PO4"]["Zn"], share, rel_tol=1e-9), share
    assert new.contributions["H3PO4"]["Zn"] == 0.0 and new.contributions_low["H3PO4"]["Zn"] == 0.0
    assert math.isclose(h3po4.impurity_band_high["Zn"], zn_high, rel_tol=1e-9)
    # scalar and batch paths agree on every recipe, at the vector and a perturbed copy
    for recipe in chains(DATA):
        f = Formulation.load(DATA, overrides=chains(DATA)[recipe])
        v = np.array(f.initial_vector(), dtype=float)
        vectors = np.stack([v, v * 1.07, v * 0.93])
        batch = f.evaluate_batch(vectors)
        for i, vec in enumerate(vectors):
            scalar = f.evaluate(list(vec))
            for element in ("Zn", "Mo"):
                for table in ("ppm", "ppm_low", "ppm_high"):
                    a = getattr(scalar, table)[element]
                    b = float(getattr(batch, table)[element][i])
                    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15), (recipe, table, element, a, b)
    print("band fold: SUCCZ-60-ACID high = old + hand-summed shares; central and low unchanged; scalar = batch: ok")


def blends():
    # MaxiBloom (LEAFY-100): Zn high rises by dose x 33.3 mg/kg. Its share is
    # pinned to the pre-#220 saved value: the #220 re-solve stopped dosing it.
    maxibloom = {"P_MaxiBloom": 0.09414374054079402}
    f, new = evaluated("LEAFY-100", pins=maxibloom)
    _, old = evaluated("LEAFY-100", clear=True, pins=maxibloom)
    dose = new.doses["MaxiBloom"]
    assert dose > 0, dose
    share = dose * 33.3e-6 / f.settings.final_litres
    contribution = new.contributions_high["MaxiBloom"]["Zn"] - old.contributions_high["MaxiBloom"]["Zn"]
    assert math.isclose(contribution, share, rel_tol=1e-5), (contribution, share)
    assert new.contributions["MaxiBloom"]["Zn"] == 0.0
    # FloraNova Bloom Mo low falls to label x 17.8/30 (#198 stretch)
    f = Formulation.load(DATA, overrides=chains(DATA)["LEAFY-100-ACID"])
    bloom = next(p for p in f.products if p.name == "FloraNova Bloom")
    assert math.isclose(bloom.composition_low["Mo"], bloom.label_composition["Mo"] * 17.8 / 30.0,
                        rel_tol=1e-9), bloom.composition_low["Mo"]
    assert bloom.composition["Mo"] == bloom.label_composition["Mo"] * bloom.composition["Mo"] / bloom.label_composition["Mo"]
    assert bloom.label_composition["Mo"] == 3e-5
    print("blends: MaxiBloom Zn high + dose x 33.3 mg/kg; FloraNova Bloom Mo low = label x 17.8/30: ok")


_NUMBER = r"\d+(?:\.\d+)?(?:e[+-]\d+)?"


def report_tables():
    """{recipe: {product: {metal: (low, high)}}} from the #213 delivered report."""
    tables, recipe = {}, None
    for line in open(REPORT):
        if line.startswith("### "):
            recipe = line[4:].split(" (")[0]
            tables[recipe] = {}
            continue
        match = re.match(r"^  (.+?)\s{2,}(%s) mg/L\s+(exact|analog\(\d+\))\s+(.*)$" % _NUMBER, line)
        if not match or recipe is None:
            continue
        name, rest = match.group(1), match.group(4)
        row = {}
        for metal, limit, first, second in re.findall(
                r"(Ni|Co|Cd|Pb|As|Hg|Se) (<?)(%s)(?:-(%s))?" % (_NUMBER, _NUMBER), rest):
            if second:
                row[metal] = (float(first), float(second))
            else:
                row[metal] = (0.0 if limit else float(first), float(first))
        tables[recipe][name] = (float(match.group(2)), row)
    return tables


def delivered_report():
    """`delivered` reproduces #213's totals for all six recipes at the report's own doses (each
    product's mg/L as the report lists it, so a re-solve cannot move the check; #220 step 4),
    within the report's 2-3 significant figures (tolerance 2 % + 0.006 ug/L). Differences from that file, by design:
    Co of FloraNova Bloom and Foliage Pro is skipped (labelled, in the nutrient table); borax is
    Granubor only (a negligible change); Ca Prills' low end is the Yara UK 2020 value, where the
    report counted a '<' limit as 0 and WSDA's Pb 18 as the low end (Pb low 0.11, not 18);
    acid doses carry the stock's density (the report used 1 g/mL, so H2SO4 x 1.50171 and
    H3PO4 x 1.685 are larger); H3PO4 takes the four 85 % registrants only (the user, 2026-11-22),
    so its rows are rebuilt from the record's block.
    The old report's per-product rows stand in for the mg/kg inputs, so the check rebuilds the
    expected totals from them, replacing only those four things."""
    tables = report_tables()
    assert len(tables) == 6, list(tables)
    yara = impurities_yara()
    h3po4 = json.load(open(f"{DATA}/products/h3po4.json"))["impurities"]["metals"]
    for recipe, chain in chains(DATA).items():
        f = Formulation.load(DATA, overrides=chain)
        litres = f.settings.final_litres
        # Invert the report's own conversion (doses.py): a liquid's mg is
        # mL x (density_g_ml or 1) x 1000, so an acid there took 1 g/mL.
        by_name = {p.name: p for p in f.products}
        doses = {name: mg_per_l * litres / ((by_name[name].density_g_ml or 1.0) * 1000.0
                                            if by_name[name].is_liquid else 1.0)
                 for name, (mg_per_l, _) in tables[recipe].items()}
        report = impurities.delivered(f.products, doses, litres)
        label = {p.name: p.label_composition for p in f.products}
        scale = {p.name: p.acid_stock["density"]["g_ml"] for p in f.products
                 if p.kind == "acid" and p.acid_stock}
        for metal in ("Ni", "Co", "Cd", "Pb", "As", "Hg", "Se"):
            low = high = 0.0
            for name, (mg_per_l, row) in tables[recipe].items():
                if label.get(name, {}).get(metal):
                    continue
                lo, hi = row[metal]
                if name == "Ca Prills":
                    lo = yara[metal] * mg_per_l / 1000.0
                    hi = max(hi, lo)
                if name == "H3PO4":
                    lo = h3po4[metal]["low"] * mg_per_l / 1000.0
                    hi = h3po4[metal]["high"] * mg_per_l / 1000.0
                k = scale.get(name, 1.0)
                low += lo * k
                high += hi * k
            got = report.metals[metal]
            assert math.isclose(got.low, low, rel_tol=0.02, abs_tol=0.006), (recipe, metal, "low", got.low, low)
            assert math.isclose(got.high, high, rel_tol=0.02, abs_tol=0.006), (recipe, metal, "high", got.high, high)
        assert not report.metals["Al"].has_data
        assert report.metals["Al"].gaps
    print("delivered: reproduces #213's totals at the report's own doses, six recipes (listed differences only): ok")


def impurities_yara():
    ca = records()["Ca Prills"]["impurities"]["metals"]
    return {metal: ca[metal]["low"] for metal in ("Ni", "Co", "Cd", "Pb", "As", "Hg", "Se")}


def describe_text():
    f = Formulation.load(DATA)
    p = next(p for p in f.products if p.name == "KNO3")
    text = impurities.describe(p)
    assert "ANALOG (6 registrant(s), Potassium Nitrate)" in text and "Al: no data" in text, text
    assert "registrant-metals-extract.csv" in text
    zn = next(p for p in f.products if p.name == "ZnSO4.7H2O.Na4EDTA")
    assert "Gap: Na4EDTA" in impurities.describe(zn)
    print("describe: tooltip text names source, analog n and term, gaps: ok")


def caps_rules():
    caps = json.load(open(f"{DATA}/trace_caps.json"))
    parsed = impurities.parse_caps(caps)
    assert parsed.amber_fraction == 0.5
    expected = {"As": 100, "Cd": 10, "Co": 50, "Ni": 200, "Pb": 5000, "Se": 20, "Al": 5000, "Hg": 2}
    for metal, cap in expected.items():
        assert parsed.get(metal).ug_l == cap, metal
    assert parsed.get("Hg").drinking_water and not parsed.get("Cd").drinking_water
    assert parsed.get("Cd").basis == "FAO 29 Table 21" and parsed.get("Cd").source.startswith("https://")
    assert parsed.get("Zn").ug_l is None and parsed.get("Mo").ug_l is None
    assert impurities.parse_caps(None).get("Cd").ug_l is None
    for change, text in ((lambda c: c.update(amber_fraction=0), "amber_fraction"),
                         (lambda c: c["metals"].pop("Al"), "exactly the panel"),
                         (lambda c: c["metals"]["Cd"].update(cap_ug_l=-1), "positive"),
                         (lambda c: c["metals"]["Cd"].update(source=None), "basis and source"),
                         (lambda c: c["metals"]["Cd"].update(cap_ugl=10), "unknown key"),
                         (lambda c: c["metals"].update(Cd=10), "must be an object")):
        bad = deepcopy(caps)
        change(bad)
        try:
            impurities.parse_caps(bad)
        except ValueError as error:
            assert text in str(error), (text, str(error))
        else:
            raise AssertionError(f"no ValueError for {text!r}")
    # the boundary: amber at exactly the fraction of the cap
    cap = impurities.Cap(ug_l=10.0, basis="FAO 29 Table 21", source="x")
    for high, amber in ((4.99, False), (5.0, True), (9.0, True)):
        item = impurities.MetalReport("Cd", high=high, cap=cap, amber_fraction=0.5,
                                      contributions=[impurities.Contribution("P", 0, high, False, None)])
        assert item.amber is amber, high
    assert not impurities.MetalReport("Cd", cap=cap).amber            # no data
    assert not impurities.MetalReport("Zn", high=99.0, contributions=[1]).amber   # no cap
    print("caps: file parses, validation errors, amber boundary at 50 % of the cap: ok")


def cobalt_total():
    """Co is no longer a target and its Trace row totals every source (#218)."""
    f0 = Formulation.load(DATA)
    assert "Co" not in f0.targets and "Co" in f0.nutrients
    assert not [k for k in f0.parameter_set.resolve({}) if k.startswith("Co_")]
    for recipe, chain in chains(DATA).items():
        f = Formulation.load(DATA, overrides=chain)
        r = f.evaluate(f.initial_vector(), breakdown=True)
        litres = f.settings.final_litres
        old = impurities.delivered(f.products, r.doses, litres).metals["Co"]
        new = impurities.delivered(f.products, r.doses, litres, result=r, caps=f.trace_caps)
        got = new.metals["Co"]
        # model total (labelled products + waters, ppm -> ug/L) plus today's unlabelled impurity Co
        assert math.isclose(got.low, old.low + r.ppm_low["Co"] * 1000, rel_tol=1e-9, abs_tol=1e-12), recipe
        assert math.isclose(got.high, old.high + r.ppm_high["Co"] * 1000, rel_tol=1e-9, abs_tol=1e-12), recipe
        assert got.has_data and any(c.kind == "water" for c in got.contributions), recipe
        for metal in impurities.PANEL:                       # every other metal is unchanged
            if metal != "Co":
                other = impurities.delivered(f.products, r.doses, litres).metals[metal]
                assert (new.metals[metal].low, new.metals[metal].high) == (other.low, other.high)
        assert not any(m.amber for m in new.metals.values()), (recipe, [m.metal for m in new.metals.values() if m.amber])
        if recipe == "LEAFY-100-ACID":
            rise = got.high - old.high
            assert math.isclose(rise, 6.4 + 0.2, rel_tol=0.01), rise     # FloraNova Bloom's label plus RO water
            names = {c.product: c.kind for c in got.contributions}
            assert names["FloraNova Bloom"] == "label" and names["RO H2O (Inferred)"] == "water"
    # a water whose entry is non-detect with no limit lists as a gap, only while that water is in the mix
    f = Formulation.load(DATA)
    from types import SimpleNamespace
    def mix(water, low, high):
        return SimpleNamespace(ppm_low={"Co": low}, ppm_high={"Co": high}, doses={water: 1.0},
                               contributions_low={water: {"Co": low}},
                               contributions_high={water: {"Co": high}})
    gaps = impurities.delivered(f.products, {}, 1.0, result=mix("Tap H2O", 0.0005, 0.0015)).metals["As"].gaps
    assert any(g.startswith("Tap H2O: non-detect") for g in gaps), gaps
    assert not impurities.delivered(f.products, {}, 1.0, result=mix("RO H2O", 0.0001, 0.0001)).metals["As"].gaps
    assert not impurities.delivered(f.products, {}, 1.0).metals["As"].gaps
    # a dosed water lists its gaps even when its analysis is all zero (activity is the dose)
    zero = mix("Tap H2O", 0.0, 0.0)
    assert impurities.delivered(f.products, {}, 1.0, result=zero).metals["As"].gaps
    # a Result with no breakdown (live-solve tick) keeps the model's Co total, lumped
    f = Formulation.load(DATA, overrides=chains(DATA)["LEAFY-100-ACID"])
    full = f.evaluate(f.initial_vector(), breakdown=True)
    bare = f.evaluate(f.initial_vector(), breakdown=False)
    assert bare.contributions_low is None
    litres = f.settings.final_litres
    a = impurities.delivered(f.products, full.doses, litres, result=full).metals["Co"]
    b = impurities.delivered(f.products, bare.doses, litres, result=bare).metals["Co"]
    assert math.isclose(a.high, b.high, rel_tol=1e-12) and math.isclose(a.low, b.low, rel_tol=1e-12, abs_tol=1e-15)
    assert any(c.product == impurities.MODELLED_CO_TOTAL for c in b.contributions)
    print("cobalt: Co row totals labelled + water + impurity Co, others unchanged, no amber on six recipes, "
          "water non-detect gap: ok")


def gui():
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("headless GUI check skipped: PySide6 not importable (run with system python3)")
        return
    from fertz_gui.panels import nutrients
    from fertz_gui.session import Session

    QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(chains(DATA)["SUCCZ-60-ACID"]))
    rows = nutrients.trace_rows(session)
    assert [r.metal for r in rows] == list(impurities.PANEL), [r.metal for r in rows]
    by = {r.metal: r for r in rows}
    assert by["Al"].low_text == "no data" and by["Al"].high_text == "no data"
    assert by["Pb"].analog and by["Pb"].high > 0           # analog products feed it
    assert not any(r.amber for r in rows)                  # none at 50 % of its cap (#218)
    assert by["Pb"].cap == 5000 and 0 < by["Pb"].cap_percent < 0.5
    assert by["Zn"].cap is None and by["Zn"].cap_percent is None and by["Al"].cap_percent is None
    assert "drinking-water limit, not a plant limit" in by["Hg"].cap_tooltip
    assert "FAO 29 Table 21" in by["Cd"].cap_tooltip and "50%" in by["Cd"].cap_tooltip
    assert "no cap shown" in by["Zn"].cap_tooltip and "Nutrients table" in by["Zn"].cap_tooltip
    co = by["Co"]
    assert "FloraNova" not in co.high_tooltip or "label, nutrient table" in co.high_tooltip
    assert "RO H2O" in co.high_tooltip and "[water]" in co.high_tooltip and "not a target" in co.high_tooltip
    assert "KNO3" in by["Pb"].high_tooltip and "analog" in by["Pb"].high_tooltip
    assert by["Zn"].high_tooltip.count("nutrient band highs") == 1
    from fertz_gui.columns import columns_for
    from fertz_gui.panels import doses
    name = next(c for c in columns_for("doses") if c.key == "name")
    kno3 = next(r for r in doses.build_rows(session) if r.product.name == "KNO3")
    assert "registrant-metals-extract.csv" in name.tooltip(kno3), name.tooltip(kno3)
    # amber is the cap signal: no row today; the analog marker is its own column
    cols = {c.key: c for c in columns_for("trace_contaminants")}
    high = cols["high"]
    assert high.tone(by["Pb"]) == "output" and high.tone(by["Al"]) == "output"
    assert cols["analog"].get(by["Pb"]) == "analog" and cols["analog"].get(by["Al"]) == ""
    assert cols["pct_cap"].get(by["Zn"]) is None
    # a cap low enough that Pb's High end passes 50 % turns the cell amber (fixture)
    session.formulation.trace_caps = impurities.parse_caps(_amber_caps(by["Pb"].high))
    from fertz_gui import rows as _rows
    _rows._TRACE_CACHE[0] = None
    amber_rows = {r.metal: r for r in nutrients.trace_rows(session)}
    assert amber_rows["Pb"].amber and high.tone(amber_rows["Pb"]) == "overridden"
    assert not amber_rows["Cd"].amber and high.tone(amber_rows["Cd"]) == "output"
    # Co leaves the Nutrients table and its targets are gone
    assert "Co" not in [r.nutrient for r in nutrients.build_rows(session)]
    assert "Co" not in session.formulation.targets
    # the section renders 10 rows through the real panel
    widget = nutrients.build(session)
    assert widget.trace_model.rowCount() == len(impurities.PANEL), widget.trace_model.rowCount()
    # Ingredients High row matches each fold: an acid shows the bare figure
    # (stock-mass fold, no purity), a dosed product the figure over purity.
    from fertz_gui.rows import CompositionRangeRow
    products = {p.name: p for p in session.formulation.products}
    for name, divisor in (("H3PO4", 1.0), ("Agsil 16H", products["Agsil 16H"].purity)):
        product = products[name]
        row = CompositionRangeRow(session=session, product=product, endpoint="high",
                                  panel="ingredients")
        expected = product.impurity_band_high["Zn"] / divisor
        assert math.isclose(row.composition("Zn"), expected, rel_tol=1e-12), (name, row.composition("Zn"))
    print("GUI: Trace contaminants rows, Al 'no data', cap amber, analog column, Co out of the Nutrients table, Doses tooltip names the source, "
          "Ingredients High row per fold: ok")


def _amber_caps(high):
    caps = json.load(open(f"{DATA}/trace_caps.json"))
    caps["metals"]["Pb"]["cap_ug_l"] = high * 1.5          # High is 2/3 of the cap
    return caps


def main():
    parse_rules()
    data_rules()
    band_fold()
    blends()
    delivered_report()
    describe_text()
    caps_rules()
    cobalt_total()
    gui()


if __name__ == "__main__":
    main()
