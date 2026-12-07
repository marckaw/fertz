"""Issue #134 EDTA chelation diagnostic. Run: python3 test_chelation.py

No network and no live solve: stoichiometry on hand-built tables and on one
fixed LEAFY-100 evaluation, the equilibrium against PHREEQC fixtures
(tests/fixtures/issue134-edta-phreeqc.json, regenerate with
phreeqc-pipeline/generate_issue134_edta_fixture.py), and the settings.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from fertz.paths import data_dir
from fertz import Formulation, chelation
from fertz.parameters import ParameterSet
from fertz.recipes import resolve_chain

ROOT = Path(__file__).parent
FIXTURE = json.loads(
    (ROOT / "tests/fixtures/issue134-edta-phreeqc.json").read_text())
MW = 452.23
SETTINGS = {"pH": 6.0, "Na4EDTA_Molar_Mass": MW, "EDTA_Chelated_Target": 0.9,
            "Root_Zone_pH": 6.5}


def product(name, anchor=None, label=None, edta=None, chelates=None):
    return SimpleNamespace(
        name=name, anchor={"nutrient": anchor} if anchor else None,
        label_composition=label or {}, edta_mg_per_salt_mg=edta,
        chelates=chelates or {})


def fake_result(avg, ca_ppm=40.0, mg_ppm=12.0, parameters=None, low=None,
                high=None):
    return SimpleNamespace(
        parameters=dict(SETTINGS if parameters is None else parameters),
        contributions=avg, contributions_low=low or avg,
        contributions_high=high or avg,
        ppm={"Ca": ca_ppm, "Mg": mg_ppm}, ionic_strength=0.01)


def mol(ppm, metal):
    return ppm / chelation.ATOMIC_MASS[metal] / 1000.0


class Stoichiometry(unittest.TestCase):
    def setUp(self):
        self.products = [
            product("MnStock", "Mn", {"Mn": 0.3251}, 2.675601),
            product("CuStock", "Cu", {"Cu": 0.2545}, 2.833362),
            product("Blend", chelates={
                "Fe": {"agent": "DTPA", "ligand_per_metal": 1.0},
                "Cu": {"agent": "EDTA", "ligand_per_metal": 1.0},
                "Mn": {"agent": "EDTA", "ligand_per_metal": 1.0}}),
            product("EDDHA", chelates={
                "Fe": {"agent": "EDDHA", "ligand_per_metal": 1.0}}),
            product("Salt"),
            product("Water"),
        ]
        self.avg = {
            "MnStock": {"Mn": 0.50},
            "CuStock": {"Cu": 0.10},
            "Blend": {"Fe": 0.20, "Cu": 0.05, "Mn": 0.04, "Zn": 0.03},
            "EDDHA": {"Fe": 0.30},
            "Salt": {"Zn": 0.06, "Co": 0.01},
            "Water": {"Fe": 0.02, "Mn": 0.01, "Zn": 0.005},
        }
        self.report = chelation.analyze(fake_result(self.avg), self.products)

    def test_demand_counts_unchelated_metal_only(self):
        sources = self.report.demand_sources["avg"]
        # DTPA and EDDHA Fe and EDTA-labelled Cu/Mn are not demand.
        self.assertEqual(sources["Fe"], {"Water": mol(0.02, "Fe")})
        self.assertEqual(sources["Cu"], {"CuStock": mol(0.10, "Cu")})
        self.assertEqual(sources["Mn"], {"MnStock": mol(0.50, "Mn"),
                                         "Water": mol(0.01, "Mn")})
        self.assertEqual(sources["Zn"], {"Blend": mol(0.03, "Zn"),
                                         "Salt": mol(0.06, "Zn"),
                                         "Water": mol(0.005, "Zn")})
        self.assertEqual(sources["Co"], {"Salt": mol(0.01, "Co")})
        expected = (mol(0.02, "Fe") + mol(0.10, "Cu") + mol(0.50, "Mn")
                    + mol(0.01, "Mn") + mol(0.03 + 0.06 + 0.005, "Zn")
                    + mol(0.01, "Co"))
        self.assertAlmostEqual(self.report.demand("avg"), expected, places=15)

    def test_supply_from_stock_salt_equivalent(self):
        mn_salt = 0.50 / 0.3251
        cu_salt = 0.10 / 0.2545
        expected_mol = (mn_salt * 2.675601 + cu_salt * 2.833362) / MW / 1000
        self.assertAlmostEqual(self.report.supply("avg"), expected_mol,
                               places=15)
        # The Cu vial holds 2.833362 mg EDTA per mg salt: 1.56 per Cu.
        cu = self.report.supply_sources["avg"]["CuStock"]
        self.assertAlmostEqual(cu / mol(0.10, "Cu"), 1.5645, places=3)

    def test_net_and_excess(self):
        demand, supply = self.report.demand("avg"), self.report.supply("avg")
        self.assertAlmostEqual(self.report.net("avg"),
                               max(0.0, demand - supply), places=15)
        self.assertAlmostEqual(self.report.excess("avg"),
                               max(0.0, supply - demand), places=15)
        self.assertTrue(self.report.net("avg") == 0.0
                        or self.report.excess("avg") == 0.0)
        # An unmet demand: no stock dosed.
        bare = chelation.analyze(
            fake_result({"Salt": {"Zn": 0.06}}), self.products)
        self.assertEqual(bare.supply("avg"), 0.0)
        self.assertAlmostEqual(bare.net("avg"), mol(0.06, "Zn"), places=15)
        self.assertEqual(bare.excess("avg"), 0.0)

    def test_equilibrium_inputs(self):
        report = self.report
        # DTPA/EDDHA Fe out of the totals; the Water Fe stays.
        self.assertAlmostEqual(report.totals["Fe"], mol(0.02, "Fe"))
        # EDTA-labelled Cu and Mn count in the totals and bring 1:1 EDTA.
        self.assertAlmostEqual(report.totals["Cu"],
                               mol(0.10 + 0.05, "Cu"))
        self.assertAlmostEqual(report.blend_edta,
                               mol(0.05, "Cu") + mol(0.04, "Mn"), places=15)
        self.assertAlmostEqual(report.edta_total,
                               report.stock_edta + report.blend_edta,
                               places=15)
        self.assertAlmostEqual(report.totals["Ca"], mol(40.0, "Ca"))

    def test_jar_molar_mass_scales_supply_and_ppm(self):
        lighter = dict(SETTINGS, Na4EDTA_Molar_Mass=380.17)
        other = chelation.analyze(
            fake_result(self.avg, parameters=lighter), self.products)
        self.assertAlmostEqual(other.supply("avg") / self.report.supply("avg"),
                               MW / 380.17, places=12)
        # A stock's mass of EDTA is fixed by the vial, so supply ppm is not.
        self.assertAlmostEqual(
            other.ppm_na4edta(other.supply("avg")),
            self.report.ppm_na4edta(self.report.supply("avg")), places=9)
        # Demand is moles, so its ppm Na4EDTA scales with the molar mass.
        self.assertAlmostEqual(
            other.ppm_na4edta(other.demand("avg"))
            / self.report.ppm_na4edta(self.report.demand("avg")),
            380.17 / MW, places=12)

    def test_unit_conversion(self):
        one_umol = 1e-6
        self.assertAlmostEqual(self.report.ppm_na4edta(one_umol), MW * 1e-3,
                               places=12)

    def test_missing_contributions(self):
        result = fake_result(self.avg)
        result.contributions = None
        with self.assertRaises(ValueError):
            chelation.analyze(result, self.products)


class LeafyFixedVector(unittest.TestCase):
    """LEAFY-100 at its initial vector, which doses the Mn and Zn stocks."""

    @classmethod
    def setUpClass(cls):
        cls.f = Formulation.load(
            data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
        cls.result = cls.f.evaluate(cls.f.initial_vector(), breakdown=True)
        cls.report = chelation.analyze(cls.result, cls.f.products)

    def test_demand_is_the_metal_tables_over_atomic_mass(self):
        by_name = {p.name: p for p in self.f.products}
        expected = 0.0
        for name, nutrients in self.result.contributions.items():
            product = by_name.get(name)
            for metal in chelation.COUNTED_METALS:
                if product is None or metal in product.chelates:
                    continue
                expected += mol(nutrients.get(metal, 0.0), metal)
        self.assertAlmostEqual(self.report.demand("avg"), expected, places=15)

    def test_stock_supply_per_own_metal(self):
        # EDTA : metal of a dosed vial = edta_mg_per_salt_mg x atomic mass
        # / (jar molar mass x label metal fraction): 1:1 for the Mn vial,
        # 1.56:1 for Cu (#210).
        self.assertTrue(self.report.supply_sources["avg"])
        for name, supply in self.report.supply_sources["avg"].items():
            product = next(p for p in self.f.products if p.name == name)
            metal = product.anchor["nutrient"]
            own = self.report.demand_sources["avg"][metal][name]
            expected = (product.edta_mg_per_salt_mg
                        * chelation.ATOMIC_MASS[metal]
                        / (MW * product.label_composition[metal]))
            self.assertAlmostEqual(supply / own, expected, places=9)
            self.assertGreater(supply / own, 0.99)

    def test_bands_ordered(self):
        self.assertLessEqual(self.report.demand("low"),
                             self.report.demand("high"))

    def test_regression_numbers(self):
        # Pinned: LEAFY-100 initial vector, average water, ppm Na4EDTA.
        # Re-derived for the LEAFY-100 layer re-solved 2026-11-20 (plantz
        # #192 step 7): was 4.818 / 4.706. Again for the user's 2026-11-22
        # manual Mo/borax/Zn proportions (700e45b): was 6.912 / 6.853.
        # Again for the #220 step 4 re-solve (2026-11-23): was 7.000 / 6.941.
        self.assertAlmostEqual(
            self.report.ppm_na4edta(self.report.demand("avg")), 6.364,
            places=2)
        self.assertAlmostEqual(
            self.report.ppm_na4edta(self.report.supply("avg")), 6.306,
            places=2)
        self.assertEqual(self.report.ph_limit[0], "limit")


class Equilibrium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.totals = {m: mol(v, m)
                      for m, v in FIXTURE["metal_mg_per_l"].items()}
        cls.totals["Ca"] = FIXTURE["ca_mmol_per_l"] * 1e-3
        cls.totals["Mg"] = FIXTURE["mg_mmol_per_l"] * 1e-3
        cls.metals_mol = sum(cls.totals[m]
                             for m in FIXTURE["metal_mg_per_l"])

    def test_cases_match_phreeqc(self):
        points = FIXTURE["tolerance_points"]
        for case in FIXTURE["cases"]:
            eq = chelation.equilibrium(
                self.totals, self.metals_mol * case["edta_multiple"],
                case["pH"], case["ionic_strength"])
            for metal, share in case["chelated_fraction"].items():
                self.assertLessEqual(
                    abs(eq.chelated[metal] - share) * 100, points,
                    (case["edta_multiple"], case["pH"], metal))
            self.assertLessEqual(
                abs(eq.ca_mg_edta_fraction - case["ca_mg_edta_fraction"]) * 100,
                points)

    def test_fe_edta_scan_matches_phreeqc(self):
        points = FIXTURE["scan_tolerance_points"]
        for multiple, rows in FIXTURE["ph_scan"].items():
            for row in rows:
                eq = chelation.equilibrium(
                    self.totals, self.metals_mol * float(multiple), row["pH"],
                    row["ionic_strength"])
                self.assertLessEqual(
                    abs(eq.chelated["Fe"] - row["chelated_fraction"]["Fe"])
                    * 100, points, (multiple, row["pH"]))

    def test_ph_limit_matches_phreeqc(self):
        target = 0.9
        for multiple, rows in FIXTURE["ph_scan"].items():
            points = [(r["pH"], r["chelated_fraction"]["Fe"]) for r in rows]
            crossing = None
            for (p1, f1), (p2, f2) in zip(points, points[1:]):
                if f1 >= target > f2:
                    crossing = p1 + (f1 - target) / (f1 - f2) * (p2 - p1)
            self.assertIsNotNone(crossing)
            kind, limit = chelation.fe_edta_ph_limit(
                self.totals, self.metals_mol * float(multiple),
                rows[0]["ionic_strength"], target)
            self.assertEqual(kind, "limit")
            self.assertLessEqual(abs(limit - crossing),
                                 FIXTURE["ph_limit_tolerance"])

    def test_limit_ends(self):
        # EDTA well beyond Ca + Mg: Fe is still chelated at pH 8.
        self.assertEqual(chelation.fe_edta_ph_limit(
            self.totals, 1e-2, 0.01, 0.9)[0], "above")
        self.assertEqual(chelation.fe_edta_ph_limit(
            {"Ca": 1e-3}, 1e-5, 0.01, 0.9), ("none", None))
        # Almost no EDTA against a lot of Fe: not chelated even at pH 4.5.
        starved = dict(self.totals, Fe=1e-4)
        self.assertEqual(chelation.fe_edta_ph_limit(
            starved, 1e-6, 0.01, 0.9)[0], "below")

    def test_no_edta_no_chelation(self):
        eq = chelation.equilibrium(self.totals, 0.0, 6.0, 0.01)
        self.assertTrue(all(v == 0.0 for v in eq.chelated.values()))


class Settings(unittest.TestCase):
    def test_defaults_load_within_bounds(self):
        parameters = ParameterSet.load(data_dir()).resolve({})
        for name, (low, high) in chelation.SETTING_BOUNDS.items():
            self.assertTrue(low <= parameters[name] <= high, name)
        self.assertEqual(parameters["Na4EDTA_Molar_Mass"], 452.23)
        self.assertEqual(parameters["EDTA_Chelated_Target"], 0.9)
        self.assertEqual(parameters["Root_Zone_pH"], 6.5)

    def test_out_of_bounds_rejected(self):
        parameters = ParameterSet.load(data_dir())
        for name, value in (("Na4EDTA_Molar_Mass", 380.0),
                            ("Na4EDTA_Molar_Mass", 470.1),
                            ("EDTA_Chelated_Target", 0.49),
                            ("EDTA_Chelated_Target", 1.0),
                            ("Root_Zone_pH", 4.9), ("Root_Zone_pH", 7.6),
                            ("Root_Zone_pH", float("nan")),
                            ("Root_Zone_pH", True)):
            with self.assertRaises(ValueError, msg=(name, value)):
                parameters.pin(name, value)
        for name, (low, high) in chelation.SETTING_BOUNDS.items():
            parameters.pin(name, low)
            parameters.pin(name, high)

    def test_read_settings_rejects_missing_and_bad(self):
        with self.assertRaises(ValueError):
            chelation.read_settings({"pH": 6.0})
        with self.assertRaises(ValueError):
            chelation.read_settings(dict(SETTINGS, Root_Zone_pH=9))


class ChelateValidation(unittest.TestCase):
    def test_bad_entries_rejected_at_load(self):
        from fertz.model import _validated_chelates
        good = {"Fe": {"agent": "DTPA", "ligand_per_metal": 1.0}}
        self.assertEqual(_validated_chelates("p", good), good)
        self.assertEqual(_validated_chelates("p", None), {})
        for bad in ({"Fe": {"agent": "edta", "ligand_per_metal": 1.0}},
                    {"Fe": {"agent": "EDTA ", "ligand_per_metal": 1.0}},
                    {"Fe": {"agent": "EDTA"}},
                    {"Fe": {"agent": "EDTA", "ligand_per_metal": 0}},
                    {"Ca": {"agent": "EDTA", "ligand_per_metal": 1.0}},
                    ["Fe"]):
            with self.assertRaises(ValueError, msg=bad):
                _validated_chelates("p", bad)

    def test_assumed_forms_are_noted(self):
        products = [product("Blend", chelates={
            "Fe": {"agent": "DTPA", "ligand_per_metal": 1.0,
                   "source": "Assumed as Grow."}})]
        report = chelation.analyze(
            fake_result({"Blend": {"Fe": 0.1}}), products)
        self.assertEqual(len(report.notes), 1)
        self.assertIn("Blend", report.notes[0])


class StockData(unittest.TestCase):
    def test_vials_and_blends(self):
        f = Formulation.load(
            data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
        by_name = {p.name: p for p in f.products}
        expected = {"FeSO4.7H2O.Na4EDTA": 1.626610,
                    "MnSO4.H2O.Na4EDTA": 2.675601,
                    "ZnSO4.7H2O.Na4EDTA": 1.572427,
                    "CuSO4.5H2O.Na4EDTA": 2.833362}
        for name, ratio in expected.items():
            self.assertEqual(by_name[name].edta_mg_per_salt_mg, ratio, name)
            # SOLNZ column J: 452.23 / sheet molar mass x 1000.
            self.assertTrue(by_name[name].is_trace)
        chelates = {p.name: p.chelates for p in f.products if p.chelates}
        self.assertEqual(chelates["FeNa-EDDHA"]["Fe"]["agent"], "EDDHA")
        self.assertEqual(chelates["MaxiBloom"]["Fe"]["agent"], "DTPA")
        for blend in ("FloraNova Grow", "FloraNova Bloom"):
            self.assertEqual(chelates[blend]["Fe"]["agent"], "DTPA")
            for metal in ("Cu", "Mn", "Zn"):
                self.assertEqual(chelates[blend][metal]["agent"], "EDTA")
        self.assertEqual(set(chelates["Foliage Pro"]),
                         {"Fe", "Mn", "Cu", "Zn"})
        self.assertEqual(set(chelates["Expert Plant Food"]), {"Fe", "Mn"})
        self.assertEqual(set(chelates["Cal Mag"]), {"Fe"})
        for entry in (e for c in chelates.values() for e in c.values()):
            self.assertEqual(entry["ligand_per_metal"], 1.0)
            self.assertTrue(entry["source"])
        # Meh-Fe flag untouched.
        self.assertEqual({p.name for p in f.products if p.is_fe_chelate},
                         {"FeNa-EDDHA"})


if __name__ == "__main__":
    unittest.main()
