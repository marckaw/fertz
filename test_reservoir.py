"""HYDRO reservoir report and the conflict warning (issue #182, #183).
Fixed-vector checks only: no live solve (CLAUDE.md's concurrent-solves rule
does not apply). Dump-point formula on hand-built numbers and on a real
evaluation, Result.conflicts, the removed conflict nudge (old minus new
nudges against tests/fixtures/issue182-old-conflict-nudges.json), the HYDRO
chain's values, the concentrate-cap notes, the Ratios/mixing-sheet text.
Run: python3 test_reservoir.py"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from fertz.paths import data_dir
from fertz import Formulation, reporting
from fertz.recipes import SAVED_RECIPES, chain_for_layers, resolve_chain

ROOT = Path(__file__).parent
DATA = data_dir()
FAILURES: list[str] = []
HYDRO_CHAIN = {
    "LEAFY": chain_for_layers(DATA, ["LEAFY", "100"]) + ("HYDRO",),
    "SUCCZ": chain_for_layers(DATA, ["SUCCZ", "60"]) + ("HYDRO",),
}


def check(condition: bool, message: str) -> bool:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        FAILURES.append(message)
    return condition


def close(a, b, tol=1e-9) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def _hydro(family: str, n_abs: float | None = None) -> Formulation:
    f = Formulation.load(DATA, overrides=HYDRO_CHAIN[family])
    if n_abs is not None:
        f.parameter_set.pin("N_Abs", float(n_abs))
    return f


def test_dump_point_formula() -> None:
    ppm, high = {"Na": 10.0, "Cl": 20.0}, {"Na": 12.0, "Cl": 25.0}
    ro, ro_high = {"Na": 5.0, "Cl": 4.0}, {"Na": 9.0, "Cl": 8.0}
    maxima = {"Na": 69.0, "Cl": 100.0}
    out = reporting.dump_point(ppm, high, ro, ro_high, maxima)
    cell = out["high"]["RO"]
    check(close(cell["T"], 57 / 9) and cell["ion"] == "Na",
          f"high-water RO: min((69-12)/9, (100-25)/8) = 6.333 by Na {cell}")
    cell = out["high"]["feed"]
    check(close(cell["T"], 75 / 16.5) and cell["ion"] == "Cl",
          f"high-water half-strength feed: Na 57/10.5, Cl 75/16.5 binds {cell}")
    cell = out["avg"]["RO"]
    check(close(cell["T"], 59 / 5) and cell["ion"] == "Na",
          f"average-water RO: Na 59/5 = 11.8 binds {cell}")
    cell = out["avg"]["feed"]
    check(close(cell["T"], 80 / 12) and cell["ion"] == "Cl",
          f"average-water half-strength feed: Cl 80/12 binds {cell}")

    at_max = reporting.dump_point({"Na": 69.0, "Cl": 5.0}, {"Na": 70.0, "Cl": 5.0},
                                  ro, ro_high, maxima)
    check(at_max["avg"]["RO"] == {"T": 0.0, "ion": "Na"}
          and at_max["high"]["feed"] == {"T": 0.0, "ion": "Na"},
          "feed at or over the maximum gives T = 0 (avg and high)")

    no_na = reporting.dump_point(ppm, high, {"Na": 0.0, "Cl": 4.0},
                                 {"Na": 0.0, "Cl": 8.0}, maxima)
    cell = no_na["high"]["RO"]
    check(close(cell["T"], 75 / 8) and cell["ion"] == "Cl",
          f"a liquid carrying no Na leaves Cl as the only limit {cell}")
    cell = no_na["high"]["feed"]
    check(close(cell["T"], min(57 / 6, 75 / 16.5)),
          f"half-strength feed still carries the feed's Na {cell}")
    none = reporting.dump_point(ppm, high, {"Na": 0.0, "Cl": 0.0},
                                {"Na": 0.0, "Cl": 0.0}, maxima)
    check(none["high"]["RO"] == {"T": None, "ion": None}
          and none["avg"]["RO"] == {"T": None, "ion": None},
          "RO with no Na and no Cl gives no limit (T None)")
    unset = reporting.dump_point(ppm, high, ro, ro_high, {"Na": None, "Cl": 100.0})
    check(unset["high"]["RO"]["ion"] == "Cl",
          "an ion with no maximum is skipped")

    text = reporting.dump_point_text(out)
    check(text == ("Dump after 6.3 reservoir volumes of RO top-off or 4.5 of "
                   "half-strength feed (high water; avg 11.8 / 6.7); "
                   "RO: Na binds, feed: Cl binds"),
          f"dump-point text {text!r}")
    same = reporting.dump_point_text(reporting.dump_point(
        ppm, high, {"Na": 5.0, "Cl": 0.0}, {"Na": 9.0, "Cl": 0.0}, maxima))
    check(same.endswith("; Na binds") and "no limit" not in same,
          f"one binding ion reads 'Na binds' {same!r}")
    check("no limit" in reporting.dump_point_text(none),
          "no limit is printed as 'no limit'")
    lines = reporting.reservoir_lines(out)
    check(lines[1] == reporting.RULE_TEXT == (
        "No EC meter: top off with RO for unrooted cuttings, half-strength "
        "feed once rooted. With a meter: RO if reservoir EC is above the "
        "start EC, feed if below. Keep reservoir pH 5.5-6.2."),
          "the top-off rule is printed verbatim")
    check(reporting.reservoir_lines(None) == [], "no dump point, no lines")


def test_dump_point_result() -> None:
    f = _hydro("LEAFY", 100)
    r = f.evaluate(f.initial_vector())
    ro = next(p for p in f.products if p.name == "RO H2O (Inferred)")
    na_max = f._target("Na", "v_max", r.parameters)
    cl_max = f._target("Cl", "v_max", r.parameters)
    check(na_max == 69 and cl_max == 100, f"HYDRO root-zone maxima {na_max} {cl_max}")
    ro_na, ro_cl = ro.composition["Na"], ro.composition["Cl"]
    ro_na_h, ro_cl_h = ro.composition_high["Na"], ro.composition_high["Cl"]
    point = r.dump_point
    check(point is not None, "HYDRO result carries a dump point")
    if point is None:
        return
    expect = {
        ("avg", "RO"): min((na_max - r.ppm["Na"]) / ro_na,
                           (cl_max - r.ppm["Cl"]) / ro_cl),
        ("high", "RO"): min((na_max - r.ppm_high["Na"]) / ro_na_h,
                            (cl_max - r.ppm_high["Cl"]) / ro_cl_h),
        ("avg", "feed"): min(
            (na_max - r.ppm["Na"]) / ((r.ppm["Na"] + ro_na) / 2),
            (cl_max - r.ppm["Cl"]) / ((r.ppm["Cl"] + ro_cl) / 2)),
        ("high", "feed"): min(
            (na_max - r.ppm_high["Na"]) / ((r.ppm_high["Na"] + ro_na_h) / 2),
            (cl_max - r.ppm_high["Cl"]) / ((r.ppm_high["Cl"] + ro_cl_h) / 2)),
    }
    for (basis, liquid), value in expect.items():
        check(close(point[basis][liquid]["T"], value, 1e-9),
              f"{basis} {liquid} dump point {point[basis][liquid]['T']:.3f} "
              f"= hand formula {value:.3f}")
    check(point["high"]["RO"]["ion"] == "Na",
          "LEAFY-100 + HYDRO: Na binds before Cl")
    check(point["high"]["RO"]["T"] < point["avg"]["RO"]["T"],
          "the high-water figure is the lower (headline) one")
    plain = Formulation.load(DATA, overrides=resolve_chain(DATA, "LEAFY-100"))
    check(plain.evaluate(plain.initial_vector()).dump_point is None,
          "no Reservoir_Report (a recipe without HYDRO): no dump point")


def test_conflicts() -> None:
    f = _hydro("LEAFY", 200)
    conflicts = f.evaluate(f.initial_vector()).conflicts
    check([c["nutrient"] for c in conflicts] == ["Si"],
          f"LEAFY-100 + HYDRO at N 200: only Si clips {conflicts}")
    if conflicts:
        c = conflicts[0]
        check(close(c["scaled_min"], 30.0) and c["ceiling"] == 20,
              f"Si floor 15 x 200/100 = 30 against Si_Max 20 {c}")
    f = _hydro("LEAFY", 150)
    c = f.evaluate(f.initial_vector()).conflicts
    check(len(c) == 1 and close(c[0]["scaled_min"], 22.5),
          f"N 150: Si floor 22.5 clips at 20 {c}")
    f = _hydro("SUCCZ", 100)
    check(f.evaluate(f.initial_vector()).conflicts == [],
          "SUCCZ-60 + HYDRO at N 100: no floor clipped")
    clean = []
    for name in SAVED_RECIPES:
        g = Formulation.load(DATA, overrides=resolve_chain(DATA, name))
        clean += g.evaluate(g.initial_vector()).conflicts
    check(clean == [], "no saved recipe has a clipped floor")
    text = reporting.conflict_text(
        [{"nutrient": "Si", "scaled_min": 30.0, "ceiling": 20.0},
         {"nutrient": "Mo", "scaled_min": 0.1, "ceiling": 0.05}])
    check(text == ("Floor clipped by its max: Si (needs 30, max 20), "
                   "Mo (needs 0.1, max 0.05)"), f"conflict text {text!r}")
    check(reporting.conflict_text([]) == "", "no conflict, no text")
    import numpy as np
    batch = f.evaluate_batch(np.asarray([f.initial_vector()]))
    check(batch.row(0).conflicts == [],
          "batch path leaves conflicts empty")


def test_conflict_nudge_removed() -> None:
    doc = json.loads((ROOT / "tests/fixtures/"
                      "issue182-old-conflict-nudges.json").read_text())
    worst = 0.0
    seen_nonzero = False
    # The cases load the -SOLVED layers they were recorded against
    # (frozen_layers), not today's, which a re-solve rewrites.
    scratch = tempfile.TemporaryDirectory()
    data = Path(scratch.name) / "data"
    shutil.copytree(DATA, data)
    for name, layer in doc["frozen_layers"].items():
        (data / "overrides" / f"{name}.json").write_text(json.dumps(layer))
    # Likewise the product records they were recorded with (#220 step 2
    # recalibrated RO H2O (Inferred), which moves the nudges).
    for filename, record in doc.get("frozen_products", {}).items():
        (data / "products" / filename).write_text(json.dumps(record))
    # And the defaults (#220 step 4a changed bands there).
    for filename, record in doc.get("frozen_data", {}).items():
        (data / filename).write_text(json.dumps(record))
    # #219 deliberately changes the min nudge above the ceiling; this check is
    # about the conflict term only, so score with the pre-#219 nudge formula.
    from fertz import errors
    original = errors.normalized_cap_error
    errors.normalized_cap_error = (
        lambda *a, baseline_floor=None, **k: original(*a, **k))
    try:
        for case in doc["cases"]:
            f = Formulation.load(data, overrides=tuple(case["chain"]))
            for name, value in case["pins"].items():
                f.parameter_set.pin(name, float(value))
            r = f.evaluate(f.initial_vector(), breakdown=True)
            diff = abs(r.nudges + case["old_conflict_sum"] - case["old_nudges"])
            worst = max(worst, diff)
            seen_nonzero |= case["old_conflict_sum"] > 0
            assert not any(k.startswith("nudge.conflict") for k, _ in r.breakdown)
    finally:
        errors.normalized_cap_error = original
    check(worst < 1e-12,
          f"new nudges + old conflict sum = old nudges on {len(doc['cases'])} "
          f"fixed vectors (worst {worst:.2e})")
    scratch.cleanup()
    check(seen_nonzero, "the fixture holds cases with a nonzero conflict sum")
    f = _hydro("LEAFY", 200)
    r = f.evaluate(f.initial_vector(), breakdown=True)
    check(not any(k.startswith("nudge.conflict") for k, _ in r.breakdown),
          "no nudge.conflict term in the breakdown")
    check(not any("min_error_weight" in entry
                  for entry in f.targets.values()),
          "min_error_weight is gone from the target table")


def test_hydro_values() -> None:
    f = _hydro("LEAFY")
    p = f.evaluate(f.initial_vector()).parameters
    want = {"Cu_Toxic": 0.25, "EC_W": 50, "CO2_Exchange_Fraction": 1.0,
            "NH4_Urea_Ideal_Ratio_Min": 0, "NH4_Urea_Ideal_Ratio_Max": 0.10,
            "NH4_Urea_Ratio_Max": 0.15, "Urea_Ratio_Max": 0,
            "Reservoir_Report": 1, "Drain": 0.2, "pH": 5.8,
            "Si_Max": 20, "Na_Max": 69, "Cl_Max": 100, "EC_Max": 2.5}
    bad = {k: p.get(k) for k, v in want.items() if p.get(k) != v}
    check(not bad, f"HYDRO chain values {bad or 'all as decided'}")
    check(p.get("EC_Min") is None, "HYDRO sets no EC_Min")
    check(p.get("Urea_Ratio_Max") == 0, "HYDRO urea max 0")
    g = Formulation.load(DATA, overrides=resolve_chain(DATA, "LEAFY-100"))
    q = g.evaluate(g.initial_vector()).parameters
    check(q.get("Reservoir_Report") == 0 and q.get("Cu_Toxic") == 1
          and q.get("CO2_Exchange_Fraction") == 0.9,
          "a non-HYDRO chain keeps Reservoir_Report 0, Cu_Toxic 1, CO2 0.9")
    layer = json.loads((DATA / "overrides/HYDRO.json").read_text())
    first = list(layer)[:6]
    check(first == ["Cu_Max", "Mn_Max", "Zn_Max", "B_Max", "Mo_Max", "pH"]
          and all("note" in layer[k] for k in list(layer)[6:]),
          "HYDRO.json keeps its old keys first; each new key has a note")
    defaults = json.loads((DATA / "defaults.json").read_text())
    check(defaults["Reservoir_Report"]["value"] == 0, "base Reservoir_Report 0")


def test_concentrate_cap_notes() -> None:
    defaults = json.loads((DATA / "defaults.json").read_text())
    sentence = ("Concentrate cap: checked on the high-water concentrate "
                "before supplementary water (`_toxic_actual`), protecting "
                "the first concentrated watering.")
    toxic = [k for k in defaults if k.endswith("_Toxic")]
    missing = [k for k in toxic
               if not defaults[k].get("note", "").endswith(sentence)]
    check(len(toxic) == 16 and not missing,
          f"all {len(toxic)} *_Toxic notes end with the concentrate-cap "
          f"sentence {missing}")
    values = {k: defaults[k]["value"] for k in toxic}
    check(values["Cu_Toxic"] == 1 and values["Fe_Toxic"] == 5
          and values["Na_Toxic"] == 92,
          "no *_Toxic value changed")


def test_text_surfaces() -> None:
    from fertz_gui.mixing_sheet import render_mixing_html, result_notes
    from fertz_gui.panels.ratios import conflict_summary, reservoir_summary
    from fertz_gui.panels.toxic import CONCENTRATE_CAP
    f = _hydro("LEAFY", 150)
    r = f.evaluate(f.initial_vector())
    notes = result_notes(r)
    check(len(notes) == 3 and notes[0].startswith("Floor clipped by its max: Si")
          and notes[1].startswith("Dump after ") and notes[2] == reporting.RULE_TEXT,
          f"mixing-sheet notes: clipped floor, dump point, rule ({len(notes)})")
    page = render_mixing_html(
        [{"name": "X", "qty": 1.0, "unit": "mL"}], notes=notes)
    check(all(f'<p class="note">{n}</p>' in page for n in notes),
          "render_mixing_html prints one note paragraph per note")
    check('class="note"' not in render_mixing_html(
        [{"name": "X", "qty": 1.0, "unit": "mL"}]),
          "no notes, no note paragraph")
    text, tip = conflict_summary(r.conflicts)
    check(text.startswith("Floor clipped by its max: Si") and "cap wins" in tip,
          "Ratios panel conflict line and tooltip")
    check(conflict_summary([]) == ("", ""), "no conflict: empty label")
    text, tip = reservoir_summary(r.dump_point)
    check(text.splitlines()[0].startswith("Dump after ")
          and text.splitlines()[1] == reporting.RULE_TEXT and tip,
          "Ratios panel reservoir block: dump line, then the rule")
    check(reservoir_summary(None) == ("", ""), "no report: empty label")
    check(CONCENTRATE_CAP.startswith("Concentrate cap:"),
          "Toxic Levels tooltip carries the concentrate-cap sentence")


def main() -> int:
    for test in (test_dump_point_formula, test_dump_point_result,
                 test_conflicts, test_conflict_nudge_removed,
                 test_hydro_values, test_concentrate_cap_notes,
                 test_text_surfaces):
        test()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
