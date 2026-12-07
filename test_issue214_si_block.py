"""Issues #214 (Si ratio block ideal / band minimum, Ratios Si Min cell) and #219 (min nudge over-ceiling width).

.venv/bin/python test_issue214_si_block.py          # model checks
python3 test_issue214_si_block.py                   # also the headless GUI check (needs PySide6)
"""
from __future__ import annotations

import math
import os

import numpy as np

from fertz.paths import data_dir
from fertz import errors, errors_batch
from fertz.model import Formulation
from fertz.recipes import chains

HYDRO_CHAINS = {"LEAFY-100+HYDRO": ("LEAFY", "100", "HYDRO", "LEAFY-100-SOLVED"),
                "SUCCZ-60+HYDRO": ("SUCCZ", "60", "HYDRO", "SUCCZ-60-SOLVED")}
N_VALUES = (60, 100, 120, 133, 150, 200)

# Saved-recipe scores at vector x0.5 / x1 / x2 / x3. Measured 2026-11-21 at commit
# 20ffcee, before #214/#219 (both must leave them unchanged); re-derived after #216
# (Zn and Mo impurity figures widen the nutrient band highs, 2026-11-21): the x0.5 and
# x1 SUCCZ-60 scores are the old ones, every other moved value comes from the Fe:Zn,
# Zn:Cu and Zn:Mn ratio blocks reading a higher Zn high end (the x1 values equal
# docs/reports/216-zn-mo-deltas-2026-11-21.md "after"). SUCCZ ACID rows re-derived 2026-11-22
# after the user narrowed the H3PO4 analog to the 85 % registrants (Zn high 3,500 -> 5 mg/kg):
# x0.5 and x1 are the pre-#216 scores again; x2 and x3 stay above them through the other
# products' Zn impurity highs. Every row re-derived 2026-11-22 after the user's LEAFY-100 Mo/borax/Zn
# edit (700e45b) and the #220 RO H2O (Inferred) recalibration (x1 values equal
# docs/reports/220-ro-recalibration-deltas-2026-11-22.md "after"). Every row re-derived
# 2026-11-23 after the #220 step 4 re-solve of all six recipes (x1 = each saved Model score).
PINNED = {
    "SUCCZ-60": [6.646682239985125, 0.0074086427817644475, 3.718363858115681, 18.25188548473162],
    "SUCCZ-60-ACID": [8.488238465666447, 0.007068863584031073, 5.558952122725697, 24.520904460273517],
    "SUCCZ-60-ACID-XTRAZ": [8.488443066133213, 0.007069108689445583, 5.558640192792512, 24.51937594670822],
    "LEAFY-100": [7.280076047288958, 0.010250416470083136, 4.197166438744787, 17.38542893280113],
    "LEAFY-100-ACID": [7.4473658146897295, 0.012130525889958832, 4.487387996809662, 28.11591404883953],
    "LEAFY-100-HYDRO": [7.300681546687158, 0.015638724853655746, 5.977452389325764, 21.71556361352472],
}


def evaluated(chain, n):
    f = Formulation.load(data_dir(), overrides=chain)
    f.parameter_set.pin("N_Abs", float(n))
    v = f.initial_vector()
    return f, v, f.evaluate(v, breakdown=True)


def si_block_names():
    for label, chain in HYDRO_CHAINS.items():
        for n in N_VALUES:
            f, v, r = evaluated(chain, n)
            p = r.parameters
            ideal, band_min, floor, si_max, si_min = (
                p["Si_Ideal_Norm"], p["Si_Ideal_Band_Min"], p["Si_Min_Norm"], p["Si_Max"], p["Si_Min"])
            assert ideal <= si_max + 1e-12, (label, n, ideal)
            assert band_min <= si_min + 1e-12, (label, n, band_min)
            assert floor - 1e-12 <= ideal <= si_max + 1e-12, (label, n, floor, ideal)
            s = n / p["N_Min"]
            if n <= 100:  # unchanged from the old products
                assert math.isclose(ideal, p["Si_Ideal"] * s, rel_tol=1e-12), (label, n)
                assert math.isclose(band_min, si_min * s, rel_tol=1e-12), (label, n)
            if n == 120:
                q = (p["Si_Ideal"] - si_min) / (si_max - si_min)
                assert abs(ideal - (floor + q * (si_max - floor))) < 1e-9, (label, ideal)
            batch = f.evaluate_batch(np.array([v, v]))
            for name in ("Si_Ideal_Norm", "Si_Ideal_Band_Min"):
                assert abs(float(np.ravel(batch.parameters[name])[0]) - p[name]) < 1e-12, (label, n, name)
            if n == 133:
                term = dict(r.breakdown)["quality.ratio.Si.ideal"]
                assert term < 0.1, (label, term)  # was 1.2 and 9.7
    # an edited Si_Ideal stays inside the band and unchanged at N <= 100
    for si_ideal in (16.0, 18.5):
        f = Formulation.load(data_dir(), overrides=HYDRO_CHAINS["LEAFY-100+HYDRO"])
        f.parameter_set.pin("Si_Ideal", si_ideal)
        for n in (100, 133, 200):
            f.parameter_set.pin("N_Abs", float(n))
            p = f.evaluate(f.initial_vector()).parameters
            assert p["Si_Min_Norm"] - 1e-12 <= p["Si_Ideal_Norm"] <= p["Si_Max"] + 1e-12, (si_ideal, n)
            if n <= 100:
                assert math.isclose(p["Si_Ideal_Norm"], si_ideal * n / p["N_Min"], rel_tol=1e-12)
    print("#214 Si block names, ideal term, scalar/batch: ok")


def kernel_grid():
    ceiling, baseline, weight = 20.0, 15.0, 0.001
    count = 0
    for floor in (12.0, 15.0, 19.0, 19.95, 20.0):
        for actual in (10.0, 15.0, 18.0, 20.0, 20.0 * (1 + 1e-9), 22.0, 30.0, 200.0):
            for base in (baseline, None, 0.0, float("nan")):
                scalar = errors.normalized_cap_error(
                    actual, floor, ceiling, weight, baseline_floor=None if base != base else base)
                kwargs = {} if base is None else {"baseline_floor": np.array([base])}
                batch = float(errors_batch.normalized_cap_error(
                    np.array([actual]), np.array([floor]), np.array([ceiling]),
                    np.array([weight]), **kwargs)[0])
                assert math.isfinite(scalar) and math.isfinite(batch)
                assert math.isclose(scalar, batch, rel_tol=1e-12, abs_tol=1e-15), (floor, actual, base, scalar, batch)
                old = errors.normalized_cap_error(actual, floor, ceiling, weight)
                if actual <= ceiling or base in (None, 0.0) or base != base:
                    assert scalar == old, (floor, actual, base)  # in-band and no-baseline unchanged
                count += 1
    # live width wider than the N 100 width: unchanged (floor 12 < 15)
    assert (errors.normalized_cap_error(30.0, 12.0, ceiling, weight, baseline_floor=baseline)
            == errors.normalized_cap_error(30.0, 12.0, ceiling, weight))
    # continuity at the ceiling, and the closed form above it
    at = errors.normalized_cap_error(ceiling, 19.95, ceiling, weight, baseline_floor=baseline)
    above = errors.normalized_cap_error(ceiling * (1 + 1e-12), 19.95, ceiling, weight, baseline_floor=baseline)
    assert abs(at - weight) < 1e-15 and abs(above - weight) < 1e-12, (at, above)
    expected = weight * (1 + math.log(22.0 / 20.0) / math.log(20.0 / 15.0)) ** 2
    got = errors.normalized_cap_error(22.0, 19.95, ceiling, weight, baseline_floor=baseline)
    assert math.isclose(got, expected, rel_tol=1e-12)
    # vectorised over many rows at once, mixed baselines
    rng = np.random.default_rng(219)
    actual = rng.uniform(5, 60, 500); floor = rng.uniform(5, 20, 500)
    base = np.where(rng.random(500) < 0.2, np.nan, rng.uniform(5, 19, 500))
    batch = errors_batch.normalized_cap_error(actual, floor, np.full(500, 20.0), np.full(500, 0.5), baseline_floor=base)
    assert np.all(np.isfinite(batch))
    for i in range(500):
        s = errors.normalized_cap_error(actual[i], floor[i], 20.0, 0.5,
                                        baseline_floor=None if np.isnan(base[i]) else base[i])
        assert math.isclose(s, batch[i], rel_tol=1e-12, abs_tol=1e-15), i
    print(f"#219 kernel grid ({count} cases + 500 random rows), continuity, closed form: ok")


def si_nudge():
    for n in (133.0, 133.3):
        f, _v, r = evaluated(HYDRO_CHAINS["LEAFY-100+HYDRO"], n)
        p = r.parameters
        weight = f._target("Si", "min_weight", p)
        value = dict(r.breakdown)["nudge.min.Si"]
        # closed form from the fixed vector's own Si total
        floor, ceiling, minimum = f._normalized_minimum("Si", p), f._ceiling("Si", p), f._target("Si", "min", p)
        assert value > 0
        ratio = value / weight
        print(f"  N {n}: nudge.min.Si = {value:.6g} = {ratio:.3f} x weight {weight:g} (was 2.56 at N 133, 257 at N 133.3)")
        assert value < 0.01 and ratio < 3.0, value
        assert minimum < floor <= ceiling
    print("#219 Si nudge at N 133 and 133.3: ok")


def saved_recipes_unchanged():
    for name, chain in chains(data_dir()).items():
        f = Formulation.load(data_dir(), overrides=chain)
        v = f.initial_vector()
        want = PINNED[name]
        for k, expected in zip((0.5, 1.0, 2.0, 3.0), want):
            got = f.evaluate([x * k for x in v]).score
            assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-15), (name, k, got, expected)
        batch = f.evaluate_batch(np.array([[x * k for x in v] for k in (0.5, 1.0, 2.0, 3.0)]))
        for got, expected in zip(np.ravel(batch.score), want):
            assert math.isclose(float(got), expected, rel_tol=1e-12, abs_tol=1e-15), (name, got, expected)
    print("saved recipes x0.5/x1/x2/x3, scalar and batch, identical to the pinned scores (1e-12): ok")


def gui():
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("headless GUI check skipped: PySide6 not importable (run with system python3)")
        return
    from fertz_gui.columns import columns_for
    from fertz_gui.panels.ratios import build_rows as build_ratio_rows
    from fertz_gui.rows import RatioRow
    from fertz_gui.session import Session

    QApplication.instance() or QApplication([])
    session = Session()
    session.load(list(HYDRO_CHAINS["LEAFY-100+HYDRO"]))
    min_col = next(c for c in columns_for("ratios") if c.key == "min")
    for n in (100, 133, 200):
        session.push_edit("N_Abs", float(n))
        rows = [r for r in build_ratio_rows(session) if isinstance(r, RatioRow)]
        si = next(r for r in rows if r.block.get("min_name") == "Si_Ideal_Band_Min")
        params = session.snapshot.parameters
        assert min_col.get(si) == params["Si_Min_Norm"], (n, min_col.get(si))
        assert not min_col.editable(si)
        assert si.minimum == params["Si_Ideal_Band_Min"]  # scoring still reads the raw bound
        assert "Si_Ideal_Band_Min" in min_col.tooltip(si)
        other = next(r for r in rows if r.block.get("min_name") != "Si_Ideal_Band_Min" and r.block.get("min_name"))
        assert min_col.editable(other)
        assert min_col.get(other) == other.minimum
    print("#214 Ratios panel Si Min cell shows Si_Min_Norm, read-only: ok")


def main():
    kernel_grid()
    si_block_names()
    si_nudge()
    saved_recipes_unchanged()
    gui()


if __name__ == "__main__":
    main()
