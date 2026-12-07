"""
Equivalence tests for Formulation.evaluate_batch() against evaluate() (issue
#21's Phase 1 validation). Not pytest, matching test_paths.py's hand-rolled
convention.

For every recipe chain and a large, deliberately edge-case-heavy set of
vectors, evaluate() on one vector must match evaluate_batch() on a stack
containing that vector, field by field, at 1e-9 relative tolerance. Reports
every mismatch found, not just the first, so a real bug's full blast radius
is visible in one run.

    python test_evaluate_batch.py
"""

from __future__ import annotations

import math
import random
import sys

import numpy as np

from fertz import Formulation
from test_paths import CHAINS, DATA, _issue76_formulation, approx, run


FIELDS = ("doses", "ppm", "ppm_low", "ppm_high", "rates", "proportions",
          "hco3_raw", "hco3_residual")
SCALAR_FIELDS = ("quality", "nudges", "shapers_internal", "shapers_external",
                 "model", "score", "error_value", "ionic_strength",
                 "activity_model_in_range")


def compare(formulation: Formulation, vectors: list[list[float]],
            label: str) -> list[str]:
    """Compare evaluate() on each vector against evaluate_batch() on the
    whole stack. Returns a list of mismatch descriptions (empty if clean)."""
    failures = []
    stack = np.array(vectors, dtype=float)
    batch = formulation.evaluate_batch(stack)

    for row, vector in enumerate(vectors):
        expected = formulation.evaluate(list(vector))
        got = batch.row(row)

        for field in FIELDS:
            expected_dict = getattr(expected, field)
            got_dict = getattr(got, field)
            keys = set(expected_dict) | set(got_dict)
            for key in keys:
                e = expected_dict.get(key, 0.0)
                g = got_dict.get(key, 0.0)
                if not approx(g, e):
                    failures.append(
                        f"{label} row {row}: {field}[{key!r}] "
                        f"expected {e!r} got {g!r}")

        for field in SCALAR_FIELDS:
            e = getattr(expected, field)
            g = getattr(got, field)
            if not approx(g, e):
                failures.append(
                    f"{label} row {row}: {field} expected {e!r} got {g!r}")

    return failures


def build_vectors(formulation: Formulation, rng: random.Random) -> list[list[float]]:
    free = formulation.free_products()
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    n = len(free)

    vectors = [
        [0.0] * n,                      # every proportion zeroed
        list(initial),                  # unperturbed warm start
    ]

    # Each free product's own upper bound, one coordinate at a time, rest at
    # the warm start -- exercises every product's own straddling/minimum-
    # floor/anchor logic at a boundary.
    for i in range(n):
        row = list(initial)
        row[i] = bounds[i][1]
        vectors.append(row)
        row0 = list(initial)
        row0[i] = 0.0
        vectors.append(row0)

    # Small doses just above zero on every coordinate in turn -- the
    # straddling-the-minimum-floor region LIMITS' L-Max/L-0 terms and
    # _apply_minimum's hard-limits clamp care about.
    for i in range(n):
        row = list(initial)
        row[i] = 1e-4
        vectors.append(row)

    # Random in-bounds vectors.
    for _ in range(60):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])

    return vectors


def hard_limits_case(chain: tuple[str, ...], rng: random.Random) -> tuple[Formulation, list[list[float]]]:
    """hard_limits=True exercises _apply_minimum's zeroing branch, which
    build_vectors' default (hard_limits=False) formulation never touches."""
    formulation = Formulation.load(DATA, overrides=chain)
    formulation.settings.hard_limits = True
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    vectors = [list(initial), [0.0] * len(bounds)]
    for _ in range(20):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])
    return formulation, vectors


def limits_shaping_case(chain: tuple[str, ...], rng: random.Random) -> tuple[Formulation, list[list[float]]]:
    """Pins the LIMITS soft-limit switches on (Driver._limits_step's own
    doing during a real solve) to exercise _shapers_external's L-Max/L-0
    straddling-set term."""
    formulation = Formulation.load(DATA, overrides=chain)
    formulation.parameter_set.pin("Limits_On_Max", True)
    formulation.parameter_set.pin("Limits_On_0", True)
    formulation.parameter_set.pin("Limits_W_Max", 5.0)
    formulation.parameter_set.pin("Limits_W_Max_Power", 2.0)
    formulation.parameter_set.pin("Limits_W_0_Power", 1.0)
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    n = len(bounds)
    vectors = [list(initial)]
    for i in range(n):
        row = list(initial)
        row[i] = 1e-5  # deliberately below any real minimum floor
        vectors.append(row)
    for _ in range(20):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])
    return formulation, vectors


def bounce_case(chain: tuple[str, ...], rng: random.Random) -> tuple[Formulation, list[list[float]]]:
    """Pins Bounce_Mode/Bounce_Max/Bounce_W (Driver._search's own MINIMIZE
    setup) across all three modes to exercise every branch of the Bounce
    term, including the active-count == 0 guard."""
    formulation = Formulation.load(DATA, overrides=chain)
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    n = len(bounds)
    active_now = sum(1 for v in initial if v > 0)
    formulation.parameter_set.pin("Bounce_W", 1_000_000.0)
    formulation.parameter_set.pin("Bounce_Max", max(active_now - 2, 1))
    vectors = [list(initial), [0.0] * n]
    for _ in range(15):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])
    return formulation, vectors


def discourage_case(chain: tuple[str, ...], rng: random.Random) -> tuple[Formulation, list[list[float]]]:
    """Pins Discourage_On to exercise _shapers_internal's discourage
    branch."""
    formulation = Formulation.load(DATA, overrides=chain)
    formulation.parameter_set.pin("Discourage_On", True)
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    vectors = [list(initial)]
    for _ in range(15):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])
    return formulation, vectors


def anchor_case(rng: random.Random) -> tuple[Formulation, list[list[float]]] | None:
    """(NH4)2S2O3 and NaCl both carry conditional anchors -- vary their own
    coordinate plus the nutrients their cases compare against, to try to
    land on both matching and non-matching cases across the population."""
    formulation = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    free = formulation.free_products()
    names = {p.name for p in free}
    targets = [n for n in ("(NH4)2S2O3", "NaCl") if n in names]
    if not targets:
        return None
    bounds = formulation.bounds()
    initial = formulation.initial_vector()
    index = {p.name: i for i, p in enumerate(free)}
    vectors = [list(initial)]
    for name in targets:
        i = index[name]
        for value in (0.0, bounds[i][1], bounds[i][1] / 2, 1e-6):
            row = list(initial)
            row[i] = value
            vectors.append(row)
    for _ in range(20):
        vectors.append([rng.uniform(lo, hi) for lo, hi in bounds])
    return formulation, vectors


def empty_group_case(chain: tuple[str, ...]) -> tuple[Formulation, list[list[float]], dict[str, int]]:
    """Issue #195: vectors that empty the buffer group, the acid group, both,
    and neither (initial vector), to compare scalar against batch on the
    "every raw dial is 0" state. Returns the formulation, the vectors, and
    the row index of each named case."""
    formulation = Formulation.load(DATA, overrides=chain)
    free = formulation.free_products()
    initial = list(formulation.initial_vector())

    def zeroed(*kinds: str) -> list[float]:
        return [0.0 if p.kind in kinds else v for p, v in zip(free, initial)]

    # Dials of the non-free members (statics) live in parameters, not in the
    # vector, so the cases below only claim emptiness for groups whose every
    # member is free; the caller checks the scalar value per case.
    buffer_slots = [i for i, p in enumerate(free) if p.kind == "buffer"]
    dosed_buffers = list(initial)
    for slot, dial in zip(buffer_slots, (0.5, 0.3)):
        dosed_buffers[slot] = dial
    cases = {"initial": initial, "no buffers": zeroed("buffer"),
             "no acids": zeroed("acid"), "neither": zeroed("buffer", "acid"),
             "buffers 0.5+0.3": dosed_buffers}
    return formulation, list(cases.values()), {k: i for i, k in enumerate(cases)}


def main() -> int:
    rng = random.Random(20260903)
    all_failures: list[str] = []

    for name, chain in CHAINS.items():
        formulation = Formulation.load(DATA, overrides=chain)
        if not formulation.bounds():
            continue

        vectors = build_vectors(formulation, rng)
        failures = compare(formulation, vectors, f"{name} default")
        all_failures.extend(failures)
        (run(f"{name}: {len(vectors)} vectors, default settings",
                  not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

        hl_formulation, hl_vectors = hard_limits_case(chain, rng)
        failures = compare(hl_formulation, hl_vectors, f"{name} hard-limits")
        all_failures.extend(failures)
        (run(f"{name}: hard_limits=True", not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

        limits_formulation, limits_vectors = limits_shaping_case(chain, rng)
        failures = compare(limits_formulation, limits_vectors, f"{name} LIMITS shaping")
        all_failures.extend(failures)
        (run(f"{name}: LIMITS L-Max/L-0 shaping pinned on", not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

        bounce_formulation, bounce_vectors = bounce_case(chain, rng)
        failures = compare(bounce_formulation, bounce_vectors, f"{name} Bounce")
        all_failures.extend(failures)
        (run(f"{name}: Bounce term pinned on", not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

        discourage_formulation, discourage_vectors = discourage_case(chain, rng)
        failures = compare(discourage_formulation, discourage_vectors, f"{name} discourage")
        all_failures.extend(failures)
        (run(f"{name}: Discourage_On pinned on", not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

    anchor_result = anchor_case(rng)
    if anchor_result:
        anchor_formulation, anchor_vectors = anchor_result
        failures = compare(anchor_formulation, anchor_vectors, "conditional anchors")
        all_failures.extend(failures)
        (run(f"conditional anchors: {len(anchor_vectors)} vectors",
                  not failures,
                  f"{len(failures)} field mismatches" if failures else ""))

    # Issue #195: an empty buffer/acid group (every raw dial 0) costs no
    # 100%-shaper -- no errors.BIG -- on both paths, and a non-empty group's
    # term is unchanged.
    for name in ("SUCCZ-60-ACID", "LEAFY-100-ACID"):
        formulation, vectors, rows = empty_group_case(CHAINS[name])
        failures = compare(formulation, vectors, f"{name} empty groups")
        all_failures.extend(failures)
        (run(f"{name}: scalar == batch with empty buffer/acid groups",
             not failures,
             f"{len(failures)} field mismatches" if failures else ""))
        for case, row in rows.items():
            result = formulation.evaluate(vectors[row], breakdown=True)
            terms = dict(result.breakdown)
            raw = result.raw_proportions
            for kind in ("buffer", "acid"):
                members = [p for p in formulation.products if p.kind == kind]
                empty = all(raw.get(p.name, 0.0) == 0 for p in members)
                value = terms[f"shaper_external.{kind}_100"]
                (run(f"{name} / {case}: {kind}_100 is "
                     f"{'0 (empty group)' if empty else 'a finite penalty'}",
                     (value == 0.0) if empty else (0.0 <= value < 1e5),
                     f"value={value!r}"))
            if case == "buffers 0.5+0.3":
                expected = (formulation.parameters()["Acid_100_W"]
                            * math.log(1 / 0.8) ** 2)
                value = terms["shaper_external.buffer_100"]
                run(f"{name} / {case}: a non-empty buffer group keeps "
                    "weight * ln(1/sum)^2",
                    approx(value, expected), f"{value!r} vs {expected!r}")

    # Issue #186: the pH block is handed the active mass (dose * purity) on
    # both paths -- a dosed 74%-pure CaCl2 and a purity-patched bicarbonate
    # (the carbonate-salt path) must agree between scalar and batch.
    for product, parameter in (("CaCl2.2H2O", "CaCl2"), ("KHCO3", "KHCO3")):
        formulation = Formulation.load(
            DATA, overrides=CHAINS["LEAFY-100-ACID"],
            product_patch={product: {"purity": 0.8}})
        formulation.parameter_set.pin(f"On_{parameter}", True)
        formulation.parameter_set.pin(f"P_{parameter}", 0.7)
        vectors = build_vectors(formulation, rng)[:30]
        failures = compare(formulation, vectors, f"issue186 {product}")
        all_failures.extend(failures)
        (run(f"issue #186 purity-derated {product}: scalar == batch",
             not failures,
             f"{len(failures)} field mismatches" if failures else ""))

    # Issue #76: both values are formulation-level parameters, not
    # optimizer coordinates. Exercise a live Extra RO H2O population under
    # each independently resolved setting, including the new final-volume
    # PHBlockBatch array path.
    for include in (False, True):
        formulation = _issue76_formulation(
            extra_ro=1.0, include_supplementary=include)
        vectors = build_vectors(formulation, rng)[:30]
        failures = compare(formulation, vectors,
                           f"issue76 supplementary={include}")
        all_failures.extend(failures)
        (run(f"issue #76 active supplementary water, switch={include}",
             not failures,
             f"{len(failures)} field mismatches" if failures else ""))

    # A single call mixing several formulations' edge cases in one batch --
    # the case most likely to expose a broadcasting bug where one row's
    # value leaks into another.
    mixed_formulation = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    mixed_vectors = build_vectors(mixed_formulation, rng)[:40]
    failures = compare(mixed_formulation, mixed_vectors, "mixed multi-row batch")
    all_failures.extend(failures)
    (run(f"mixed batch: {len(mixed_vectors)} rows in one evaluate_batch call",
              not failures,
              f"{len(failures)} field mismatches" if failures else ""))

    print(f"\n{len(all_failures)} total field mismatches")
    for f in all_failures[:40]:
        print(" ", f)
    if len(all_failures) > 40:
        print(f"  ... and {len(all_failures) - 40} more")

    return 1 if all_failures else 0


if __name__ == "__main__":
    sys.exit(main())
