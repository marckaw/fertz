"""Bounded real solver regressions for #195, #53 and #163.

Run serially: python3 test_solver_state.py. Temporary data and short DE
loops exercise state/persistence contracts, not convergence or timings.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pymoo.algorithms.soo.nonconvex.de import DE

from fertz.paths import data_dir
from fertz import Formulation
from fertz import model, solver
from fertz.recipes import (resolve_chain, solved_result_overrides,
                           solved_snapshot_path, write_override_layer,
                           write_solved_snapshot)
from fertz.solver import Driver, PhaseConfig, SolveLog


DATA = data_dir()


def leafy(data=DATA):
    return Formulation.load(data, overrides=resolve_chain(data, "LEAFY-100"))


class SolverStateTests(unittest.TestCase):
    def test_idle_buffer_total_survives_finalization_save_and_reload(self):
        for cleanup in (False, True):
            with self.subTest(cleanup=cleanup), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                shutil.copytree(DATA, data)
                f = leafy(data)
                for p in f.products:
                    if p.kind == "buffer":
                        f.parameter_set.pin(p.enable_parameter, False)
                        f.parameter_set.pin(p.parameter, 0.0)
                f.parameter_set.pin("P_Buffer_Total", 1.5)
                ticks = []
                driver = Driver(f, SolveLog(echo=False), observer=ticks.append)
                config = replace(driver._configure("BOUNCE"), polish=False)
                with patch.object(solver, "MAX_GENERATIONS", 1), \
                        patch.object(driver, "_configure", return_value=config):
                    if cleanup:
                        result = driver.run(phases=("BOUNCE",), seed=195,
                                            breakdown=True)
                    else:
                        # Negative control removes only the finalizer.
                        with patch.object(driver, "_zero_idle_buffer_total",
                                          side_effect=lambda x: list(x)):
                            result = driver.run(phases=("BOUNCE",), seed=195,
                                                breakdown=True)
                self.assertEqual(sum(t.kind == "generation" for t in ticks), 1)
                expected = 0.0 if cleanup else 1.5
                self.assertEqual(result.parameters["P_Buffer_Total"], expected)
                # Include disabled-member pins in the temporary recipe layer,
                # as an actual saved formulation would already have them.
                write_override_layer(data, "LEAFY-100-SOLVED", {
                    p.enable_parameter: False for p in f.products
                    if p.kind == "buffer"}, merge=True)
                payload = solved_result_overrides(f, result)
                self.assertEqual(payload["P_Buffer_Total"], expected)
                saved = write_override_layer(data, "LEAFY-100-SOLVED",
                                             payload, merge=True)
                write_solved_snapshot(data, "LEAFY-100")
                reloaded = leafy(data)
                actual = reloaded.evaluate(reloaded.initial_vector(), breakdown=True)
                snapshot = json.loads(solved_snapshot_path(data, "LEAFY-100").read_text())
                self.assertEqual(saved["P_Buffer_Total"]["value"], expected)
                self.assertEqual(snapshot["P_Buffer_Total"], expected)
                self.assertEqual(actual.parameters["P_Buffer_Total"], expected)
                self.assertEqual(actual.raw_proportions["Total (HCO3)"], expected)
                self.assertEqual(actual.doses.keys(), result.doses.keys())
                np.testing.assert_allclose(list(actual.doses.values()),
                                           list(result.doses.values()), rtol=1e-12, atol=1e-12)
                self.assertAlmostEqual(actual.score, result.score, places=12)
                assert actual.breakdown is not None
                self.assertEqual(dict(actual.breakdown)["shaper_external.buffer_100"], 0.0)
                self.assertTrue(all(actual.doses[p.name] == 0.0
                                    for p in f.products if p.kind == "buffer"))

    def test_population_is_current_before_replacement_and_after_last_reaction(self):
        # Force known parameter transitions at the normal reaction hook;
        # DE sampling/evaluation/replacement/ranking remain real.
        for batch in (False, True):
            with self.subTest(batch=batch):
                f = leafy()
                checks = []
                algorithms = []
                test = self

                class AuditedDE(DE):
                    def __init__(self, **kwargs):
                        super().__init__(**kwargs)
                        algorithms.append(self)

                    def ask(self):
                        if self.pop is not None:
                            fresh = driver.objective_batch(self.pop.get("X"))
                            np.testing.assert_allclose(np.asarray(self.pop.get("F"))[:, 0], fresh,
                                                       rtol=1e-12, atol=1e-12)
                            assert self.opt is not None
                            test.assertAlmostEqual(self.opt[0].get("F")[0],
                                                   float(fresh.min()), places=10)
                            test.assertEqual(int(self.pop.get("rank")[fresh.argmin()]), 0)
                            checks.append(self.evaluator.n_eval)
                        return super().ask()

                class ChangingDriver(Driver):
                    reactions = 0

                    def _minimize_react(self, vector, result, monitor):
                        self.reactions += 1
                        if self.reactions == 1:
                            self._rescale("Minimize_W", 1000.0, vector)
                            return "reacted"  # tests the early continue
                        if self.reactions == 2:
                            self._set("Bounce_Mode", 2)
                            self._set("Bounce_Max", f.count_active(result.doses) - 1)
                            return "reacted"
                        self._rescale("Minimize_W", 2000.0, vector)
                        return "loop"  # final mutation must refresh even on break

                driver = ChangingDriver(f, SolveLog(echo=False))
                x = f.initial_vector()
                bounds = f.bounds()
                # Deliberately dispersed population exposes non-reference
                # residuals; preserve one saved-recipe incumbent.
                population = np.random.default_rng(53).uniform(
                    [b[0] for b in bounds], [b[1] for b in bounds], (4 * len(x), len(x)))
                population[0] = x
                with patch.object(solver, "DE", AuditedDE), \
                        patch.object(solver, "USE_BATCH_OBJECTIVE", batch), \
                        patch.object(solver, "MAX_GENERATIONS", 3), \
                        patch.object(solver, "_seed_population", return_value=population):
                    best, reason = driver._search(x, PhaseConfig("MINIMIZE", population=4), 53)
                self.assertEqual(reason, "loop")
                self.assertEqual(len(checks), 2)
                algorithm = algorithms[0]
                fresh = driver.objective_batch(algorithm.pop.get("X"))
                np.testing.assert_allclose(algorithm.pop.get("F")[:, 0], fresh,
                                           rtol=1e-12, atol=1e-12)
                self.assertAlmostEqual(driver.objective(best), float(fresh.min()), places=10)
                self.assertEqual(algorithm.evaluator.n_eval, 6 * len(population))
                # Clean generation boundaries do not cause extra scoring.
                driver._refresh_population_fitness(algorithm, algorithm.problem)
                self.assertEqual(algorithm.evaluator.n_eval, 6 * len(population))

    def test_limits_polish_compares_in_the_committed_variable_space(self):
        f = leafy()
        driver = Driver(f, SolveLog(echo=False))
        x = f.initial_vector()
        # Create a real dispensing shortfall so LIMITS enters the search;
        # other zero products will be removed by its production commit.
        slot = next(i for i, p in enumerate(f.free_products())
                    if p.name == "CaSO4.2H2O")
        x[slot] = 1e-8
        driver._prepare("LIMITS", x)
        self.assertGreater(f.limits_shortfall_count(f.evaluate(x).doses), 0)
        old_dimension = len(x)
        algorithms = []

        class CapturedDE(DE):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                algorithms.append(self)

        def polish(objective, best, **kwargs):
            self.assertLess(len(best), old_dimension)
            self.assertEqual(len(best), len(kwargs["bounds"]))
            # Poison only the obsolete DE cache. A fresh current-space
            # comparison must accept an actual improving candidate.
            algorithms[0].opt[0].set("F", np.array([-1.0]))
            current = objective(best)
            candidates = []
            for i in range(len(best)):
                for scale in (0.99, 1.01):
                    trial = list(best)
                    lo, hi = kwargs["bounds"][i]
                    trial[i] = min(hi, max(lo, trial[i] * scale))
                    candidates.append((objective(trial), trial))
            score, trial = min(candidates, key=lambda pair: pair[0])
            self.assertLess(score, current)
            selected.append(trial)
            from scipy.optimize import OptimizeResult
            return OptimizeResult(x=np.asarray(trial), fun=score)

        selected = []
        with patch.object(solver, "MAX_GENERATIONS", 1), \
                patch.object(solver, "DE", CapturedDE), \
                patch.object(solver, "_seed_population",
                             side_effect=lambda x, bounds, size, eligible, rng: np.tile(x, (size, 1))), \
                patch.object(solver, "scipy_minimize", side_effect=polish):
            best, _ = driver._search(x, PhaseConfig("LIMITS", population=4, polish=True), 53)
        self.assertEqual(best, selected[0])

    def test_buffer_total_only_minimize_accept_reject_and_fallback(self):
        for passed in (False, True):
            with self.subTest(passed=passed):
                f = leafy()
                f.settings.hard_limits = True
                for p in f.products:
                    if p.kind == "buffer":
                        f.parameter_set.pin(p.enable_parameter, True)
                        f.parameter_set.pin(p.static_parameter, False)
                        f.parameter_set.pin(p.parameter, 0.5)
                # Real free members, dosed below the hard dispensing floor.
                f.parameter_set.pin("P_Buffer_Total", 1e-6)
                x = f.initial_vector()
                total_slot = f.free_products().index(f.buffer_total_product)
                dropped = list(x)
                dropped[total_slot] = 0.0
                initial = f.evaluate(x)
                trial = f.evaluate(dropped)
                self.assertEqual(f.bitmask(initial.doses), f.bitmask(trial.doses))
                self.assertEqual(f.count_active(initial.doses), f.count_active(trial.doses))
                self.assertNotIn(f.buffer_total_product.name, trial.doses)
                f.parameter_set.pin("Quality_Ideal_Limits", initial.quality if passed else 1e-9)
                f.parameter_set.pin("Model_Ideal_Limits", initial.model if passed else 1e-9)
                ticks = []

                def observe(progress):
                    if progress.kind == "generation":
                        ticks.append(progress)
                        if len(ticks) == 1:
                            driver.request_next_step()
                        else:
                            driver.request_next_phase()

                driver = Driver(f, SolveLog(echo=False), observer=observe)
                driver._prepare("MINIMIZE", x)
                driver._save_baseline(x)
                population = np.tile(dropped, (4 * len(x), 1))
                # No pass/fail floor: with it, a recipe scoring under 0.02
                # passes even a 1e-9 limit (the 2026-11-20 LEAFY-100 layer,
                # M 0.013), and the reject case never rejects.
                with patch.object(solver, "MAX_GENERATIONS", 4), \
                        patch.object(solver, "_seed_population", return_value=population), \
                        patch.object(model, "PASS_FAIL_THRESHOLD_FLOOR", 0.0):
                    best, reason = driver._search(
                        x, PhaseConfig("MINIMIZE", population=4, hard_limits=True), 163)
                restored = driver._load_baseline(best)
                self.assertEqual(driver._minimize_bitmask, f.bitmask(initial.doses))
                if passed:
                    self.assertEqual(reason, "next phase")
                    self.assertFalse(driver._minimize_buffer_active)
                    assert driver._baseline is not None
                    self.assertEqual(driver._baseline[f.buffer_total_product.name], 0.0)
                    self.assertEqual(restored[total_slot], 0.0)
                    self.assertEqual(len(ticks), 2)
                    self.assertEqual(f.parameters()["Bounce_Mode"], 1)
                    self.assertEqual(f.parameters()["Bounce_Max"], f.count_active(trial.doses))
                    self.assertEqual(sum(line.startswith("MIN:") and line.endswith("*")
                                         for line in driver.log.entries), 1)
                    # Returning to the previous total state is a new trial,
                    # not a loop onto the accepted zero-total baseline.
                    assert driver._monitor is not None
                    self.assertEqual(driver._minimize_react(x, initial, driver._monitor), "reacted")
                    positive = list(x)
                    positive[total_slot] *= 2
                    self.assertIsNone(driver._minimize_react(
                        positive, f.evaluate(positive), driver._monitor))
                    self.assertEqual(driver._minimize_react(dropped, trial, driver._monitor), "loop")
                else:
                    self.assertEqual(reason, "next step")
                    self.assertTrue(driver._minimize_buffer_active)
                    self.assertEqual(restored, x)
                    self.assertEqual(len(ticks), 1)


if __name__ == "__main__":
    unittest.main()
