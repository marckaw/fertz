"""Offline slope-stop contracts; no search. Run: python3 test_slope.py."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from typing import cast

from fertz.paths import data_dir
from fertz import Formulation
from fertz import solver
from fertz.recipes import resolve_chain
from fertz.solver import ConvergenceMonitor, Driver, SolveLog, _ScoreTrend


ROOT = Path(__file__).parent


def trend(points):
    result = _ScoreTrend()
    for t, score in points:
        result.observe(t, score)
    return result


# Evaluations per second at which the original's second thresholds were converted.
LEGACY_RATE = 2000.0

class SlopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = Formulation.load(data_dir(), overrides=resolve_chain(data_dir(), "LEAFY-100"))
        cls.result = cls.f.evaluate(cls.f.initial_vector())

    def test_linear_rates_with_irregular_cadence_and_negative_scores(self):
        for sign in (-1, 1):
            for times in ([0, .01, .02, 1, 2, 4, 10, 31, 40],
                          [i / 10 for i in range(401)]):
                r = trend([(t, -100 + sign * 2 * t) for t in times])
                self.assertAlmostEqual(r.average, -sign * 2, places=11)
                self.assertAlmostEqual(r.recent, -sign * 2, places=11)

    def test_densifying_same_curve_does_not_change_time_weight(self):
        sparse = [(0, 10), (2, 10), (3, 8), (8, 8), (20, 5), (40, 5)]
        dense = []
        for (t0, s0), (t1, s1) in zip(sparse, sparse[1:]):
            # Deliberately add many more observations in the first segment.
            n = 500 if t0 == 0 else 10
            dense.extend((t0 + (t1-t0)*i/n, s0 + (s1-s0)*i/n) for i in range(n))
        dense.append(sparse[-1])
        a, b = trend(sparse), trend(dense)
        self.assertAlmostEqual(a.average, b.average, places=11)
        self.assertAlmostEqual(a.recent, b.recent, places=11)

    def test_spike_rejected_including_at_newest_endpoint(self):
        # A brief spike, of either sign, must not create progress/worsening
        # on a plateau or distort an established linear trend.
        for drift in (0, -.1):
            for position in (15, 30):
                for amplitude in (-1000, 1000):
                    points = [(i/20, 100 + drift*i/20 +
                               (amplitude if i == position*20 else 0))
                              for i in range(601)]
                    r = trend(points)
                    self.assertAlmostEqual(r.average, -drift, places=9)
                    self.assertAlmostEqual(r.recent, -drift, places=9)

    def test_step_then_plateau_decays_and_windows_diverge(self):
        points = [(i/10, 10 if i < 100 else 8) for i in range(201)]
        r = trend(points)
        self.assertGreater(r.average, 0)
        self.assertEqual(r.recent, 0)
        for i in range(201, 411):
            r.observe(i/10, 8)
        self.assertEqual((r.average, r.recent), (0, 0))

    def test_readiness_duplicates_reset_and_clock_rollback(self):
        r = trend([(0, 10), (.9, 9)])
        self.assertFalse(r.ready)
        r.observe(.9, 9)
        self.assertEqual(len(r.samples), 2)
        r.observe(1, 9)
        self.assertTrue(r.ready)
        r.reset(1, 1000)
        self.assertFalse(r.ready)
        r.observe(2, 1000)
        self.assertEqual((r.average, r.recent), (0, 0))
        r.observe(0, 100)
        self.assertFalse(r.ready)
        self.assertEqual(list(r.samples), [(0, 100)])

    def test_small_improvement_during_hold_does_not_change_stopping(self):
        now = [0.0]
        m = ConvergenceMonitor("MINIMIZE", self.f, 60, 30, clock_source=lambda: now[0])
        m.seed(self.result)
        for i in range(1, 101):
            now[0] = i / 10
            m.observe(replace(self.result, quality=self.result.quality - i*1e-8))
        self.assertTrue(m.has_slope)
        self.assertGreater(m.slope_current, 0)
        self.assertTrue(m.initial_hold)
        self.assertEqual(m.last_change, 0)
        self.assertEqual(m.last_score, abs(self.result.score))
        self.assertEqual(m.finished(), (False, ""))
        m.reset(replace(self.result, shapers_external=1000), patience=18)
        self.assertFalse(m.has_slope)
        self.assertTrue(m.initial_hold)
        self.assertEqual(m.start_model, abs(self.result.model))
        now[0] += 1
        m.observe(replace(self.result, shapers_external=1000))
        self.assertEqual(m.slope, 0)

    def test_monitor_uses_signed_score_and_excludes_old_objective_at_reset(self):
        now = [0.0]
        m = ConvergenceMonitor("INITIAL", self.f, 60, 60, clock_source=lambda: now[0])
        negative = replace(self.result, quality=-10, nudges=0,
                           shapers_internal=0, shapers_external=0)
        m.seed(negative)
        now[0] = 2
        m.observe(replace(negative, quality=-12))
        self.assertAlmostEqual(m.slope, 1)
        m.reset(replace(negative, quality=1000))  # result from old weights
        now[0] = 3
        m.observe(replace(negative, quality=-100))  # new objective baseline
        self.assertFalse(m.has_slope)
        now[0] = 4
        m.observe(replace(negative, quality=-100))
        self.assertTrue(m.has_slope)
        self.assertEqual((m.slope, m.slope_current), (0, 0))

    def test_chart_breaks_lines_during_reset_warmup_and_phase_change(self):
        from types import SimpleNamespace
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QColor
        from fertz_gui.progress_chart import _RateCanvas

        class Painter:
            def setPen(self, pen):
                pass

            def drawPath(self, path):
                self.path = path

        samples = [SimpleNamespace(elapsed=i, slope_ready=ready, phase=phase, slope=rate)
                   for i, (ready, phase, rate) in enumerate([
                       (True, "INITIAL", 1), (True, "INITIAL", -1),
                       (False, "INITIAL", 0), (True, "INITIAL", 1),
                       (True, "INITIAL", 2), (True, "LIMITS", -2),
                       (True, "LIMITS", -1)])]
        painter = Painter()
        _RateCanvas._draw_series(cast(_RateCanvas, None), painter, QRectF(0, 0, 100, 100), samples,
                                lambda s: s.slope, 0, 6, -2, 4,
                                QColor("blue"), Qt.PenStyle.SolidLine)
        self.assertEqual(painter.path.elementCount(), 6)
        self.assertEqual(sum(painter.path.elementAt(i).isMoveTo() for i in range(6)), 3)

    def test_capture_cap_stops_worker_without_a_qt_event_loop(self):
        import threading
        from types import SimpleNamespace
        from instrument_slope import _arm_cap

        stopped, done = threading.Event(), threading.Event()
        events = []
        worker = SimpleNamespace(request_stop=stopped.set)
        trace = SimpleNamespace(state=lambda: {},
                                record=lambda event, **fields: events.append((event, fields)))
        timer = _arm_cap(.01, worker, done, trace)
        try:
            self.assertTrue(stopped.wait(.5))
            self.assertEqual(events, [("cap_stop", {"source": "worker-watchdog"})])
        finally:
            timer.cancel()
            timer.join(.5)
        stopped.clear()
        done.set()
        timer = _arm_cap(0, worker, done, trace)
        timer.join(.5)
        self.assertFalse(stopped.is_set())
        self.assertEqual(len(events), 1)

    def test_capture_journal_survives_abrupt_exit_with_concurrent_writers(self):
        import subprocess
        import sys
        import tempfile

        script = """
import os, sys, threading
from pathlib import Path
from instrument_slope import Trace
trace = Trace(Path(sys.argv[1]))
def record(worker):
    for sample in range(50):
        trace.record('observe', worker=worker, sample=sample)
threads = [threading.Thread(target=record, args=(i,)) for i in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
trace.record('screenshot', file='live.png', tick=150, label='rate cur 1.0000')
os._exit(17)  # no Python cleanup or final evidence writer
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            result = subprocess.run([sys.executable, "-c", script, str(path)], cwd=ROOT)
            self.assertEqual(result.returncode, 17)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 151)
        self.assertEqual(len({(r["worker"], r["sample"]) for r in rows[:-1]}), 150)
        self.assertEqual(rows[-1]["tick"], 150)
        self.assertEqual([r["wall_s"] for r in rows], sorted(r["wall_s"] for r in rows))

    def test_capture_stack_sampler_without_qt_delivery(self):
        import io
        import tempfile
        import threading
        from instrument_slope import Trace, _arm_stack_sampler

        with tempfile.TemporaryDirectory() as tmp:
            trace = Trace(Path(tmp) / "events.jsonl")
            stopped = threading.Event()
            sampled = threading.Event()
            output = io.StringIO()
            record = trace.record

            def mark_sample(event, **fields):
                row = record(event, **fields)
                sampled.set()
                return row

            with patch.object(trace, "record", mark_sample):
                sampler = _arm_stack_sampler(.01, stopped, trace, output)
                try:
                    self.assertTrue(sampled.wait(1))
                finally:
                    stopped.set()
                    sampler.join(1)
                    trace.close()
            self.assertFalse(sampler.is_alive())
            self.assertIn("Thread sample wall_s=", output.getvalue())
            self.assertIn("unix_s=", output.getvalue())
            self.assertIn("test_capture_stack_sampler_without_qt_delivery", output.getvalue())

    def test_driver_pause_freezes_trend_and_resumes_on_active_axis(self):
        now = [1000.0]
        with patch.object(solver.time, "time", lambda: now[0]):
            d = Driver(self.f, SolveLog(echo=False))
            m = ConvergenceMonitor("INITIAL", self.f, 60, 60, clock_source=d._active_now)
            m.seed(self.result)
            now[0] += 2
            improved = replace(self.result, quality=self.result.quality - 1e-5)
            m.observe(improved)
            before = (m.slope, m.slope_current, m.elapsed, m.finished())
            with d._control:
                d._paused = True
                d._pause_started = now[0]
            now[0] += 120
            self.assertEqual((m.slope, m.slope_current, m.elapsed, m.finished()), before)
            d.request_resume()
            m.observe(improved)  # duplicate active timestamp has no extra weight
            self.assertEqual((m.slope, m.slope_current), before[:2])
            now[0] += 1
            m.observe(replace(improved, quality=improved.quality - 5e-6))
            self.assertAlmostEqual(m.slope, 5e-6, places=12)

    def test_saved_stopping_states_and_decisions_are_unchanged(self):
        # Replay every exact old observe/reset/finished timestamp against the
        # real monitor, retaining the convergence significant figures and all stopping gates.
        for capture in ("slope-baseline-2026-10-07", "slope-initial-2026-10-07"):
            rows = [json.loads(line) for line in
                    (ROOT / "tests/fixtures" / f"{capture}-events.jsonl").read_text().splitlines()]
            first_check = next(r for r in rows if r["event"] == "finished_check")
            now = [first_check["started"]]
            m = ConvergenceMonitor("MINIMIZE" if "baseline" in capture else "INITIAL",
                                   self.f, solver.INITIAL_HOLD_EVALUATIONS,
                                   solver.PHASE_PATIENCE["MINIMIZE" if "baseline" in capture else "INITIAL"],
                                   clock_source=lambda: now[0],
                                   # The captures decided on active seconds;
                                   # thresholds are evaluations now,
                                   # so replay the clock at the conversion
                                   # rate the constants were converted at.
                                   work_source=lambda: now[0] * LEGACY_RATE)
            # Both captures start from the saved recipe under their phase
            # objective; recover model/score seed from the significant baseline.
            seed = replace(self.result, quality=first_check["start_model"], nudges=0,
                           shapers_internal=0,
                           shapers_external=0)
            # Initial MINIMIZE adds an external phase shaper. First raw score
            # is unchanged from seed in these baseline captures.
            seed = replace(seed, shapers_external=next(r["score"] for r in rows
                                                       if r["event"] == "observe") - seed.model)
            m.seed(seed)
            for row in rows:
                if row["event"] in {"observe", "reset"}:
                    now[0] = row.get("active_timestamp", row.get("started"))
                    result = replace(seed, quality=row["model"],
                                     shapers_external=row["score"]-row["model"])
                    if row["event"] == "reset":
                        m.reset(result, row["patience"] * LEGACY_RATE)
                    else:
                        m.observe(result)
                        for key in ("initial_hold", "full_changed", "started", "last_change"):
                            self.assertEqual(getattr(m, key), row[key], (capture, row["sample"], key))
                elif row["event"] == "finished_check":
                    now[0] = row["active_timestamp"]
                    self.assertEqual(m.finished(), (row["done"], row["reason"]))


if __name__ == "__main__":
    unittest.main()
