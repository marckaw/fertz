"""Bounded, serial LIVE GUI evidence for #105/#103; no policy changes.

python3 instrument_slope.py --out /tmp/slope-baseline
Requires the real desktop display (refuses offscreen/minimal). Uses a
temporary data copy, production MainWindow/SolveWorker/Driver, and Stop at
the observation cap. JSONL events join observe -> push -> take -> display.
No second solve is launched. Do not run while another search is active.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import faulthandler
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from unittest.mock import patch

import numpy as np
import PySide6
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
import pymoo

from fertz import paths, solver
from fertz_gui import app as gui
from fertz_gui.widgets import configure_qt_platform
from fertz_gui.worker import ProgressMailbox, SolveWorker


ROOT = Path(__file__).resolve().parent


def _arm_cap(delay, worker, search_done, trace):
    """Request Stop from a watchdog, independently of Qt event delivery."""
    def stop_at_cap():
        if not search_done.is_set():
            trace.record("cap_stop", source="worker-watchdog", **trace.state())
            # Pure Python flag/control method; no QWidget access here.
            worker.request_stop()

    watchdog = threading.Timer(max(0, delay), stop_at_cap)
    watchdog.daemon = True
    watchdog.start()
    return watchdog


def _arm_stack_sampler(interval, stopped, trace, thread_log):
    """Hold Python frame references under the GIL, independent of Qt delivery.

    The native dump_traceback_later watchdog crashed inside
    _Py_DumpTracebackThreads on this Python/Qt build; do not use it here.
    """
    def sample():
        while not stopped.wait(interval):
            row = trace.record("thread_dump")
            thread_log.write(
                f"Thread sample wall_s={row['wall_s']:.6f} unix_s={row['unix_s']:.6f}\n")
            for ident, frame in sys._current_frames().items():
                thread_log.write(f"Thread {ident:#x} (oldest call first):\n")
                traceback.print_stack(frame, file=thread_log)
            thread_log.flush()

    sampler = threading.Thread(target=sample, name="slope-stack-sampler", daemon=True)
    sampler.start()
    return sampler


class Trace:
    def __init__(self, path: Path):
        self.events = []
        # Every complete row survives an abrupt process exit. Serialize the
        # worker/watchdog/GUI writers so JSONL cannot interleave.
        self.journal = path.open("x", buffering=1)
        self.lock = threading.Lock()
        self.origin = time.perf_counter()
        self.driver = None
        self.algorithm = None
        self.category = "search"
        self.counts = {"objective": 0, "parent_refresh": 0, "scalar": 0,
                       "batch": 0, "generations": 0}
        self.sample = 0
        self.reset = 0
        self.tick = 0
        self.tick_metadata = {}
        self.taken = {}
        self.cost = 0.0

    def record(self, event, **fields):
        start = time.perf_counter()
        with self.lock:
            now = time.perf_counter()
            row = {"event": event, "wall_s": now - self.origin,
                   "unix_s": time.time(), **fields}
            self.journal.write(json.dumps(row, allow_nan=False) + "\n")
            self.events.append(row)
            self.cost += time.perf_counter() - start
        return row

    def close(self):
        self.journal.close()

    def state(self):
        return {**self.counts,
                "pymoo_n_eval": (self.algorithm.evaluator.n_eval
                                  if self.algorithm is not None else 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipe", default="LEAFY-100")
    parser.add_argument("--phase", choices=solver.PHASES, default="MINIMIZE")
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--seed", type=int, default=105)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error("observation cap must be in (0, 600] seconds")
    args.out.mkdir(parents=True, exist_ok=False)
    configure_qt_platform()
    app = QApplication([])
    if app.platformName() in {"offscreen", "minimal", "vnc"}:
        raise RuntimeError("A live desktop display is required")
    trace = Trace(args.out / "events.jsonl")
    search_done = threading.Event()
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "recipe": args.recipe, "phase": args.phase, "seed": args.seed,
        "cap_seconds": args.seconds, "poll_ms": 400,
        "cap_source": "worker-watchdog",
        "capture_complete": False,
        "event_storage": "line-buffered-journal",
        "thread_sampler": "python-frames-with-gil",
        "platform": platform.platform(), "qt_platform": app.platformName(),
        "python": platform.python_version(), "pyside": PySide6.__version__,
        "pymoo": pymoo.__version__, "numpy": np.__version__,
        "cpu": next((line.split(":", 1)[1].strip() for line in
                     Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), "unknown"),
        "policy": {"slope_algorithm": "time-binned-median-v1",
                   "reset_baseline": "first-observation",
                   "slope_seconds": solver.SLOPE_WINDOW,
                   "recent_seconds": solver.SLOPE_RECENT_WINDOW,
                   "warmup_seconds": solver.SLOPE_MIN_SECONDS,
                   "bins": solver.SLOPE_BINS,
                   "patience": solver.PHASE_PATIENCE[args.phase],
                   "hold": solver.INITIAL_HOLD_EVALUATIONS,
                   "threshold_unit": "evaluations",
                   "stalled": solver.STEP_TIMEOUT_STALLED,
                   "progressing": solver.STEP_TIMEOUT_PROGRESSING},
    }
    # Persist provenance before any search, even if native code later crashes.
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    observe = solver.ConvergenceMonitor.observe
    seed_monitor = solver.ConvergenceMonitor.seed
    reset = solver.ConvergenceMonitor.reset
    finished = solver.ConvergenceMonitor.finished
    objective = solver.Driver.objective
    objective_batch = solver.Driver.objective_batch
    refresh = solver.Driver._refresh_population_fitness
    search = solver.Driver._search
    push, take = ProgressMailbox.push, ProgressMailbox.take

    def seeded(monitor, result):
        seed_monitor(monitor, result)
        trace.record("seed", active_timestamp=monitor._slope_samples[-1][0],
                     score=result.score, model=result.model)

    def observed(monitor, result):
        # Capture the exact timestamp consumed by production observe().
        clock = monitor._clock
        timestamps = []
        def capture_clock():
            now = clock()
            timestamps.append(now)
            return now
        monitor._clock = capture_clock
        try:
            observe(monitor, result)
        finally:
            monitor._clock = clock
        trace.sample += 1
        samples = monitor._slope_samples
        trace.record("observe", sample=trace.sample, reset=trace.reset,
                     active_timestamp=timestamps[0], score=result.score,
                     model=result.model, slope=monitor.slope,
                     slope_current=monitor.slope_current,
                     ready=monitor.has_slope, sampled=bool(
                         samples and samples[-1][0] == timestamps[0]),
                     window_s=(samples[-1][0] - samples[0][0]
                               if samples else 0),
                     window_len=len(samples), initial_hold=monitor.initial_hold,
                     full_changed=monitor.full_changed, started=monitor.started,
                     last_change=monitor.last_change, **trace.state())

    def reset_monitor(monitor, result, patience=None):
        reset(monitor, result, patience)
        trace.reset += 1
        trace.record("reset", reset=trace.reset, score=result.score,
                     active_timestamp=monitor.started,
                     model=result.model, patience=monitor.patience,
                     started=monitor.started, **trace.state())

    def check_finished(monitor):
        decision = finished(monitor)
        trace.record("finished_check", sample=trace.sample, reset=trace.reset,
                     done=decision[0], reason=decision[1],
                     active_timestamp=monitor._clock(), started=monitor.started,
                     last_change=monitor.last_change, patience=monitor.patience,
                     initial_hold=monitor.initial_hold,
                     full_changed=monitor.full_changed,
                     start_model=monitor.start_model,
                     last_model=monitor.last_model, **trace.state())
        return decision

    def scalar(driver, vector):
        trace.counts["objective"] += 1
        trace.counts["scalar"] += 1
        if trace.category == "parent_refresh":
            trace.counts["parent_refresh"] += 1
        return objective(driver, vector)

    def batch(driver, vectors):
        count = len(vectors)
        trace.counts["objective"] += count
        trace.counts["batch"] += count
        if trace.category == "parent_refresh":
            trace.counts["parent_refresh"] += count
        return objective_batch(driver, vectors)

    def refresh_parents(driver, algorithm, problem):
        trace.algorithm = algorithm
        before = trace.counts["objective"]
        trace.category = "parent_refresh"
        try:
            refresh(driver, algorithm, problem)
        finally:
            trace.category = "search"
        if trace.counts["objective"] != before:
            trace.record("parent_refresh", evaluations=
                         trace.counts["objective"] - before, **trace.state())

    class CountedDE(solver.DE):
        def tell(self, *a, **kw):
            result = super().tell(*a, **kw)
            trace.counts["generations"] += 1
            trace.record("generation", **trace.state())
            return result

    def run_search(driver, vector, config, seed):
        trace.driver = driver
        trace.record("search_start", phase=config.name, dimensions=len(vector),
                     population=config.population * len(vector), **trace.state())
        best, reason = search(driver, vector, config, seed)
        trace.record("search_end", reason=reason, **trace.state())
        search_done.set()
        return best, reason

    def pushed(mailbox, progress):
        trace.tick += 1
        info = trace.record("push", tick=trace.tick, sample=trace.sample,
                            reset=trace.reset, kind=progress.kind,
                            generation=progress.generation, phase=progress.phase,
                            elapsed=progress.elapsed, score=progress.result.score,
                            slope=progress.slope, slope_current=progress.slope_current,
                            ready=progress.slope_ready, **trace.state())
        trace.tick_metadata[id(progress)] = info
        push(mailbox, progress)

    def taken(mailbox):
        progress = take(mailbox)
        if progress is not None:
            trace.taken = trace.tick_metadata.pop(id(progress))
            trace.record("take", tick=trace.taken["tick"],
                         sample=trace.taken["sample"])
        return progress

    class SeededWorker(SolveWorker):
        def __init__(self, formulation, seed, *a, **kw):
            super().__init__(formulation, args.seed, *a, **kw)

    class ObservedWindow(gui.MainWindow):
        def _update_status(self):
            super()._update_status()
            snapshot = self.session.snapshot
            if self._solving and snapshot is not None and trace.taken:
                trace.record("display", tick=trace.taken["tick"],
                             sample=trace.taken["sample"],
                             generation=snapshot.generation,
                             score=snapshot.result.score, slope=snapshot.slope,
                             slope_current=snapshot.slope_current,
                             ready=snapshot.slope_ready,
                             label=self.status_label.text())

        def closeEvent(self, event):
            if self._active_worker() is not None:
                self._stop_solve()
                event.ignore()
            else:
                super().closeEvent(event)

    with tempfile.TemporaryDirectory(prefix="fertz-slope-") as tmp:
        data = Path(tmp) / "data"
        shutil.copytree(paths.data_dir(), data)
        with patch.dict(os.environ, {"FERTZ_DATA_DIR": str(data)}), \
                patch.object(gui, "SolveWorker", SeededWorker), \
                patch.object(solver, "DE", CountedDE), \
                patch.object(solver.Driver, "objective", scalar), \
                patch.object(solver.Driver, "objective_batch", batch), \
                patch.object(solver.Driver, "_refresh_population_fitness", refresh_parents), \
                patch.object(solver.Driver, "_search", run_search), \
                patch.object(solver.ConvergenceMonitor, "observe", observed), \
                patch.object(solver.ConvergenceMonitor, "seed", seeded), \
                patch.object(solver.ConvergenceMonitor, "reset", reset_monitor), \
                patch.object(solver.ConvergenceMonitor, "finished", check_finished), \
                patch.object(ProgressMailbox, "push", pushed), \
                patch.object(ProgressMailbox, "take", taken):
            window = ObservedWindow()
            window.recipe_combo.setCurrentIndex(window.recipe_combo.findData(args.recipe))
            window._load_selected_recipe()
            for phase, check in window.phase_checks.items():
                check.setChecked(phase == args.phase)
            window.live_check.setChecked(True)
            window.live_interval_spin.setValue(400)
            window.tabs.setCurrentIndex(0)  # explicitly capture the rate chart
            window.tabs.currentChanged.connect(lambda index: trace.record(
                "tab_change", index=index, title=window.tabs.tabText(index)))
            trace.record("tab_state", index=window.tabs.currentIndex(),
                         title=window.tabs.tabText(window.tabs.currentIndex()))
            window.showMaximized()
            timer = QTimer()
            timer.setInterval(250)
            captures = [10, 40, 85]
            launched = False
            launch_time = 0.0
            watchdog = None

            def capture(label):
                try:
                    capture_start = time.perf_counter() - trace.origin
                    capture_tick = trace.taken.get("tick")
                    capture_label = window.status_label.text()
                    trace.record("screenshot_start", file=f"{label}.png",
                                 label=capture_label, tick=capture_tick,
                                 capture_start_s=capture_start,
                                 tab=window.tabs.tabText(window.tabs.currentIndex()))
                    # Qt's screen.grabWindow returns black on this WSLg build.
                    # XGetImage via xwd reads the actual mapped X11 surface.
                    if app.platformName() == "xcb":
                        dump = subprocess.check_output([
                            "xwd", "-id", str(int(window.winId())), "-silent"], timeout=5)
                        header = struct.unpack(">25I", dump[:100])
                        size, width, height = header[0], header[4], header[5]
                        order, bpp, stride, colors = header[7], header[11], header[12], header[19]
                        if order != 0 or bpp != 32 or header[14:17] != (0xff0000, 0xff00, 0xff):
                            raise RuntimeError("Unsupported XWD pixel format")
                        pixels = dump[size + 12 * colors:]
                        picture = QImage(pixels, width, height, stride,
                                         QImage.Format.Format_RGB32).copy()
                    else:
                        picture = window.screen().grabWindow(int(window.winId())).toImage()
                    if picture.isNull():
                        raise RuntimeError("Live window screenshot failed")
                    path = args.out / f"{label}.png"
                    if not picture.save(str(path)):
                        raise RuntimeError("Screenshot save failed")
                    trace.record("screenshot", file=path.name,
                                 label=capture_label, tick=capture_tick,
                                 capture_start_s=capture_start)
                except Exception as exc:
                    trace.record("screenshot_error", file=f"{label}.png",
                                 error=f"{type(exc).__name__}: {exc}")

            def launch():
                nonlocal launched, launch_time, watchdog
                launched = True
                launch_time = time.perf_counter()
                trace.record("launch")
                window._run(evaluate_only=False)
                worker = window.worker
                assert worker is not None

                watchdog = _arm_cap(
                    args.seconds - (time.perf_counter() - launch_time),
                    worker, search_done, trace)

            def poll():
                if not launched:
                    return
                elapsed = time.perf_counter() - launch_time
                if captures and elapsed >= captures[0] and not search_done.is_set():
                    capture(f"live-{captures.pop(0):02d}s")
                if not window._solving and window._active_worker() is None:
                    capture("finished")
                    timer.stop()
                    app.quit()

            QTimer.singleShot(500, launch)
            timer.timeout.connect(poll)
            timer.start()
            # Python sampler and Stop watchdog are independent of Qt polling.
            # A GIL-blocking native call can delay both; timestamps expose it.
            with (args.out / "threads.log").open("w") as thread_log:
                sampler_stopped = threading.Event()
                sampler = _arm_stack_sampler(20, sampler_stopped, trace, thread_log)
                faulthandler.enable(file=thread_log, all_threads=False)
                try:
                    app.exec()
                finally:
                    sampler_stopped.set()
                    sampler.join()
                    faulthandler.disable()
                    if watchdog is not None:
                        watchdog.cancel()
                        watchdog.join()
            metadata.update(counts=trace.state(), recorder_seconds=trace.cost,
                            capture_complete=True,
                            stop_requested=any(r["event"] == "cap_stop" for r in trace.events),
                            final_status=window.status_label.text())
            assert window.worker is not None and window.worker.driver is not None
            (args.out / "solve.log").write_text(str(window.worker.driver.log) + "\n")
            window.close()
    trace.close()
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
