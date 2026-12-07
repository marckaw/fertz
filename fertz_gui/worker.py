"""
Runs one solve, or one evaluation, off the UI thread.

A QThread subclass with run() overridden, the log pane's progress inferred
by polling a plain list under the GIL. A second, independent mailbox
(ProgressMailbox) carries streamed per-generation Progress ticks the same
way -- see its own docstring.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from fertz import Driver, Formulation, Progress, SolveLog
from fertz.recipes import (resolve_chain, solved_result_overrides,
                           write_override_layer, write_solved_snapshot)
from fertz.solver import PHASES


class ProgressMailbox:
    """Latest-wins single slot, written by the solver thread's observer
    callback, read by a GUI timer -- the same plain-attribute-under-the-GIL
    idiom SolveLog.entries already uses. No queue, no lock: a fast solver
    generation rate just overwrites `_latest` before the GUI timer gets
    around to reading it, so nothing ever builds up and there is no
    backpressure on the solver."""

    def __init__(self) -> None:
        self._latest: Progress | None = None

    def push(self, progress: Progress) -> None:
        """Solver thread."""
        self._latest = progress

    def take(self) -> Progress | None:
        """GUI thread. Returns the latest tick since the last call, or None
        if nothing new arrived -- that None is the throttle."""
        latest, self._latest = self._latest, None
        return latest


class SolveWorker(QThread):
    """Runs one solve (or a single evaluation) off the UI thread."""

    succeeded = Signal(object, object)   # Result, SolveLog | None
    failed = Signal(str)

    def __init__(self, formulation: Formulation,
                 seed: int | None, evaluate_only: bool,
                 phases: tuple[str, ...] = PHASES,
                 name: str | None = None):
        super().__init__()
        self.formulation = formulation
        self.seed = seed
        self.evaluate_only = evaluate_only
        self.phases = phases
        self.name = name
        """Driver's own log-only SHEET: label (issue #61) -- app.py passes
        session.chain_key(), the closest thing to VBA's FormulaName a
        session has (a named recipe or a custom Advanced-section
        combination alike)."""
        """Which of PHASES to actually run -- M7's Console phase checklist.
        Ignored when evaluate_only (a plain evaluate has no phases at all).
        Defaults to every phase, matching the rail's existing Solve
        button's behavior exactly."""
        self.driver: Driver | None = None   # polled by the log timer
        self.stop_requested = False         # set before self.driver exists
        self.next_step_requested = False    # set before self.driver exists
        self.next_phase_requested = False   # set before self.driver exists
        self.pause_requested = False        # persists until explicit resume
        self.mailbox = ProgressMailbox()

    def request_stop(self) -> None:
        """
        Called from the GUI thread. Closes the race where Stop is clicked
        before run() has constructed self.driver yet: stop_requested is
        checked once run() does construct one. Once self.driver exists,
        forwards straight to Driver.request_stop() -- see that method's
        docstring for the full VBA mapping (btnLetsStop_Click / LetsStop).
        """
        self.stop_requested = True
        if self.driver is not None:
            self.driver.request_stop()

    def request_next_step(self) -> None:
        """Same race-closing shape as request_stop, forwarding to
        Driver.request_next_step() (M7.1) -- the Console's NEXT STEP
        button. Harmless if pressed with no driver yet, or during a phase
        with no ladder: Driver.request_next_step() docstring covers both."""
        self.next_step_requested = True
        if self.driver is not None:
            self.driver.request_next_step()

    def request_next_phase(self) -> None:
        """Race-closing forwarder for the Console's whole-phase advance."""
        self.next_phase_requested = True
        if self.driver is not None:
            self.driver.request_next_phase()

    def request_pause(self) -> None:
        """Pause the pending or active solve until request_resume()."""
        self.pause_requested = True
        if self.driver is not None:
            self.driver.request_pause()

    def request_resume(self) -> None:
        """Resume the pending or active solve, cancelling a queued pause."""
        self.pause_requested = False
        if self.driver is not None:
            self.driver.request_resume()

    def run(self) -> None:
        try:
            if self.evaluate_only:
                result = self.formulation.evaluate(
                    self.formulation.initial_vector(), breakdown=True)
                self.succeeded.emit(result, None)
                return
            self.driver = Driver(self.formulation, SolveLog(echo=False),
                                 observer=self.mailbox.push, name=self.name)
            if self.stop_requested:   # Stop arrived before self.driver did
                self.driver.request_stop()
            if self.next_step_requested:  # ditto, for NEXT STEP
                self.driver.request_next_step()
            if self.next_phase_requested:
                self.driver.request_next_phase()
            if self.pause_requested:
                self.driver.request_pause()
            # breakdown=True only affects run()'s own final (END) evaluate --
            # see Driver.run's docstring for why that has to happen inside
            # it rather than via a re-evaluate here afterward (score is
            # measured against reporting weights run() only holds
            # transiently). Every per-generation evaluate the search itself
            # runs stays breakdown=False, untouched.
            result = self.driver.run(
                phases=self.phases, seed=self.seed, breakdown=True)
            self.succeeded.emit(result, self.driver.log)
        except Exception as exc:  # surfaced in the UI, not a stack trace
            self.failed.emit(str(exc))


def _solved_layer_name(name: str, suffix: str) -> str:
    """<name>-SOLVED, or <name>-<suffix>-SOLVED when a tracking suffix is
    given (M7.6). The suffix is spliced in *before* -SOLVED rather than
    appended to `name` itself: resolve_chain() splits a recipe name on "-"
    into real layer tokens, so a suffixed compound name would not resolve
    -- only the residual *file* a save targets changes, never the name a
    saved recipe is loaded by. Still always ends in "-SOLVED" so
    write_override_layer's issue #47 proportion-leak guard passes it
    without force_proportion, the same as the canonical residual."""
    suffix = suffix.strip().strip("-")
    return f"{name}-{suffix}-SOLVED" if suffix else f"{name}-SOLVED"


class BatchWorker(QThread):
    """Solves several saved recipes one after another (M7.4's Console
    recipe-batch checklist -- "for batching", the user's own term for it) --
    the GUI-side analogue of solve_all_recipes.py, streamed one recipe at a
    time instead of dumped to a file at the end.

    Deliberately one Driver alive at a time, always: recipes are solved in
    a plain for-loop on this single QThread, never spawned concurrently --
    CLAUDE.md's concurrent-solves rule binds a batch exactly the way it
    binds two separate SolveWorkers, and a for-loop is the simplest way to
    make "at most one" true by construction rather than by discipline.

    Never touches Session itself -- results are reported purely through
    signals, the same way solve_all_recipes.py prints as it goes and the
    same way SolveWorker never touches Session either; app.py's handlers
    decide what the display does with a result. M7.6 closed the
    "recovering a specific batch result" deferral for exactly the case
    the user asked for -- a Stop-interrupted recipe's partial Result is handed
    back via recipe_finished's `interrupted` flag so app.py can display it
    for a manual save decision. Recovering an arbitrary *completed* recipe
    from a multi-recipe batch after the fact remains out of scope; a clean
    completion is reported by log line (plus an auto-save when
    `save_results` is set) exactly as before.

    `save_results`/`suffix` (M7.6): when `save_results` is True, a recipe
    that completes *cleanly* (Stop was not in effect when its solve
    concluded) has its result written into its own resolved recipe --
    `<name>-SOLVED.json`, or `<name>-<suffix>-SOLVED.json` when `suffix` is
    given for tracking purposes that don't correspond to a real layer
    definition (see _solved_layer_name). An interrupted recipe is never
    auto-saved even when `save_results` is set -- the user's own call: the user
    wants to look at a stopped result before it's written anywhere."""

    recipe_started = Signal(str, int, int)              # name, index (1-based), total
    recipe_finished = Signal(str, object, object, object, float, bool)
    # name, Formulation, Result, SolveLog, elapsed, interrupted
    recipe_saved = Signal(str, str)                       # name, path written
    recipe_save_failed = Signal(str, str)                 # name, message
    recipe_failed = Signal(str, str, object)              # name, message, SolveLog | None
    all_finished = Signal()

    def __init__(self, data_dir: str, recipe_names: list[str],
                 phases: tuple[str, ...], product_edits: dict | None, *,
                 save_results: bool = False, suffix: str = ""):
        super().__init__()
        self.data_dir = data_dir
        self.recipe_names = list(recipe_names)
        self.phases = phases
        self.product_edits = product_edits
        # M12.3: no gallons/pH args -- each recipe solves at its own
        # chain-resolved Gallons/pH (see run()'s formulation.apply() below),
        # not one value forced uniformly across the whole batch.
        self.save_results = save_results
        self.suffix = suffix
        self.driver: Driver | None = None   # the in-flight recipe's Driver
        self.stop_requested = False
        self.pause_requested = False

    def request_stop(self) -> None:
        """Stops the whole batch, not just the in-flight recipe: forwards
        to the current Driver.request_stop() (that recipe still finishes
        and emits recipe_finished with its partial Result -- same contract
        as a single Console run's Stop), and no further recipe in the list
        is started afterward."""
        self.stop_requested = True
        if self.driver is not None:
            self.driver.request_stop()

    def request_next_step(self) -> None:
        """Forwards to whichever recipe is currently solving -- NEXT STEP
        during a batch acts on the in-flight recipe only, same as it would
        for a single Console run."""
        if self.driver is not None:
            self.driver.request_next_step()

    def request_next_phase(self) -> None:
        """Advance only the in-flight recipe's current phase.

        A batch has no meaningful phase between recipes, so a click during
        that tiny gap is intentionally ignored rather than carried into a
        different recipe.
        """
        if self.driver is not None:
            self.driver.request_next_phase()

    def request_pause(self) -> None:
        """Pause this batch, including a later recipe reached while paused."""
        self.pause_requested = True
        if self.driver is not None:
            self.driver.request_pause()

    def request_resume(self) -> None:
        """Resume the current recipe, or clear a pause before the next one."""
        self.pause_requested = False
        if self.driver is not None:
            self.driver.request_resume()

    def run(self) -> None:
        total = len(self.recipe_names)
        for index, name in enumerate(self.recipe_names, start=1):
            if self.stop_requested:
                break
            self.recipe_started.emit(name, index, total)
            # Reset per-recipe -- without this, a failure below before
            # Driver() is (re)constructed for THIS recipe (e.g.
            # resolve_chain/Formulation.load raising) would misattribute the
            # PREVIOUS recipe's still-referenced driver/log to this one's
            # failure (found while adding recipe_failed's log payload, M11).
            self.driver = None
            try:
                chain = resolve_chain(self.data_dir, name)
                # This recipe's own resolved Gallons/pH mirror into settings
                # automatically -- Formulation.load() itself does this now
                # (issue #63, fixed).
                formulation = Formulation.load(
                    self.data_dir, overrides=tuple(chain),
                    product_patch=self.product_edits or None)
                self.driver = Driver(formulation, SolveLog(echo=False),
                                     name=name)
                if self.stop_requested:  # Stop arrived between recipes
                    self.driver.request_stop()
                if self.pause_requested:
                    self.driver.request_pause()
                result = self.driver.run(phases=self.phases, breakdown=True)
                elapsed = self.driver.elapsed
                # True iff Stop had already been requested by the time this
                # specific recipe's solve concluded -- the one recipe
                # request_stop() actually cuts short (see its own
                # docstring); everything before it in the list already
                # finished clean, nothing after it ever starts.
                interrupted = self.stop_requested
                self.recipe_finished.emit(
                    name, formulation, result, self.driver.log, elapsed,
                    interrupted)
                if self.save_results and not interrupted:
                    try:
                        layer_name = _solved_layer_name(name, self.suffix)
                        overrides = solved_result_overrides(
                            formulation, result)
                        write_override_layer(
                            self.data_dir, layer_name, overrides,
                            merge=True)
                        # Fresh load of this recipe's chain with the layer
                        # just written (issue #196) -- the suffixed layer
                        # stands in for the canonical residual.
                        saved_chain = tuple(
                            token for token in chain
                            if not token.endswith("-SOLVED")) + (layer_name,)
                        write_solved_snapshot(
                            self.data_dir, layer_name.removesuffix("-SOLVED"),
                            chain=saved_chain,
                            product_patch=self.product_edits or None)
                        path = (Path(self.data_dir) / "overrides"
                                / f"{layer_name}.json")
                        self.recipe_saved.emit(name, str(path))
                    except Exception as exc:  # a save hiccup doesn't sink the batch
                        self.recipe_save_failed.emit(name, str(exc))
            except Exception as exc:  # one bad recipe doesn't sink the batch
                # M11 logging-parity audit: pass along whatever partial log
                # self.driver had accumulated before the exception (None if
                # it failed before Driver() was even constructed) -- a
                # mid-solve exception used to drop that detail entirely.
                log = self.driver.log if self.driver is not None else None
                self.recipe_failed.emit(name, str(exc), log)
        self.all_finished.emit()
