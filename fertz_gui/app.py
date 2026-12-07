"""
The window shell.

Assembles the persistent left rail (recipe/batch/run controls) and a tab
strip built entirely from the panel registry. This file knows about Qt
layout and about the worker thread; it does not know what a "nutrient" or a
"ratio block" is -- that knowledge lives in panels/, one file per concept, so
this file does not grow every time the workbench gains a new view.

The rail itself stays hand-built rather than registry-driven: it is a form,
not a grid, and the ColumnSpec/registry machinery exists for tabular data.
The named-recipe dropdown + Load landed in M4.1; Save as layer landed in
M4.4. M7 moved Evaluate/Solve/Stop out of the rail into a new Console tab
(hand-built the same way, for the same reason -- it needs the worker/
thread machinery only this file owns, which the registry's
`build(session)`-only panels never get) alongside the phase checklist,
NEXT STEP and recipe batching -- the user's call, made explicit via
AskUserQuestion during M7's planning: "this naturally groups with
evaluate/solve/stop" / "a new console panel for all makes sense". The rail
keeps configuration (recipe/ingredient/batch/live-update-interval); the
Console tab is where you actually run something.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QMargins, QObject, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QSplitter, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from fertz.solver import PHASES, SLOPE_DISPLAY_SCALE
from fertz.recipes import (
    SAVED_RECIPES, ProportionLeakError, chain_for_layers, resolve_chain,
    solved_result_overrides, write_override_layer, write_solved_snapshot,
)

from . import panels  # noqa: F401 -- import for its registration side effect
from .layers import discover_layers
from . import plantz_post
from .mixing_sheet import (mixing_sort_key, render_mixing_html,
                           render_snapshot_json, result_notes)
from .progress_chart import ProgressChartWidget
from .registry import ordered_panels
from .save_layer_dialog import SaveLayerDialog
from .session import Session
from .snapshot import Snapshot
from .widgets import ComboBox, configure_qt_platform, is_wslg, wslg_fill_rect
from .worker import BatchWorker, SolveWorker

LOG_POLL_MS = 200
"""How often the log timer reads Driver.log.entries. Independent of the
live-progress timer below -- this one paces the text-log tail and is
always on during a solve; the other is throttled/toggled separately."""

PROGRESS_POLL_MS_DEFAULT = 400
"""Default interval for the live-progress timer (worker.mailbox.take()).
User-adjustable via the rail's spinbox; the mailbox is latest-wins, so a
faster interval just means fewer dropped intermediate generations, not a
queue building up."""


def _percent_of_ideal(value: float, ideal) -> str:
    """M20.2 -- Quality_Ideal/Model_Ideal are None until the first completed
    solve's INITIAL phase sets them (Driver._finish); "--" then, matching
    the "--" _update_status already shows for slope/slope_current before
    slope_ready. These are errors (lower is better), so the solver-log
    convention is ideal/current: a degraded result falls below 100%."""
    if not isinstance(ideal, (int, float)) or not ideal:
        return "--"
    return f"{ideal / value * 100:.1f}%" if value else "--"


def _layer_save_payload(session: Session, name: str,
                        names: list[str] | None = None) -> dict:
    """Pending edits (or just `names` of them, when given), expanded to a
    full result for a SOLVED destination.

    The SOLVED expansion is never filtered by `names`: a -SOLVED residual
    represents one complete solved mix, and writing a subset of its
    proportions would silently change the recipe -- see
    solved_result_overrides's own docstring and issue #47's
    ProportionLeakError. `names` only narrows the pending-edits half, for
    save_layer_dialog.SaveLayerDialog's checkbox selection."""
    edits = session.edits if names is None else {
        key: session.edits[key] for key in names if key in session.edits}
    payload = dict(edits)
    if (name.endswith("-SOLVED") and session.formulation is not None
            and session.snapshot is not None):
        payload.update(solved_result_overrides(
            session.formulation, session.snapshot.result))
    return payload


class _PlantzPostRelay(QObject):
    """Carries a plantz post's result from its worker thread to the GUI
    thread (the emit is queued: the relay lives on the GUI thread)."""
    done = Signal(object)
    available = Signal(bool)  # posting is configured (a URL is set)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("fertz")
        self.resize(1280, 800)
        # Qt6-on-Wayland under WSLg doesn't reliably honor this resize()
        # before the window is mapped -- it can open at its minimum size
        # instead. A floor keeps it usable if that happens; main() also
        # opens maximized so the bug shouldn't bite in practice.
        self.setMinimumSize(960, 640)
        # Issue #224: WSLg maximizes to ~600 x 600 px. There, every maximize
        # (main()'s, the title-bar button, a double-click) is turned into a
        # normal window filling the Windows work area; a second maximize
        # puts back the size from before the first.
        self._wslg_fill = (is_wslg() and QApplication.platformName()
                           in ("xcb", "wayland"))  # not offscreen tests
        self._fill_pending = False
        self._fill_restore: QRect | None = None
        self._fill_client: QRect | None = None

        self.session = Session()
        self.regular_layers, self.solved_layers = discover_layers(self.session.data_dir)
        self.worker: SolveWorker | None = None
        self.batch_worker: BatchWorker | None = None
        self._log_seen = 0
        self._solve_locked = False
        # True from a solve/evaluate/batch start until its _finished/_failed/
        # _batch_all_finished handler runs. _update_status reads this, not
        # worker.isRunning(): the finish handlers run on the GUI thread while
        # the worker's thread can still read as running, and session.adopt
        # emits snapshot_changed synchronously inside them (issue #190).
        self._solving = False
        self._pre_solve_snapshot: Snapshot | None = None
        # Issue #211: EXPORT's post to plantz runs off the GUI thread.
        self._plantz_relay = _PlantzPostRelay(self)
        self._plantz_relay.done.connect(self._plantz_post_done)
        self._plantz_thread: threading.Thread | None = None
        # Posting is off until FERTZ_PLANTZ_URL is set; the EXPORT control
        # stays disabled until then (resolved in _resolve_plantz_available).
        self._plantz_available = False
        self._plantz_relay.available.connect(self._set_plantz_available)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_rail())
        splitter.addWidget(self._build_workspace())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self._resolve_plantz_available()

        self._build_menu()
        # A rebuild (recipe load, or any edit -- edit_parameter/clear_edit
        # always end in one, see session.py) is exactly when whether there
        # is anything to save can have changed.
        self.session.chain_changed.connect(self._update_save_layer_button)
        self.session.snapshot_changed.connect(self._update_save_layer_button)
        # product_edits (M5.1) isn't chain-scoped, but it's still only
        # _rebuild_with_edits (called by every mutator of it) that can
        # change whether there's anything pending to save.
        self.session.chain_changed.connect(self._update_save_ingredients_button)
        self.session.snapshot_changed.connect(self._update_save_ingredients_button)
        # A grid `set=` callback (e.g. Ingredients' "%" column asking
        # Formulation.solve_share for an unreachable share) decided an edit
        # can't be honored -- surface its message the same way every other
        # transient status update in this window already shows one.
        self.session.edit_rejected.connect(
            lambda msg: self.statusBar().showMessage(msg, 5000))

        self.statusBar().showMessage(f"ready - data folder: {self.session.data_dir}")

    # -- menu ------------------------------------------------------------

    def _build_menu(self) -> None:
        """Undo/Redo (M4.3) for the session's parameter edits.
        createUndoAction/createRedoAction build fully-wired QActions --
        label, enabled state and the undo()/redo() connection all track the
        stack on their own, so there is nothing to keep in sync here."""
        edit_menu = self.menuBar().addMenu("&Edit")
        undo_action = self.session.undo_stack.createUndoAction(self, "Undo")
        undo_action.setShortcut(QKeySequence.Undo)
        redo_action = self.session.undo_stack.createRedoAction(self, "Redo")
        redo_action.setShortcut(QKeySequence.Redo)
        edit_menu.addAction(undo_action)
        edit_menu.addAction(redo_action)

    # -- rail ----------------------------------------------------------

    def _build_rail(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        recipe_box = QGroupBox("Recipe")
        recipe_layout = QVBoxLayout(recipe_box)

        self.recipe_combo = ComboBox()
        self.recipe_combo.addItem("(custom -- see Advanced below)", None)
        for name in SAVED_RECIPES:
            self.recipe_combo.addItem(name, name)
        recipe_layout.addWidget(self.recipe_combo)

        recipe_button_row = QHBoxLayout()
        self.load_recipe_button = QPushButton("Load")
        self.load_recipe_button.clicked.connect(self._load_selected_recipe)
        recipe_button_row.addWidget(self.load_recipe_button)
        self.save_layer_button = QPushButton("Save as layer...")
        self.save_layer_button.setEnabled(False)
        self.save_layer_button.setToolTip(
            "Save the current parameter edits into a named override layer.")
        self.save_layer_button.clicked.connect(self._save_as_layer)
        recipe_button_row.addWidget(self.save_layer_button)
        recipe_layout.addLayout(recipe_button_row)

        # The saved recipes above cover the common case; the raw
        # layer checkboxes below build any other combination. Hidden
        # entirely by default (M12.2), not just collapsed to a title bar --
        # a small toggle link opens it, and _update_advanced_visibility
        # also forces it open whenever it already holds an active custom
        # selection, so a rail rebuild (_refresh_layer_lists) never
        # silently hides a selection someone is relying on.
        self.advanced_toggle = QPushButton("Advanced...")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setFlat(True)
        self.advanced_toggle.setToolTip(
            "Show the raw-layer checkboxes for a custom combination not "
            "among the saved recipes above.")
        self.advanced_toggle.toggled.connect(self._update_advanced_visibility)
        recipe_layout.addWidget(self.advanced_toggle)

        self.advanced_box = QGroupBox("Advanced: raw layers")
        self.advanced_box.setVisible(False)
        advanced_layout = QVBoxLayout(self.advanced_box)

        self.layer_list = QListWidget()
        self.layer_list.setSelectionMode(QListWidget.NoSelection)
        for name in self.regular_layers:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.layer_list.addItem(item)
        advanced_layout.addWidget(self.layer_list)

        if self.solved_layers:
            advanced_layout.addWidget(QLabel("Start from a solved snapshot:"))
            self.solved_combo = ComboBox()
            self.solved_combo.addItem("(none)", None)
            for name in self.solved_layers:
                self.solved_combo.addItem(name, name)
            advanced_layout.addWidget(self.solved_combo)
        else:
            self.solved_combo = None

        recipe_layout.addWidget(self.advanced_box)
        layout.addWidget(recipe_box)
        self._update_advanced_visibility()

        # No dedicated base-water controls: Tap/RO H2O are two more
        # solver-managed ingredients (Formulation._proportions group-
        # normalizes them like buffers/acids) -- picked through the layers
        # above, or edited directly on the Ingredients tab.

        # M12.4: the old rail "Ingredients" box (just
        # save_ingredients_button) is gone -- the button now lives on the
        # Ingredients panel itself, next to what it saves; see
        # _build_workspace for where it's wired up.

        # M12.3: Gallons/pH used to have their own rail spinboxes here.
        # They're Formulation *parameters* like any other (Gallons_Total,
        # Quarts, pH, ...), not recipe-selection state -- the Parameters
        # panel's "Batch and dispensing" band already edits them through
        # the same push_edit path every other parameter uses, so a second,
        # rail-only editing surface was redundant. Removing it also
        # surfaced a real bug: Session.build_formulation()/reevaluate() and
        # BatchWorker.run() used to stomp formulation.settings.gallons/pH
        # from a stale session float instead of the chain's actually-
        # resolved value -- fixed alongside this removal, then fixed at
        # its root (issue #63: Formulation.load() itself now mirrors
        # resolved settings, so those two call sites no longer need to).

        live_box = QGroupBox("Live updates")
        live_layout = QFormLayout(live_box)
        self.live_check = QCheckBox("Stream progress during Solve")
        self.live_check.setChecked(True)
        live_layout.addRow(self.live_check)
        self.live_interval_spin = QSpinBox()
        self.live_interval_spin.setRange(100, 5000)
        self.live_interval_spin.setSingleStep(100)
        self.live_interval_spin.setValue(PROGRESS_POLL_MS_DEFAULT)
        self.live_interval_spin.setSuffix(" ms")
        live_layout.addRow("Interval", self.live_interval_spin)
        layout.addWidget(live_box)

        layout.addStretch(1)
        panel.setFixedWidth(340)
        return panel

    # -- console -----------------------------------------------------------

    def _build_console_tab(self) -> QWidget:
        """Evaluate/Solve/Stop (moved out of the rail), the phase checklist,
        recipe batching, and NEXT STEP -- see the module docstring for why
        this is hand-built here rather than a registry panel. EXPORT is a
        further addition to this same tab (M7.5)."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        phase_box = QGroupBox("Phases to run")
        phase_layout = QVBoxLayout(phase_box)
        self.phase_checks: dict[str, QCheckBox] = {}
        for name in PHASES:
            check = QCheckBox(name)
            check.setChecked(True)  # matches today's implicit full-ladder Solve
            phase_layout.addWidget(check)
            self.phase_checks[name] = check
        phase_button_row = QHBoxLayout()
        phase_all_button = QPushButton("All")
        phase_all_button.clicked.connect(lambda: self._set_all_phases(True))
        phase_none_button = QPushButton("None")
        phase_none_button.clicked.connect(lambda: self._set_all_phases(False))
        phase_button_row.addWidget(phase_all_button)
        phase_button_row.addWidget(phase_none_button)
        phase_layout.addLayout(phase_button_row)
        layout.addWidget(phase_box)

        # M7.4: check one or more saved recipes here to solve them
        # sequentially through the phases above ("for batching", the user's own
        # framing) instead of the single currently-loaded chain -- separate
        # from the rail's raw-layers checkbox list, which builds *one*
        # custom starting point rather than picking several archived ones
        # to run independently. Unchecked (the default) means "just run
        # whatever's currently loaded", today's only behavior.
        #
        # M14.1: collapsed by default -- same checkable-toggle +
        # separately-hidden-box pattern as the rail's Advanced section
        # (advanced_toggle/advanced_box/_update_advanced_visibility), since
        # most sessions never use batching. _update_batch_visibility keeps
        # it open whenever it already holds an active selection, so a
        # restored state can't silently hide one.
        self.batch_toggle = QPushButton("Batch...")
        self.batch_toggle.setCheckable(True)
        self.batch_toggle.setChecked(False)
        self.batch_toggle.setFlat(True)
        self.batch_toggle.setToolTip(
            "Show the saved-recipe batch checkboxes -- check one or more "
            "to solve them sequentially through the phases above instead "
            "of the currently loaded chain.")
        self.batch_toggle.toggled.connect(self._update_batch_visibility)
        layout.addWidget(self.batch_toggle)

        self.batch_box = QGroupBox("Or batch these saved recipes")
        batch_box = self.batch_box
        batch_layout = QVBoxLayout(batch_box)
        self.batch_checks: dict[str, QCheckBox] = {}
        for name in SAVED_RECIPES:
            check = QCheckBox(name)
            check.setChecked(False)
            check.toggled.connect(self._update_batch_visibility)
            batch_layout.addWidget(check)
            self.batch_checks[name] = check
        batch_button_row = QHBoxLayout()
        batch_all_button = QPushButton("All")
        batch_all_button.clicked.connect(lambda: self._set_all_batch(True))
        batch_none_button = QPushButton("None")
        batch_none_button.clicked.connect(lambda: self._set_all_batch(False))
        batch_button_row.addWidget(batch_all_button)
        batch_button_row.addWidget(batch_none_button)
        batch_layout.addLayout(batch_button_row)

        # M7.6: opt-in auto-save for a batch's own clean completions --
        # the user's call, confirmed via AskUserQuestion: off by default (a
        # batch run just to check timing/behavior should not silently
        # touch disk), and a Stop-interrupted recipe is never auto-saved
        # even with this checked (see BatchWorker's docstring) -- only a
        # recipe that finishes its whole checked phase ladder uninterrupted
        # gets written. The suffix is deliberately not a layer definition:
        # blank overwrites the recipe's own <name>-SOLVED.json (the
        # residual resolve_chain()/the named-recipe dropdown load
        # automatically); a suffix instead writes a separate
        # <name>-<suffix>-SOLVED.json purely for his own tracking, which
        # nothing loads on its own -- pick it from the Advanced section's
        # solved-layer combo (see fertz_gui/layers.py's discover_layers).
        self.batch_save_check = QCheckBox("Save results")
        self.batch_save_check.setChecked(False)
        batch_layout.addWidget(self.batch_save_check)
        self.batch_suffix_edit = QLineEdit()
        self.batch_suffix_edit.setEnabled(False)
        self.batch_suffix_edit.setPlaceholderText(
            "optional suffix, e.g. test1 -- blank overwrites <name>-SOLVED")
        self.batch_suffix_edit.setToolTip(
            "Blank: each clean completion overwrites its own "
            "<name>-SOLVED.json, the residual a normal Load picks up "
            "automatically.\n"
            "A suffix (e.g. \"test1\"): writes <name>-test1-SOLVED.json "
            "instead -- a separate file for your own tracking, not tied to "
            "any real layer definition and not loaded automatically. Load "
            "it back via the Advanced section: check the recipe's own "
            "layers, then pick this name from the solved-layer dropdown.")
        self.batch_save_check.toggled.connect(self.batch_suffix_edit.setEnabled)
        batch_layout.addWidget(self.batch_suffix_edit)
        layout.addWidget(batch_box)

        # No seed control -- every solve uses a random seed (Driver.run's
        # own seed=None default), on purpose, not user-selectable.
        button_row = QHBoxLayout()
        self.evaluate_button = QPushButton("Evaluate only")
        self.solve_button = QPushButton("Solve selected phases")
        self.solve_button.setDefault(True)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.pause_button = QPushButton("Pause")
        self.pause_button.setEnabled(False)
        self.pause_button.setToolTip(
            "Pause at the next safe search or local-optimizer iteration. "
            "Paused time does not count against solver timers.")
        self.evaluate_button.clicked.connect(lambda: self._run(evaluate_only=True))
        self.solve_button.clicked.connect(lambda: self._run(evaluate_only=False))
        self.stop_button.clicked.connect(self._stop_solve)
        self.pause_button.clicked.connect(self._toggle_pause)
        button_row.addWidget(self.evaluate_button)
        button_row.addWidget(self.solve_button)
        button_row.addWidget(self.pause_button)
        button_row.addWidget(self.stop_button)
        layout.addLayout(button_row)

        phase_control_row = QHBoxLayout()
        self.next_step_button = QPushButton("NEXT STEP")
        self.next_step_button.setEnabled(False)
        self.next_step_button.setToolTip(
            "Force the current LIMITS/MINIMIZE ladder rung to conclude now "
            "-- a no-op during INITIAL/PRE-MIN/BOUNCE, which have no rungs "
            "to skip to.")
        self.next_step_button.clicked.connect(self._next_step)
        self.next_phase_button = QPushButton("NEXT PHASE")
        self.next_phase_button.setEnabled(False)
        self.next_phase_button.setToolTip(
            "Finish the current phase from its best candidate and advance "
            "to the next checked phase. Remaining search and local polish "
            "are skipped; normal phase-end bookkeeping still runs.")
        self.next_phase_button.clicked.connect(self._next_phase)
        phase_control_row.addWidget(self.next_step_button)
        phase_control_row.addWidget(self.next_phase_button)
        layout.addLayout(phase_control_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)      # indeterminate busy indicator
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.progress_chart = ProgressChartWidget(self.session)
        layout.addWidget(self.progress_chart)

        layout.addStretch(1)
        self._update_batch_visibility()
        return panel

    def _selected_phases(self) -> tuple[str, ...]:
        return tuple(name for name in PHASES if self.phase_checks[name].isChecked())

    def _set_all_phases(self, checked: bool) -> None:
        for check in self.phase_checks.values():
            check.setChecked(checked)

    def _selected_batch_recipes(self) -> list[str]:
        return [name for name in SAVED_RECIPES if self.batch_checks[name].isChecked()]

    def _set_all_batch(self, checked: bool) -> None:
        for check in self.batch_checks.values():
            check.setChecked(checked)

    def _batch_has_selection(self) -> bool:
        return bool(self._selected_batch_recipes())

    def _update_batch_visibility(self) -> None:
        """M14.1: the batch section is visible whenever its toggle is
        pressed, or it already holds an active selection regardless of the
        toggle -- mirrors _update_advanced_visibility's M12.2 pattern."""
        self.batch_box.setVisible(
            self.batch_toggle.isChecked() or self._batch_has_selection())

    def _active_worker(self):
        """Whichever kind is running -- all Console controls share it."""
        if self.worker is not None and self.worker.isRunning():
            return self.worker
        if self.batch_worker is not None and self.batch_worker.isRunning():
            return self.batch_worker
        return None

    def _set_solve_locked(self, locked: bool) -> None:
        """Disable everything that would swap or persist the session's
        recipe underneath a running worker: Load, the Advanced layer rail,
        Save as layer and Export. A solve's _finished adopt()s its result
        onto whatever chain is loaded when it ends, so a Load mid-solve
        would graft one recipe's answer onto another; and the display
        snapshot streams mid-solve values that must never be saved.
        Unlocked only when a worker actually ends (_finished, _failed,
        _batch_all_finished) -- Stop just asks the worker to wind down."""
        self._solve_locked = locked
        self.load_recipe_button.setEnabled(not locked)
        self.recipe_combo.setEnabled(not locked)
        self.advanced_toggle.setEnabled(not locked)
        self.advanced_box.setEnabled(not locked)
        self._update_save_layer_button()
        export = getattr(self, "export_button", None)
        if export is not None:
            export.setEnabled(not locked and self.session.snapshot is not None
                              and self._plantz_available)

    def _next_step(self) -> None:
        """The Console's NEXT STEP button -- see Driver.request_next_step's
        docstring for the full VBA mapping (btnNextStep_Click / NextStep).
        During a batch, acts on whichever recipe is currently solving."""
        worker = self._active_worker()
        if worker is None:
            return
        worker.request_next_step()
        self.statusBar().showMessage("next step requested...")

    def _next_phase(self) -> None:
        """Finish the active phase cleanly, then enter the next checked one."""
        worker = self._active_worker()
        if worker is None:
            return
        worker.request_next_phase()
        suffix = " (still paused)" if self.pause_button.text() == "Resume" else ""
        self.statusBar().showMessage(f"next phase requested...{suffix}")

    def _toggle_pause(self) -> None:
        """Toggle the Console's cooperative, timer-safe Pause/Resume state."""
        worker = self._active_worker()
        if worker is None:
            return
        if self.pause_button.text() == "Pause":
            worker.request_pause()
            self.pause_button.setText("Resume")
            self.pause_button.setToolTip(
                "Resume the solve. Pause takes effect after the current "
                "search or local-optimizer iteration finishes.")
            self.statusBar().showMessage("pause requested...")
        else:
            worker.request_resume()
            self.pause_button.setText("Pause")
            self.pause_button.setToolTip(
                "Pause at the next safe search or local-optimizer iteration. "
                "Paused time does not count against solver timers.")
            self.statusBar().showMessage("resuming...")

    def _export_default_name(self) -> str:
        name = self.recipe_combo.currentData()
        if name:
            return name
        return "-".join(self.session.chain) or "formulation"

    def _mixing_rows(self) -> list[dict]:
        """Every active (dose > 0) product from the current snapshot, in
        physical mixing order (M14.2's mixing_sort_key -- buffers, then
        Silicon, then acid, then trace, then liquid, then solid with
        Ca-bearing last, base water first and supplementary/extra water
        last; dose-descending within each category) -- see
        mixing_sheet.render_mixing_html's docstring for the shape this
        feeds. Product and common names remain separate: the canonical name
        is always present and a missing common name stays blank."""
        result = self.session.snapshot.result
        formulation = self.session.formulation
        entries = []
        for product in formulation.products:
            dose = result.doses.get(product.name, 0.0)
            if dose <= 0:
                continue
            spec = self.session.product_spec(product.name)
            row = {
                "name": product.name,
                "common_name": spec.get("common_name") or "",
                "qty": dose,
                "unit": product.unit or "",
            }
            band = result.acid_dose_band.get(product.name)
            if band:
                row["band"] = {key: band[key] for key in (
                    "worst_low", "worst_high", "rss_low", "rss_high")}
            entries.append((mixing_sort_key(product, dose), row))
        entries.sort(key=lambda entry: entry[0])
        return [row for _, row in entries]

    # WSLg's Weston frame (_NET_FRAME_EXTENTS: left, top, right, bottom).
    # Qt's own frame margins are wrong under Weston (38/59 px measured), so
    # frameGeometry()/move() are not used here.
    _WSLG_FRAME = QMargins(6, 27, 6, 6)

    def changeEvent(self, event) -> None:  # noqa: N802 -- Qt's name
        super().changeEvent(event)
        if (getattr(self, "_wslg_fill", False)
                and event.type() == QEvent.Type.WindowStateChange
                and self.isMaximized() and not self._fill_pending):
            self._fill_pending = True
            QTimer.singleShot(0, self._fill_instead_of_maximize)

    def _fill_instead_of_maximize(self) -> None:
        """Issue #224: undo WSLg's ~600 px maximize; fill the Windows work
        area, or, when already filled, go back to the size before."""
        self._fill_pending = False
        before = self.normalGeometry()  # the client rect before this maximize
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMaximized)
        frame = self._WSLG_FRAME
        if self._fill_restore is not None and before == self._fill_client:
            target, self._fill_restore = self._fill_restore, None
        else:
            if before.isValid():
                self._fill_restore = before
            screen = self.screen() or QApplication.primaryScreen()
            target = wslg_fill_rect(screen.geometry()).marginsRemoved(frame)
            # The size the window really takes: a screen narrower than the
            # minimum size (a phone's remote session) is clamped up to it.
            target.setSize(target.size().expandedTo(self.minimumSize()))
            self._fill_client = target
        # Weston's window manager reads a requested client position as the
        # frame's position, so ask for the client rect shifted by the frame.
        self.setGeometry(target.translated(-frame.left(), -frame.top()))

    def _resolve_plantz_available(self) -> None:
        """Enable EXPORT only when a plantz URL is configured. The process
        environment answers at once; under WSL the Windows user variable
        needs powershell.exe (~0.5 s), so that lookup runs in a thread."""
        if (os.environ.get(plantz_post.URL_ENV) or "").strip():
            self._set_plantz_available(True)
            return
        self._set_plantz_available(False)
        if not plantz_post.running_under_wsl():
            return

        def look() -> None:
            ok = bool(plantz_post.plantz_target()[0])
            try:
                self._plantz_relay.available.emit(ok)
            except RuntimeError:  # the window closed first
                pass

        threading.Thread(target=look, name="plantz-url", daemon=True).start()

    def _set_plantz_available(self, available: bool) -> None:
        self._plantz_available = bool(available)
        panel = getattr(self, "_doses_widget", None)
        if panel is not None:
            panel.post_available = self._plantz_available
        export = getattr(self, "export_button", None)
        if export is not None:
            export.setEnabled(self._plantz_available
                              and not self._solve_locked
                              and self.session.snapshot is not None)
            if not self._plantz_available:
                export.setToolTip(plantz_post.DISABLED_TOOLTIP)
            else:
                export.setToolTip(export.property("enabled_tooltip") or "")

    def _export_mixing_sheet(self) -> None:
        """EXPORT: sends the mixing sheet (checkbox + Qty per active
        ingredient, one multiplier) and the full parameter/result snapshot
        for the currently displayed formulation to plantz's Fertilizer tab
        (issue #211, plantz_post.py). See mixing_sheet.py's module docstring
        for why the sheet has this shape.

        Issue #223 (the user, 2026-11-26): EXPORT no longer writes an .html or
        .json file; plantz holds both. The file writer survives, unwired, as
        _export_mixing_files_legacy until #223 removes it.

        The post, including the key lookup (#225: up to ~0.5 s under WSL),
        runs in a daemon thread; the result comes back through
        _plantz_relay. Nothing is saved locally, so every failure, an unset
        key included, gets a message box."""
        if self.session.snapshot is None or self._active_worker() is not None:
            return
        if self._plantz_thread is not None and self._plantz_thread.is_alive():
            self.statusBar().showMessage("still sending the last export to plantz...")
            return
        recipe = self._export_default_name()
        title = recipe + "-mixing"
        rows = self._mixing_rows()
        result = self.session.snapshot.result
        notes = result_notes(result)
        html_text = render_mixing_html(
            rows, title=title, stages=result.acid_dose_stages,
            ec=result.ec, notes=notes)
        payload = plantz_post.export_payload(
            recipe, title, html_text, render_snapshot_json(self.session),
            rows, result.acid_dose_stages, result.ec, notes)
        self.statusBar().showMessage(f"sending {title} to plantz...")

        def send() -> None:
            base_url, key = plantz_post.plantz_target()
            outcome = plantz_post.post_export(payload, base_url, key)
            self._plantz_relay.done.emit((outcome, title))

        # A daemon thread: closing fertz never waits on plantz (at most the
        # key lookup plus the 10 s post timeout).
        self._plantz_thread = threading.Thread(
            target=send, name="plantz-post", daemon=True)
        self._plantz_thread.start()

    def _plantz_post_done(self, message: object) -> None:
        outcome, title = message  # type: ignore[misc]
        if outcome.ok:
            self.statusBar().showMessage(f"{title}: {outcome.message}")
            return
        self.statusBar().showMessage(f"{title}: not sent to plantz")
        detail = outcome.message
        if outcome.message == plantz_post.NO_URL_MESSAGE:
            detail = (f"No plantz URL: set {plantz_post.URL_ENV} (the Windows "
                      f"user variable, or this process's environment).")
        elif outcome.message == plantz_post.NO_KEY_MESSAGE:
            detail = (f"No plantz key: set {plantz_post.KEY_ENV} (the Windows "
                      f"user variable, or this process's environment).")
        QMessageBox.warning(
            self, "Not sent to plantz",
            f"{detail}\n\nNothing was saved. Fix the problem and export again.")

    def _export_mixing_files_legacy(self) -> None:
        """LEGACY, unwired (issue #223; remove with it). The pre-#223 EXPORT
        file writer: asks for a path, writes <stem>.html (the mixing sheet)
        and <stem>.json (the parameter/result snapshot) and does not post."""
        if self.session.snapshot is None or self._active_worker() is not None:
            return
        suggested = self._export_default_name() + "-mixing.html"
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export mixing sheet", suggested, "HTML files (*.html)")
        if not path_str:
            return
        html_path = Path(path_str)
        if html_path.suffix.lower() != ".html":
            html_path = html_path.with_suffix(".html")
        json_path = html_path.with_suffix(".json")
        result = self.session.snapshot.result
        html_text = render_mixing_html(
            self._mixing_rows(), title=html_path.stem,
            stages=result.acid_dose_stages, ec=result.ec,
            notes=result_notes(result))
        snapshot_data = render_snapshot_json(self.session)
        try:
            html_path.write_text(html_text)
            json_path.write_text(json.dumps(snapshot_data, indent=2, sort_keys=True))
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(f"exported {html_path.name} + {json_path.name}")

    def _open_ingredient_editor(self, product_name: str) -> None:
        """Issue #98: the Ingredients grid's right-click "Edit
        ingredient..." used to open a modal dialog; it now switches to the
        (always-present) Edit Ingredient tab instead, preselecting the
        clicked product."""
        self.ingredient_editor_widget.select_product(product_name)
        self.tabs.setCurrentWidget(self.ingredient_editor_widget)

    def _open_new_ingredient_editor(self) -> None:
        """Route the grid's New action into the persistent editor draft."""
        self.ingredient_editor_widget.begin_new_product()
        self.tabs.setCurrentWidget(self.ingredient_editor_widget)

    # -- workspace -------------------------------------------------------

    def _build_workspace(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # M20.1: this used to be two stacked QLabels here, above the tabs --
        # workspace-pane width only (the rail sits beside this splitter
        # pane), not the full window. QMainWindow.statusBar() is already a
        # permanent, full-window-width bar pinned to the bottom; a permanent
        # widget on it sits alongside showMessage's transient one-line
        # notices rather than replacing them.
        self.status_label = QLabel("Load a recipe and run Evaluate or Solve.")
        self.status_label.setToolTip(
            "Solve rates: score improvement ×1,000,000 per active second; "
            "positive = improving, negative = worsening. "
            "Average: up to 30s; current: robust recent trend over up to 5s. "
            "Warmup: 1s after phase/objective reset, including initial hold. "
            "Pauses freeze rates; these rates do not control stopping.")
        self.statusBar().addPermanentWidget(self.status_label)
        self.session.snapshot_changed.connect(self._update_status)
        self.session.live_tick.connect(self._update_status)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.tabs.addTab(self._build_console_tab(), "Console")
        for spec in ordered_panels():
            widget = spec.build(self.session)
            if spec.key == "ingredients":
                # M12.4: the panel builds its own save button (next to
                # what it saves) but has no MainWindow access for the
                # logic that button needs (QMessageBox, statusBar) -- wire
                # that up here, the same connection _build_rail() used to
                # make against a rail-owned button.
                self.save_ingredients_button = widget.save_button
                self.save_ingredients_button.clicked.connect(
                    self._save_product_edits)
                self.ingredients_widget = widget
            if spec.key == "ingredient_editor":
                # Issue #98: the grid's right-click "Edit ingredient..."
                # needs to switch tabs, which only MainWindow (the
                # QTabWidget's owner) can do -- wired below, once every
                # panel in this loop has actually been built.
                self.ingredient_editor_widget = widget
                # Issue #119: this tab's own "Save ingredient changes..."
                # button, wired the same way the grid's is above -- both
                # write the same session.product_edits, so either button
                # saves everything pending regardless of which tab it was
                # clicked from.
                self.save_ingredient_edits_button = widget.save_button
                self.save_ingredient_edits_button.clicked.connect(
                    self._save_product_edits)
            if spec.key == "doses":
                self._doses_widget = widget
                # The Doses panel owns the export control so it stays with
                # the list it exports; the window retains the file-dialog
                # and status-bar work that requires MainWindow access.
                widget.export_button.clicked.connect(self._export_mixing_sheet)
                self.export_button = widget.export_button
            if spec.where == "tab":
                self.tabs.addTab(widget, spec.title)
            # "dock-bottom" arrives with a future console/log rearrangement --
            # every panel today declares "tab" (the registry default).

        self.ingredients_widget.edit_ingredient_requested.connect(
            self._open_ingredient_editor)
        self.ingredients_widget.new_ingredient_requested.connect(
            self._open_new_ingredient_editor)
        self.tabs.currentChanged.connect(self._set_current_tab_refresh_gate)
        self._set_current_tab_refresh_gate(self.tabs.currentIndex())

        return panel

    def _set_current_tab_refresh_gate(self, current: int) -> None:
        """Park eager data tabs until the user can actually see them.

        Console and Solve log have no gate: their status/log mechanisms are
        intentionally outside issue #139's grid-refresh scope.  A gate
        catches up synchronously when this loop marks its tab current.
        """
        for index in range(self.tabs.count()):
            gate = getattr(self.tabs.widget(index), "_tab_refresh_gate", None)
            if gate is not None:
                gate.set_active(index == current)

    def _update_status(self) -> None:
        """The one status-bar line (M20.1): the last *settled* full result
        when nothing is running, or the search mid-flight while it is --
        branches on `_solving` (cleared by the finish handlers before they
        adopt a result) rather than on worker.isRunning(), which can still
        be True inside those handlers (issue #190), and rather than which
        signal fired, since
        snapshot_changed/live_tick are mutually exclusive emits from the
        same session.snapshot (Session.set_snapshot/adopt) and this needs to
        re-render correctly however it's invoked, including _failed's direct
        call below. Explicitly labelled "current best (this phase)" while
        solving -- Q/M/S legitimately jump between phases as weights change,
        which otherwise reads as a bug.

        M20.2: quality/model each get a "% of ideal" alongside them --
        Quality_Ideal/Model_Ideal (Driver._finish) are the unconstrained
        INITIAL phase's own best result, "the best this formulation could do
        if dispensing and simplicity did not matter" -- there's no
        equivalent Score_Ideal, so score gets no percentage."""
        snapshot = self.session.snapshot
        if snapshot is None:
            return
        result = snapshot.result
        ideal_q = snapshot.parameters.get("Quality_Ideal")
        ideal_m = snapshot.parameters.get("Model_Ideal")

        if not self._solving:
            activity_note = (f"   \u26a0 {result.activity_warning}"
                             if result.activity_warning else "")
            # Issue #88: this chain's -SOLVED residual (if any) carries a
            # full-snapshot record of its own solve; session.snapshot_drift
            # is None with nothing to compare (no residual, or one that
            # predates this feature) and only a real, nonempty mismatch list
            # is worth a note -- an empty list (compared, found nothing)
            # stays silent like any other all-clear.
            drift = self.session.snapshot_drift
            drift_note = (f"   \u26a0 {len(drift)} parameter(s) drifted "
                         "since this recipe was solved" if drift else "")
            self.status_label.setText(
                f"quality {result.quality:.6f} "
                f"({_percent_of_ideal(result.quality, ideal_q)} of ideal)   "
                f"model {result.model:.6f} "
                f"({_percent_of_ideal(result.model, ideal_m)} of ideal)   "
                f"score {result.score:.6f}   products {snapshot.active_count}"
                f"{activity_note}{drift_note}")
            return

        # Same VBA-matching display scale as the solve log's MIN:/LIMITS:
        # slope field (issue #35) -- the raw rate is unreadably small here
        # too without it.
        rate = (f"{snapshot.slope * SLOPE_DISPLAY_SCALE:.4f}"
                if snapshot.slope_ready else "--")
        rate_cur = (f"{snapshot.slope_current * SLOPE_DISPLAY_SCALE:.4f}"
                    if snapshot.slope_ready else "--")
        self.status_label.setText(
            f"current best (this phase) -- {snapshot.phase or ''}   "
            f"Q {result.quality:.6f} ({_percent_of_ideal(result.quality, ideal_q)})  "
            f"M {result.model:.6f} ({_percent_of_ideal(result.model, ideal_m)})  "
            f"S {result.score:.6f}  N {snapshot.active_count}   "
            f"rate avg {rate}  rate cur {rate_cur}   "
            f"elapsed {snapshot.elapsed:.0f}s")

    # -- running -----------------------------------------------------------

    def _selected_layers(self) -> list[str]:
        """The active chain: the recipe dropdown when it names one of the
        saved recipes, otherwise whatever the Advanced checkbox rail
        builds.

        Since issue #47 the token layers carry no proportions at all, so a
        bare checkbox chain (LEAFY + 100, snapshot left at "(none)") loads a
        formulation with every dose at zero rather than the real LEAFY-100.
        chain_for_layers appends the matching "<name>-SOLVED" residual when
        one exists, the same rule resolve_chain applies for a saved recipe's
        name -- an explicit pick in the snapshot combo still wins, since
        that's a deliberate choice of a different starting point.
        """
        recipe_name = self.recipe_combo.currentData()
        if recipe_name:
            return list(resolve_chain(self.session.data_dir, recipe_name))

        layers = self._checked_advanced_layers()
        if self.solved_combo is not None:
            solved = self.solved_combo.currentData()
            if solved:
                layers.append(solved)
        return list(chain_for_layers(self.session.data_dir, layers))

    def _checked_advanced_layers(self) -> list[str]:
        """The Advanced section's checked raw-layer names, in list order --
        factored out of _selected_layers so _advanced_has_selection (M12.2)
        can ask "is anything checked at all" without duplicating this loop."""
        layers = []
        for i in range(self.layer_list.count()):
            item = self.layer_list.item(i)
            if item.checkState() == Qt.Checked:
                layers.append(item.text())
        return layers

    def _advanced_has_selection(self) -> bool:
        """True when the Advanced section already has an active custom
        selection -- a checked raw layer, or a solved-snapshot pick -- the
        same two things _selected_layers() itself falls back to. Used by
        M12.1 (the Load button's "nothing configured" message) and M12.2
        (whether to force the Advanced section visible)."""
        if self._checked_advanced_layers():
            return True
        return bool(self.solved_combo is not None
                     and self.solved_combo.currentData())

    def _update_advanced_visibility(self) -> None:
        """M12.2: the Advanced section is visible whenever its toggle link
        is pressed, or it already holds an active selection regardless of
        the toggle -- called on toggled, and again after
        _refresh_layer_lists so a rebuild can't silently hide one."""
        self.advanced_box.setVisible(
            self.advanced_toggle.isChecked() or self._advanced_has_selection())

    def _load_selected_recipe(self) -> None:
        """The rail's Load button: builds and loads the display formulation
        immediately, the same way _run() would before an Evaluate/Solve, so
        picking a recipe shows its starting point right away rather than
        waiting for a run.

        Reads the active chain through _selected_layers(), the same helper
        _run() uses -- an Advanced-only selection (no named recipe picked)
        used to be silently ignored here, since this only ever looked at
        recipe_combo directly (M12.1)."""
        if self._active_worker() is not None:
            return
        name = self.recipe_combo.currentData()
        if not name and not self._advanced_has_selection():
            QMessageBox.information(
                self, "Load recipe",
                "Pick one of the saved recipes above, or use the "
                "Advanced section for a custom combination of layers.")
            return
        chain = self._selected_layers()
        try:
            self.session.load(chain)
        except Exception as exc:
            QMessageBox.critical(self, "Could not load recipe", str(exc))
            return
        label = name or "custom chain"
        self.statusBar().showMessage(
            f"loaded {label}: {self.session.formulation.parameter_set.describe()}")

    def _update_save_layer_button(self) -> None:
        """M12.5: the button used to just say "Save as layer..." whenever
        enabled, with no hint of *what* would be saved -- label now shows
        the pending count, tooltip lists the actual names (capped, with a
        "+N more" tail) instead of a generic one-line description."""
        edits = self.session.edits
        self.save_layer_button.setEnabled(
            bool(edits) and not self._solve_locked)
        if not edits:
            self.save_layer_button.setText("Save as layer...")
            self.save_layer_button.setToolTip(
                "Save the current parameter edits into a named override "
                "layer.")
            return
        names = sorted(edits)
        count = len(names)
        self.save_layer_button.setText(
            f"Save {count} parameter edit{'s' if count != 1 else ''} as layer...")
        shown = names[:5]
        tail = f"\n+{count - 5} more" if count > 5 else ""
        self.save_layer_button.setToolTip(
            "Save these pending parameter edits into a named override "
            "layer:\n" + "\n".join(shown) + tail)

    def _update_save_ingredients_button(self) -> None:
        # Issue #119: both tabs' save buttons enable/disable together off
        # the same session.product_edits state.
        enabled = bool(self.session.product_edits)
        self.save_ingredients_button.setEnabled(enabled)
        self.save_ingredient_edits_button.setEnabled(enabled)

    def _save_product_edits(self) -> None:
        """Write every pending Ingredients-grid spec edit straight to
        data/products/<slug>.json via Session.save_product_edits -- no
        naming prompt, unlike _save_as_layer, since there's no layer choice
        to make: each edit already knows exactly which product file it
        belongs to."""
        if not self.session.product_edits:
            return
        pending = sorted(self.session.product_edits)
        failed = self.session.save_product_edits()
        if failed:
            QMessageBox.warning(
                self, "Save ingredient changes -- partly failed",
                "These products changed on disk since they were loaded and "
                "were NOT saved (their edits are still pending -- reload "
                "and retry):\n\n" + "\n".join(sorted(failed)))
        saved = [name for name in pending if name not in failed]
        if saved:
            self.statusBar().showMessage(
                f"saved ingredient changes for {len(saved)} product(s): "
                + ", ".join(saved))

    def _refresh_layer_lists(self) -> None:
        """Re-scan data/overrides/ and repopulate the Advanced checkbox rail
        and solved-snapshot combo, so a layer just written by
        _save_as_layer is pickable without restarting. If the window opened
        with zero *-SOLVED files, self.solved_combo was never built
        (_build_rail) and a first solved save here won't add one -- a
        restart is needed in that specific case, which is not the normal
        state of this repo (several *-SOLVED files ship in data/)."""
        self.regular_layers, self.solved_layers = discover_layers(self.session.data_dir)

        # Rebuilding the list must not untick the user's selection.
        checked = set(self._checked_advanced_layers())
        self.layer_list.clear()
        for name in self.regular_layers:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in checked else Qt.Unchecked)
            self.layer_list.addItem(item)

        if self.solved_combo is not None:
            current = self.solved_combo.currentData()
            self.solved_combo.blockSignals(True)
            self.solved_combo.clear()
            self.solved_combo.addItem("(none)", None)
            for name in self.solved_layers:
                self.solved_combo.addItem(name, name)
            index = self.solved_combo.findData(current)
            self.solved_combo.setCurrentIndex(index if index >= 0 else 0)
            self.solved_combo.blockSignals(False)

        self._update_advanced_visibility()

    def _save_as_layer(self) -> None:
        """Persist a chosen subset of session.edits into a named
        data/overrides/<name>.json, through the same guard+merge+write
        fertz.recipes.write_override_layer gives save_override.py's CLI
        (M4.4) -- exactly one implementation of issue #47's proportion-leak
        guard, not a second copy grown here. SaveLayerDialog gathers name +
        selection + merge-vs-replace in one dialog (M12.7); which edits get
        written and which stay pending is entirely its choice."""
        if not self.session.edits or self._active_worker() is not None:
            return

        dialog = SaveLayerDialog(
            self.session, regular_layers=self.regular_layers,
            solved_layers=self.solved_layers, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return
        name = dialog.layer_name()
        selected = dialog.selected_names()
        merge = dialog.merge()

        path = Path(self.session.data_dir) / "overrides" / f"{name}.json"

        try:
            payload = _layer_save_payload(self.session, name, selected)
            merged = write_override_layer(
                self.session.data_dir, name, payload, merge=merge)
            if (name.endswith("-SOLVED") and self.session.formulation is not None
                    and self.session.snapshot is not None):
                write_solved_snapshot(
                    self.session.data_dir, name.removesuffix("-SOLVED"),
                    product_patch=self.session.product_edits or None)
        except ProportionLeakError as exc:
            QMessageBox.critical(self, "Save as layer -- refused", str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, "Save as layer -- failed", str(exc))
            return

        saved_count = len(payload)
        self.session.clear_edits(selected)
        self._refresh_layer_lists()
        pending = len(self.session.edits)
        tail = f"; {pending} edit(s) still pending" if pending else ""
        self.statusBar().showMessage(
            f"saved {saved_count} parameter(s) to {path} "
            f"({len(merged)} total in that layer){tail}")

    def _run(self, evaluate_only: bool) -> None:
        if self._active_worker() is not None:
            return

        phases = self._selected_phases()
        if not evaluate_only and not phases:
            QMessageBox.information(
                self, "Solve", "Check at least one phase to run.")
            return

        # M7.4: one or more saved recipes checked in "Or batch these saved
        # recipes" means Solve runs all of them sequentially instead of the
        # single currently-loaded chain -- Evaluate only ignores this list
        # (a plain per-recipe score is what loading each one already shows,
        # nothing a batch adds).
        batch_recipes = self._selected_batch_recipes()
        if not evaluate_only and batch_recipes:
            self._run_batch(batch_recipes, phases)
            return

        new_chain = self._selected_layers()
        # Same chain as already loaded (the ordinary case for a Console
        # phase-ladder: run INITIAL, look, then run LIMITS next) must NOT
        # go through session.load() below -- load() unconditionally resets
        # session.edits, which is exactly the state M7.2's
        # apply_result_as_edits staged from the *previous* Console run to
        # let this one resume from it. Only a genuine chain change (a
        # different recipe/layer selection, or nothing loaded yet at all)
        # gets the full reset; load()'s own docstring already covers why a
        # newly loaded chain discards edits.
        resuming = new_chain == self.session.chain and self.session.formulation is not None

        if resuming:
            self.session.chain = new_chain
            self.session.reevaluate()
        else:
            # Load the display formulation now, synchronously -- an
            # evaluate is roughly a millisecond, and it means every grid
            # shows the starting point immediately rather than staying
            # blank until the worker reports back. The worker below gets
            # its own, separately-built formulation
            # (Session.build_formulation) rather than this one, because
            # Driver pins values into whatever formulation it is handed as
            # it runs -- see session.py's module docstring.
            try:
                self.session.load(new_chain)
            except Exception as exc:
                QMessageBox.critical(self, "Could not build formulation", str(exc))
                return

        try:
            worker_formulation = self.session.build_formulation()
            # issue #59: build_formulation() is deliberately edit-free --
            # apply session.edits here so a background solve sees the same
            # pending parameter overrides the display already does. Without
            # this, M7.2's apply_result_as_edits (a Console run's answer,
            # staged as edits) would be silently ignored by the very next
            # Console run.
            self.session._apply_edits_layer(worker_formulation)
        except Exception as exc:
            QMessageBox.critical(self, "Could not build formulation", str(exc))
            return

        seed = None  # always random -- no GUI control for this (see _build_rail)

        self.session.clear_log()
        self.session.clear_progress_history()
        self._log_seen = 0
        self.progress.setVisible(True)
        self._pre_solve_snapshot = self.session.snapshot
        self._solving = True
        self._set_solve_locked(True)
        self.evaluate_button.setEnabled(False)
        self.solve_button.setEnabled(False)
        # Cancelling an evaluate_only run makes no sense -- it's one fast
        # formulation.evaluate() call, not a phased search. Same for NEXT
        # STEP: nothing to force a rung on until a real, phased search is
        # running.
        self.stop_button.setEnabled(not evaluate_only)
        self.pause_button.setEnabled(not evaluate_only)
        self.pause_button.setText("Pause")
        self.pause_button.setToolTip(
            "Pause at the next safe search or local-optimizer iteration. "
            "Paused time does not count against solver timers.")
        self.next_step_button.setEnabled(not evaluate_only)
        self.next_phase_button.setEnabled(not evaluate_only)
        self.statusBar().showMessage(
            "evaluating..." if evaluate_only else f"solving ({', '.join(phases)})...")

        self.worker = SolveWorker(worker_formulation, seed, evaluate_only, phases,
                                  name=self.session.chain_key())
        self.worker.succeeded.connect(
            lambda result, log: self._finished(
                worker_formulation, result, log,
                reconcile=not evaluate_only, phases=phases))
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._poll_log)  # flush any tail lines

        if not evaluate_only:
            self._log_timer = QTimer(self)
            self._log_timer.timeout.connect(self._poll_log)
            self._log_timer.start(LOG_POLL_MS)

            if self.live_check.isChecked():
                self._progress_timer = QTimer(self)
                self._progress_timer.timeout.connect(self._poll_progress)
                self._progress_timer.start(self.live_interval_spin.value())

        self.worker.start()

    def _run_batch(self, recipe_names: list[str], phases: tuple[str, ...]) -> None:
        """M7.4: solve several saved recipes sequentially. Deliberately
        does not touch session.chain/formulation/snapshot for a *clean*
        completion -- whatever is currently displayed is left alone,
        matching BatchWorker's own docstring; those just get a log line
        (plus an auto-save when "Save results" is checked, M7.6). A
        Stop-interrupted recipe is the one exception -- see
        _batch_recipe_finished.

        M12.3: no longer forces one uniform Gallons/pH across the whole
        batch (the rail's spinboxes are gone) -- each recipe now solves at
        its own chain-resolved Gallons/pH, the same values solving it
        standalone would use."""
        self.session.clear_log()
        # BatchWorker streams no per-generation Progress at all (no
        # mailbox/observer, unlike SolveWorker) -- this clear is pure
        # hygiene, so a leftover single-run chart doesn't linger on screen
        # for the duration of a batch that will never update it.
        self.session.clear_progress_history()
        self.progress.setVisible(True)
        self._solving = True
        self._set_solve_locked(True)
        self.evaluate_button.setEnabled(False)
        self.solve_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.pause_button.setEnabled(True)
        self.pause_button.setText("Pause")
        self.pause_button.setToolTip(
            "Pause at the next safe search or local-optimizer iteration. "
            "Paused time does not count against solver timers.")
        self.next_step_button.setEnabled(True)
        self.next_phase_button.setEnabled(True)
        self.session.append_log(
            f"BATCH: {len(recipe_names)} recipe(s), phases "
            f"({', '.join(phases)})\n")

        self.batch_worker = BatchWorker(
            self.session.data_dir, recipe_names, phases,
            copy.deepcopy(self.session.product_edits) or None,
            save_results=self.batch_save_check.isChecked(),
            suffix=self.batch_suffix_edit.text())
        self.batch_worker.recipe_started.connect(self._batch_recipe_started)
        self.batch_worker.recipe_finished.connect(self._batch_recipe_finished)
        self.batch_worker.recipe_saved.connect(self._batch_recipe_saved)
        self.batch_worker.recipe_save_failed.connect(self._batch_recipe_save_failed)
        self.batch_worker.recipe_failed.connect(self._batch_recipe_failed)
        self.batch_worker.all_finished.connect(self._batch_all_finished)
        self.batch_worker.start()

    def _batch_recipe_started(self, name: str, index: int, total: int) -> None:
        self.statusBar().showMessage(f"batch: solving {name} ({index}/{total})...")

    def _batch_recipe_finished(self, name: str, formulation, result, log,
                                elapsed: float, interrupted: bool) -> None:
        # issue found during M11's logging-parity audit: BatchWorker builds
        # and ships this recipe's full SolveLog (every START/LIMITS/MIN/OFF/
        # DROP/.../END/DELTA/TIME line) across the signal, but this handler
        # used to just drop it on the floor -- only the one-line Q/M/S
        # summary below ever reached the Log tab, unlike a single Console
        # solve, which streams every line (_poll_log) and reconciles with
        # str(log) at the end (_finished). Mirror that reconcile here: full
        # detail always, no verbosity toggle (the user's call).
        if log is not None:
            self.session.append_log(str(log) + "\n")
        tag = " (stopped early)" if interrupted else ""
        activity_note = f" WARNING: {result.activity_warning}" if result.activity_warning else ""
        self.session.append_log(
            f"{name}: Q = {result.quality:.6f}, M = {result.model:.6f}, "
            f"S = {result.score:.6f}, done in {elapsed:.0f}s{tag}{activity_note}\n")
        if interrupted:
            self._display_batch_result(name, formulation, result)

    def _display_batch_result(self, name: str, formulation, result) -> None:
        """M7.6: a batch recipe Stop cut short is never auto-saved (see
        BatchWorker's docstring) -- the user wants to look at it first. Mirrors
        what a normal Console run's own _finished() does with its result:
        session.load(chain) establishes this recipe's correct
        chain/_baseline_parameters (discarding whatever was displayed
        before), session.adopt() swaps in the batch's actual solved
        formulation/result, and apply_result_as_edits stages it into
        session.edits so "Save as layer..." is enabled immediately for a
        manual save decision."""
        chain = list(resolve_chain(self.session.data_dir, name))
        try:
            self.session.load(chain)
        except Exception:
            # The recipe's own chain failed to reload for display purposes
            # -- leave whatever was showing before rather than crash the
            # batch-finished handler; the log line above already has the
            # result's numbers.
            return
        self.session.adopt(formulation, Snapshot(formulation=formulation, result=result))
        self.session.apply_result_as_edits(result, f"Batch (stopped): {name}")
        self.statusBar().showMessage(
            f"batch stopped mid-{name} -- displayed for review, "
            "save manually via \"Save as layer\" if you want to keep it")

    def _batch_recipe_saved(self, name: str, path: str) -> None:
        self.session.append_log(f"{name}: saved -> {path}\n")

    def _batch_recipe_save_failed(self, name: str, message: str) -> None:
        self.session.append_log(f"{name}: SAVE FAILED -- {message}\n")

    def _batch_recipe_failed(self, name: str, message: str, log) -> None:
        # Same fix as _batch_recipe_finished: whatever partial SolveLog the
        # in-flight recipe had accumulated before the exception is still
        # worth showing, not just the exception message.
        if log is not None:
            self.session.append_log(str(log) + "\n")
        self.session.append_log(f"{name}: FAILED -- {message}\n")

    def _batch_all_finished(self) -> None:
        self._solving = False
        self.progress.setVisible(False)
        self._set_solve_locked(False)
        self.evaluate_button.setEnabled(True)
        self.solve_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Pause")
        self.next_step_button.setEnabled(False)
        self.next_phase_button.setEnabled(False)
        self.statusBar().showMessage("batch finished")
        self._update_status()
        self.session.append_log("BATCH: done\n")
        # A save may have written a new *-SOLVED.json -- refresh the
        # Advanced rail's solved-layer combo so it's pickable without a
        # restart, matching _save_as_layer's own existing behavior.
        self._refresh_layer_lists()

    def _poll_log(self) -> None:
        worker = self.worker
        if worker is None or worker.driver is None:
            return
        entries = worker.driver.log.entries
        if len(entries) > self._log_seen:
            self.session.append_log("\n".join(entries[self._log_seen:]))
            self._log_seen = len(entries)

    def _poll_progress(self) -> None:
        """Reads worker.mailbox -- a Progress tick if one arrived since the
        last poll, None otherwise (the latest-wins throttle). worker.formulation
        is the same instance Driver mutates mid-solve (session.py's module
        docstring): using it rather than worker.driver.formulation avoids a
        redundant None-check, since worker.formulation is set in __init__."""
        worker = self.worker
        if worker is None:
            return
        progress = worker.mailbox.take()
        if progress is None:
            return
        snapshot = Snapshot(
            formulation=worker.formulation, result=progress.result,
            phase=progress.phase, slope=progress.slope,
            slope_current=progress.slope_current, slope_ready=progress.slope_ready,
            elapsed=progress.elapsed, generation=progress.generation)
        self.session.set_snapshot(snapshot, live=True)

    def _stop_polling(self) -> None:
        for attr in ("_log_timer", "_progress_timer"):
            timer = getattr(self, attr, None)
            if timer is not None:
                timer.stop()

    def _stop_solve(self) -> None:
        """The GUI's btnLetsStop equivalent -- see Driver.request_stop's
        docstring for the full VBA-to-Python mapping. During a batch, this
        stops the whole batch (the in-flight recipe still finishes and
        reports its partial Result; no further recipe starts afterward) --
        see BatchWorker.request_stop's docstring."""
        worker = self._active_worker()
        if worker is None:
            return
        worker.request_stop()
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.next_step_button.setEnabled(False)
        self.next_phase_button.setEnabled(False)
        self.statusBar().showMessage("stopping...")

    def _finished(self, formulation, result, log, *,
                  reconcile: bool, phases: tuple[str, ...]) -> None:
        self._solving = False
        self._stop_polling()
        self._poll_log()
        self.progress.setVisible(False)
        self._pre_solve_snapshot = None
        self._set_solve_locked(False)
        self.evaluate_button.setEnabled(True)
        self.solve_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Pause")
        self.next_step_button.setEnabled(False)
        self.next_phase_button.setEnabled(False)
        self.statusBar().showMessage(
            f"{formulation.parameter_set.describe()}  |  "
            f"{formulation.settings.gallons:g} gal at pH "
            f"{formulation.settings.pH:g}")

        self.session.adopt(formulation, Snapshot(formulation=formulation, result=result))
        if reconcile:
            # issue #59 / M7.2: fold this run's answer back into
            # session.edits so the *next* Console run (a different phase
            # selection, or the same one again) continues from here rather
            # than silently re-deriving the chain's original starting
            # point -- see apply_result_as_edits' docstring for why this is
            # the entire "resume from current" mechanism. Not done for
            # evaluate_only, which never moves anything.
            self.session.apply_result_as_edits(
                result, f"Console run: {' → '.join(phases)}")
        if log is not None:
            # The poll timer already streamed every line as it appeared;
            # this reconciles session.log_text with the log's own final
            # str() so a formatting difference between the two can never
            # linger on screen.
            self.session.clear_log()
            self.session.append_log(str(log))
        # adopt() already rendered the settled line (it emits synchronously
        # and _solving is False); this keeps the status explicit rather than
        # dependent on that emit (issue #190).
        self._update_status()

    def _failed(self, message: str) -> None:
        self._solving = False
        self._stop_polling()
        self.progress.setVisible(False)
        self._set_solve_locked(False)
        # The last streamed generation tick is still session.snapshot; a
        # failed solve has no result to adopt, so put back the evaluation
        # the run started from rather than leave a mid-solve snapshot
        # displayed (and savable via Save as layer).
        if self._pre_solve_snapshot is not None:
            self.session.set_snapshot(self._pre_solve_snapshot)
            self._pre_solve_snapshot = None
        self.evaluate_button.setEnabled(True)
        self.solve_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.pause_button.setText("Pause")
        self.next_step_button.setEnabled(False)
        self.next_phase_button.setEnabled(False)
        # Unlike _finished, there's no session.adopt call here (a failure has
        # no result to store), so nothing else would re-render status_label
        # back to the settled line -- do it directly.
        self._update_status()
        self.statusBar().showMessage("failed")
        QMessageBox.critical(self, "Solve failed", message)


def main() -> None:
    configure_qt_platform()
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "assets" / "icon.png")))
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())
