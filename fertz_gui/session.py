"""
The session -- the one mutable object the whole window shares.

It owns the layer chain, the display `Formulation`, and the current
`Snapshot`, and emits a signal whenever any of those change. Panels connect
to the signal and re-read; they never call each other, and they never hold a
`Formulation` of their own.

The display formulation is deliberately separate from whatever a solve is
running against. `Driver` pins parameters into its formulation's
`ParameterSet` as it works, so sharing one instance between the GUI and a
running solve would have panels reading values that shift underneath them.
`SolveWorker` gets a freshly built formulation; this one stays put.
"""

from __future__ import annotations

import copy
import json
import textwrap
from collections import deque
from contextlib import contextmanager
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoStack

from fertz import Formulation, Result, chelation, paths, store
from fertz.model import MODEL_CONSTANTS, UNIT_CONSTANTS
from fertz.parameters import (EC_SETTING_BOUNDS, ParameterSet,
                              validate_ec_setting)
from fertz.recipes import solved_result_overrides, solved_snapshot_path

from . import flags
from .snapshot import ProgressSample, Snapshot
from .undo import (ApplyResultCommand, ClearEditCommand,
                    ClearProductFieldEditCommand, EditParameterCommand,
                    EditProductFieldCommand, EditProductFieldsCommand)


PROGRESS_HISTORY_MAXLEN = 10_000
"""Cap on Session.progress_history (M13). At the 400ms default poll
interval that's ~66 minutes of a run's own history, or ~16 minutes at the
fastest 100ms setting a user could dial live_interval_spin to -- generous
for a realistic run. A genuinely longer run just loses its oldest samples
and the chart's "whole run" view starts from wherever the buffer begins --
a graceful, deliberate degradation, not a bug."""

DRIFT_TOLERANCE = 1e-9
"""Relative tolerance with an absolute floor, so float noise from
re-resolving the same chain never reads as drift."""


def _drift_close(got: float, expected: float) -> bool:
    return abs(got - expected) <= max(1e-12, abs(expected) * DRIFT_TOLERANCE)


class Session(QObject):
    """Owns the loaded recipe and the latest evaluation of it."""

    snapshot_changed = Signal()
    """A new Snapshot is available, same formulation instance as before --
    only values moved. Panels repaint (refresh_all/refresh_live) rather than
    rebuild, which is what keeps scroll position and selection stable."""

    chain_changed = Signal()
    """The formulation instance itself changed (a recipe reload, or a solve
    finishing with its own fresh formulation) -- row *sets* and every row's
    underlying object references may be stale, so panels must rebuild."""

    log_appended = Signal(str)
    """A chunk of solve-log text arrived. The log panel appends it directly
    rather than resetting, so a long solve does not repaint its whole
    scrollback every tick."""

    log_reset = Signal()
    """The log was cleared -- a new run started."""

    progress_history_reset = Signal()
    """progress_history was cleared -- a new run started (M13). Mirrors
    log_reset exactly, kept separate since a widget watching only the
    history buffer (progress_chart.py) has no reason to also subscribe to
    the unrelated log text."""

    live_tick = Signal()
    """A streamed generation Snapshot arrived mid-solve (set_snapshot(...,
    live=True)). Deliberately distinct from snapshot_changed: a panel that
    rebuild()s/refresh_all()s on every settled evaluation would otherwise do
    so several times a second during a solve -- exactly the per-tick cost
    ColumnSpec.live/refresh_live exist to avoid -- and a full repaint would
    also blow away scroll position and selection on every tick."""

    annotations_changed = Signal()
    """A cell flag (M10) was set or cleared -- annotations.json changed on
    disk. Deliberately its own signal, not folded into snapshot_changed:
    a flag is metadata about a cell, not a fact about the loaded recipe, so
    it can change without any evaluation happening at all. Panels connect
    this to model.refresh_all() the same way they already connect
    snapshot_changed."""

    edit_rejected = Signal(str)
    """A grid `set=` callback decided the user's input can't be honored (the
    message is meant to be shown to the user as-is) and emitted this instead
    of pushing an edit -- e.g. Ingredients' "%" column asking
    `Formulation.solve_share` for a raw weight that would produce an
    unreachable displayed share. Every `set=` callback used to be
    infallible, so there was no feedback path for "I couldn't do that";
    this is the generic one, wired to the status bar in app.py rather than
    each panel inventing its own dialog/tooltip."""

    def __init__(self, data_dir: str | None = None, parent=None):
        super().__init__(parent)
        # None: the data folder `fertz.paths.data_dir()` resolves right now.
        self.data_dir = str(paths.data_dir(data_dir))
        self._parameter_notes: dict[str, str] | None = None
        self.chain: list[str] = []
        self.formulation: Formulation | None = None
        self.snapshot: Snapshot | None = None
        self._product_specs: dict[str, dict] = {}
        # M12.3: Gallons/pH used to live here as plain floats, set only by
        # the rail's spinboxes and stomped into formulation.settings by
        # build_formulation()/reevaluate() -- a stale, disconnected-from-
        # the-chain second source. Gone; formulation.settings.gallons/pH
        # are now always mirrored fresh from the resolved parameter table
        # by Formulation.load()/apply() themselves (issue #63, fixed).
        self.log_text = ""
        self.progress_history: deque[ProgressSample] = deque(
            maxlen=PROGRESS_HISTORY_MAXLEN)
        """M13's rate-history buffer -- one ProgressSample per live tick,
        appended in set_snapshot(..., live=True), cleared alongside the log
        in clear_progress_history(). Bounded (see PROGRESS_HISTORY_MAXLEN)
        unlike log_text, which is a plain unbounded string -- a history of
        floats accumulates much faster than log lines and has no natural
        "tail" a viewer only ever reads the end of."""
        self._annotations_cache: dict | None = None
        """Lazy cache for get_flag -- see _annotation_data()."""

        self.edits: dict[str, Any] = {}
        """Scratch parameter edits, name -> raw value. Never touches disk on
        its own -- M4.4's Save-as-layer writes it out on request. Applied as
        one extra "(edits)" layer through ParameterSet.apply (see
        _rebuild_with_edits), never through ParameterSet.pin(): pin()
        irreversibly drops whatever expression/weight_rule a name carried,
        with no way back short of reconstructing the whole ParameterSet.
        Since a fresh Formulation is rebuilt from defaults+chain+edits on
        every change here, "restore derivation" for an overridden derived
        parameter is simply removing its entry -- the rebuilt chain
        re-derives it from scratch, nothing was ever destroyed."""

        self.product_edits: dict[str, dict[str, Any]] = {}
        """Scratch ingredient-spec edits, product name -> {field: value},
        for fields with no per-recipe parameter of their own (purity, push,
        bounce, minimize, composition, common_name, unit, kind, is_trace --
        see Formulation._build_product for the full list). Unlike self.edits
        this is deliberately NOT cleared in load(): a purity edit describes
        the ingredient itself, not a fact about the currently-loaded chain,
        so it must survive switching recipes. Applied via
        Formulation.load(product_patch=...) in _rebuild_with_edits, and
        written to data/products/<slug>.json by save_product_edits() on
        request -- see that method and Formulation.load's own docstring for
        why patching the spec, not mutating a built Product, is the only
        edit path here too."""

        self._product_edit_mtimes: dict[str, float] = {}
        """product name -> the mtime data/products/<slug>.json had when its
        *first* pending edit was made (set in edit_product_field, cleared
        alongside product_edits). save_product_edits' mtime guard needs
        this, not a fresh read at save time -- see edit_product_field's
        docstring."""

        self._baseline_parameters: dict[str, Any] = {}
        """The resolved parameter table with self.edits empty, captured once
        per chain load. edit_parameter() compares against this (not against
        whatever is currently displayed) to decide whether a round-tripped
        edit should drop itself back out of self.edits -- comparing against
        the live snapshot instead would be comparing an edited value against
        itself once a name already has a pending edit."""

        self.snapshot_drift: list[tuple[str, float, float]] | None = None
        """Issue #88: (name, stored, fresh) for every full-snapshot key that
        no longer matches this chain's fresh resolve, or None -- not an
        empty list -- when there is no drift *claim* to make at all (no
        -SOLVED residual in self.chain, or that residual predates issue #88
        and has no solved_snapshots/ file yet). Computed once per load/
        refresh_catalog, from the edit-free resolve (a pending edit is not
        drift), inside _rebuild_with_edits and before chain_changed/
        snapshot_changed emit -- Qt's default same-thread connection runs a
        slot synchronously during .emit(), so a listener reading this from
        either signal must already see it current."""

        self.undo_stack = QUndoStack(self)
        """One stack for every parameter edit. push_edit/push_clear_edit are
        the entry points -- callers never touch edit_parameter/clear_edit
        directly if the change should be undoable, which both of the M4.3
        UI paths (a grid cell commit, the parameters panel's right-click
        override/restore) are."""

    # -- loading ------------------------------------------------------------

    @contextmanager
    def _transaction(self):
        """Restore chain/edits/product_edits if the body raises.

        Every mutator below changes that state and then calls
        _rebuild_with_edits(); a failing rebuild (a malformed layer, a
        scratch edit the model rejects) used to leave the new, unbuildable
        state in place while self.formulation/self.snapshot still showed the
        old one -- a half-changed session. _rebuild_with_edits assigns its
        results only after everything succeeded, so restoring these three
        fields (plus the first-edit mtimes) makes the failure atomic."""
        saved = (list(self.chain), dict(self.edits),
                 copy.deepcopy(self.product_edits),
                 dict(self._product_edit_mtimes))
        try:
            yield
        except Exception:
            (self.chain, self.edits, self.product_edits,
             self._product_edit_mtimes) = saved
            raise

    def load(self, chain: list[str] | None = None) -> None:
        """Build the display formulation and score its starting point.

        Always evaluates: every getter in rows.py reads through a Snapshot,
        so having one from the moment a recipe loads removes a "no result
        yet" branch from every panel. One evaluate is roughly a millisecond.

        Discards any pending parameter edits and the undo history -- they
        were scratch state against the previous chain, and a newly loaded
        chain isn't guaranteed to have the same parameters available to
        edit (an undo from a different recipe would replay a stale edit
        onto it). Transactional: if the new chain fails to build, the
        previous chain and edits are restored and the error re-raised.
        """
        with self._transaction():
            if chain is not None:
                self.chain = list(chain)
            self.edits = {}
            self._rebuild_with_edits(rebaseline=True)
        self._annotations_cache = None
        self.undo_stack.clear()

    def refresh_catalog(self) -> None:
        """Re-read product/default files without discarding scratch edits.

        Creation uses this after its three guarded writes.  Unlike ``load``,
        it deliberately retains pending recipe parameters, product edits,
        and the undo history so adding a product is not a hidden revert.
        """
        with self._transaction():
            self._rebuild_with_edits(rebaseline=True)

    def build_formulation(self) -> Formulation:
        """A fresh formulation on the current chain, with no parameter
        edits layer -- but WITH any pending ingredient-spec edits
        (product_edits) applied, since those aren't chain-scoped scratch
        state the way self.edits is; a background solve should see the
        same ingredient definitions the display does. Callers that hand
        one to a background solve must use this rather than reusing
        self.formulation -- see the module docstring.

        Deliberately still edit-free: a caller decides whether the
        formulation it's building needs self.edits layered on, the same way
        it already decides about product_edits via product_patch= --
        _rebuild_with_edits (below) wants it, app.py's _run() wants it too
        (issue #59 -- a background solve silently ignoring a pending
        parameter edit), a caller only inspecting the archived chain's own
        values might not. Call _apply_edits_layer() on the result if it
        should reflect self.edits."""
        # issue #63, fixed: Formulation.load() now mirrors the resolved
        # chain's Gallons/pH/Min_ml/Min_mg/Min_qt into formulation.settings
        # itself, so no extra .apply() is needed here anymore.
        return Formulation.load(
            self.data_dir, overrides=tuple(self.chain),
            product_patch=self.product_edits or None)

    def _apply_edits_layer(self, formulation: Formulation) -> None:
        """Layer self.edits onto `formulation` as a live "(edits)" override
        -- factored out of _rebuild_with_edits (issue #59) so any freshly
        built Formulation can get the same treatment as the display one,
        not just self.formulation itself. ParameterSet has no "unapply", so
        this only ever makes sense right after a fresh build, never on a
        formulation that might already carry a previous "(edits)" layer."""
        if self.edits:
            formulation.parameter_set.available["(edits)"] = {
                name: {"value": value} for name, value in self.edits.items()}
            formulation.apply("(edits)")

    def _rebuild_with_edits(self, *, rebaseline: bool = False) -> None:
        """The one path that turns self.chain + self.edits into a scored
        display Formulation. ParameterSet has no "unapply" -- the only
        correct way to reflect a changed or removed edit is to rebuild fresh
        from defaults+chain and re-apply everything, including a live
        "(edits)" layer holding whatever is currently in self.edits. Always
        rebuilds a fresh Formulation (fresh Product objects too), so this
        emits chain_changed like adopt() does, not just snapshot_changed --
        every row's object reference is stale after this, even though the
        chain of named layers hasn't changed.

        `rebaseline=True` (load/refresh_catalog) also recaptures
        _baseline_parameters and snapshot_drift from the *edit-free*
        resolve, before the signals emit. Both are statements about the
        chain's own values, so a pending edit must never count toward them
        (drift would otherwise report the user's own edit as data drift).

        Nothing on self is assigned until the build and the evaluation have
        both succeeded, so a failing rebuild leaves the previous
        formulation/snapshot untouched (see _transaction).
        """
        formulation = self.build_formulation()
        self._apply_edits_layer(formulation)
        snapshot = Snapshot.evaluate(formulation)
        baseline = None
        if rebaseline:
            baseline = (dict(snapshot.parameters) if not self.edits else dict(
                Snapshot.evaluate(self.build_formulation()).parameters))
        self.formulation = formulation
        self._product_specs = {
            entry.get("name"): entry
            for entry in formulation.spec.get("products", [])}
        self.snapshot = snapshot
        if baseline is not None:
            self._baseline_parameters = baseline
            self.snapshot_drift = self._compute_snapshot_drift(baseline)
        self.chain_changed.emit()
        self.snapshot_changed.emit()

    def _compute_snapshot_drift(
            self, fresh: dict) -> list[tuple[str, float, float]] | None:
        """Issue #88's load-time diff: has data/ drifted since this chain's
        -SOLVED residual (if any) was last saved?

        None means "nothing to compare" (no residual in the chain, or one
        that predates this feature and has no solved_snapshots/ file) --
        deliberately distinct from an empty list, which means "compared and
        found no drift." Only numeric non-bool keys present in the *stored*
        snapshot are compared: a key the fresh table has that the snapshot
        doesn't is expected growth (a name added since that solve), not
        drift, and the reverse can't happen since solved_snapshot_payload
        always captures the complete table of its own moment.
        """
        residual = next((name for name in self.chain
                         if name.endswith("-SOLVED")), None)
        if residual is None:
            return None
        path = solved_snapshot_path(self.data_dir, residual.removesuffix("-SOLVED"))
        if not path.exists():
            return None
        stored = json.loads(path.read_text())
        drift = []
        for name, value in stored.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            current = fresh.get(name)
            if not isinstance(current, (int, float)) or isinstance(current, bool):
                continue
            if not _drift_close(current, value):
                drift.append((name, value, current))
        return drift

    def edit_parameter(self, name: str, value: Any) -> None:
        """Set (or clear, on a round trip back to baseline) one scratch
        edit, and rebuild+rescore immediately.

        Synchronous rather than debounced: a table cell editor commits once
        per completed edit (Enter/Tab/losing focus), not per keystroke, so
        there is no keystroke storm here to coalesce. Debouncing would also
        mean the just-edited cell briefly redisplaying its old value until
        the timer fires, which would read as the edit having been dropped --
        Snapshot is documented as a coherent, immutable view (see
        snapshot.py's module docstring), so there is no "poke the new value
        in without recomputing everything else" shortcut available that
        keeps that guarantee. If rapid multi-cell edits ever prove visibly
        janky in practice, that is the point to revisit this, not before.
        """
        if name == "TRACE_FLOOR":
            ParameterSet.validate_trace_floor(value)
        if name in chelation.SETTING_BOUNDS:
            chelation.validate_setting(name, value)
        if name in EC_SETTING_BOUNDS:
            validate_ec_setting(name, value, self._ec_context())
        with self._transaction():
            if value == self._baseline_parameters.get(name):
                self.edits.pop(name, None)
            else:
                self.edits[name] = value
            self._rebuild_with_edits()

    def _ec_context(self, extra: dict | None = None) -> dict:
        """EC_Min / EC_Max as they stand (baseline, then pending edits, then
        ``extra``), for the EC_Min < EC_Max check (#169)."""
        context = {name: self.edits.get(name, self._baseline_parameters.get(name))
                   for name in ("EC_Min", "EC_Max")}
        for name in context:
            if extra and name in extra:
                context[name] = extra[name]
        return context

    def clear_edit(self, name: str) -> None:
        """Remove one pending edit outright, whatever its value -- "restore
        derivation" for an overridden derived parameter (see
        undo.ClearEditCommand's docstring for why this must not reuse
        edit_parameter's baseline-comparison path), or a plain "revert this
        cell" for any other."""
        if name not in self.edits:
            return
        with self._transaction():
            del self.edits[name]
            self._rebuild_with_edits()

    def is_edited(self, name: str) -> bool:
        return name in self.edits

    def edited_value(self, name: str) -> Any:
        return self.edits.get(name)

    def clear_edits(self, names: list[str] | None = None) -> None:
        """Discard pending edits and rebuild clean once -- "revert all"
        (names=None, the default) or the cleanup step after a successful
        Save-as-layer (M4.4; M12.7 narrowed this to just the names actually
        saved, leaving an unsaved selection pending). A single rebuild no
        matter how many names are dropped -- looping clear_edit() per name
        would run _rebuild_with_edits (a full re-resolve + rescore) once per
        name instead of once total. Not undoable on its own (a bulk action;
        M4.4 can reconsider if that proves to matter) -- undo.py's commands
        are both single-parameter."""
        if names is None:
            if not self.edits:
                return
        elif not any(name in self.edits for name in names):
            return
        with self._transaction():
            if names is None:
                self.edits = {}
            else:
                for name in names:
                    self.edits.pop(name, None)
            self._rebuild_with_edits()

    def apply_result_as_edits(self, result: Result, label: str) -> None:
        """Reconcile a Console-triggered run's winning vector and solved
        benchmarks back into self.edits -- the entire mechanism behind M7's
        "resume from current": there is no separate resume flag or vector
        plumbing, the next Console run's build_formulation() already reflects
        this one's answer because it's sitting in self.edits like any other
        edit, exactly the way a manual grid edit would (and it's equally
        undoable, and equally offered by "Save as layer...").

        Only ever called after a Console-triggered solve -- never after the
        rail's own Evaluate/Solve buttons, which keep their existing
        "always rebuild fresh from chain+edits, ignore whatever a search
        last computed" behavior unchanged.

        Pushes one ApplyResultCommand (redo/undo swap the whole edits dict
        in one shot) rather than looping push_edit per changed product:
        free_products() can run into the dozens, and edit_parameter's own
        per-call _rebuild_with_edits() -- fine for a single grid-cell
        commit -- would mean that many full Formulation reloads for what is
        conceptually one action and one undo step.

        The "which solved values, keyed by which parameter" walk itself is
        solved_result_overrides (fertz/recipes.py, factored out in
        M7.6 so the GUI's batch auto-save can reuse it); this method's own
        contribution on top is the baseline-diff filtering -- an edit that
        round-trips back to the chain's own starting value is dropped
        rather than recorded, same as edit_parameter's own baseline check.
        """
        if self.formulation is None:
            return
        new_edits = dict(self.edits)
        for key, value in solved_result_overrides(
                self.formulation, result).items():
            baseline = self._baseline_parameters.get(key)
            if isinstance(baseline, (int, float)) and float(value) == float(baseline):
                new_edits.pop(key, None)
            else:
                new_edits[key] = value
        if new_edits == self.edits:
            return
        self.undo_stack.push(ApplyResultCommand(self, self.edits, new_edits, label))

    # -- ingredient-spec edits (M5.1) ----------------------------------------
    # Purity, push, bounce, minimize, composition, common_name, unit, kind,
    # is_trace -- plain fields on a product's own data/products/<slug>.json,
    # with no per-recipe parameter (unlike On_*/Static_*, which stay on the
    # edit_parameter/push_edit path above). Same edit/undo/dirty shape as
    # parameters, keyed by (product name, field) instead of a bare name.

    def _load_product_raw(self, product: str) -> tuple[dict | None, float | None]:
        """The on-disk dict and mtime for one product, ignoring any pending
        edit. Reads store.load_product fresh rather than
        self.product_spec(product) precisely because the latter reflects
        the *display* formulation, which _rebuild_with_edits already
        patched with self.product_edits -- comparing a round-tripped edit
        against that would compare it against itself, the same trap
        _baseline_parameters exists to avoid for parameters."""
        slug = store.slugify(product)
        try:
            return store.load_product(self.data_dir, slug)
        except FileNotFoundError:
            return None, None

    def _product_baseline(self, product: str, field: str) -> Any:
        raw, _ = self._load_product_raw(product)
        return raw.get(field) if raw is not None else None

    def edit_product_field(self, product: str, field: str, value: Any) -> None:
        """Set (or clear, on a round trip back to the on-disk value) one
        pending ingredient-field edit, and rebuild+rescore immediately --
        same synchronous shape as edit_parameter, for the same reason (a
        grid cell commits once per completed edit, not per keystroke).

        The first field edited on a given product records that product's
        current mtime in _product_edit_mtimes -- the "since it was loaded"
        moment save_product_edits' mtime guard needs. Deliberately NOT a
        fresh read at save time: re-reading the file right before checking
        its mtime against itself would make the guard a no-op, since it
        would always match what was just read (caught by M5.1's own
        smoke test before this comment existed)."""
        self.edit_product_fields(product, {field: value})

    def edit_product_fields(self, product: str, values: dict[str, Any]) -> None:
        """Apply related product fields and rebuild exactly once.

        This is the atomic counterpart to ``edit_product_field`` for UI
        controls whose persisted fields form one invariant. It reads the
        product baseline once, retains the first-edit mtime guard, and emits
        one coherent formulation/snapshot after every field has been merged.
        """
        if not values:
            return
        raw, mtime = self._load_product_raw(product)
        pending = dict(self.product_edits.get(product, {}))
        for field, value in values.items():
            baseline = raw.get(field) if raw is not None else None
            if value == baseline:
                pending.pop(field, None)
            else:
                pending[field] = value
        with self._transaction():
            if pending:
                if product not in self.product_edits:
                    self._product_edit_mtimes[product] = mtime
                self.product_edits[product] = pending
            else:
                self.product_edits.pop(product, None)
                self._product_edit_mtimes.pop(product, None)
            self._rebuild_with_edits()

    def clear_product_field_edit(self, product: str, field: str) -> None:
        """Remove one pending ingredient-field edit outright, whatever its
        value -- "revert this cell," the ingredient-spec analogue of
        clear_edit."""
        if field not in self.product_edits.get(product, {}):
            return
        with self._transaction():
            del self.product_edits[product][field]
            if not self.product_edits[product]:
                del self.product_edits[product]
                self._product_edit_mtimes.pop(product, None)
            self._rebuild_with_edits()

    def is_product_field_edited(self, product: str, field: str) -> bool:
        return field in self.product_edits.get(product, {})

    def product_field_value(self, product: str, field: str,
                             default: Any = None) -> Any:
        return self.product_edits.get(product, {}).get(field, default)

    def save_product_edits(self) -> list[str]:
        """Write every pending ingredient-field edit to
        data/products/<slug>.json via fertz.store, one product at a time.
        Returns the product names that failed -- a StaleWriteError, meaning
        something else changed that file since it was loaded, or the file
        vanished outright -- with their edits left in place so nothing is
        lost; every product not in the returned list saved cleanly and had
        its pending edits cleared. Always rebuilds afterward: even a
        product that failed shows the same value either way (the patch is
        still in product_edits), and any that saved now reads identically
        straight off disk."""
        failed = []
        for product in list(self.product_edits):
            slug = store.slugify(product)
            try:
                raw, _ = store.load_product(self.data_dir, slug)
            except FileNotFoundError:
                failed.append(product)
                continue
            merged = dict(raw, **self.product_edits[product])
            # expected_mtime is the mtime recorded when this product's
            # first pending edit was made (edit_product_field), NOT a
            # fresh read here -- see that method's docstring for why a
            # fresh read would make this guard a permanent no-op.
            try:
                store.save_product(
                    self.data_dir, merged,
                    expected_mtime=self._product_edit_mtimes.get(product))
            except store.StaleWriteError:
                failed.append(product)
                continue
            del self.product_edits[product]
            self._product_edit_mtimes.pop(product, None)
        self._rebuild_with_edits()
        return failed

    # -- undo ----------------------------------------------------------------

    def push_edit(self, name: str, value: Any) -> None:
        """The undoable entry point for setting one parameter -- what a grid
        cell's delegate commit and the parameters panel's "override with a
        literal" action both call, instead of edit_parameter directly.
        Pushing a command onto QUndoStack calls its redo() immediately,
        which is what actually applies the edit."""
        if not name:
            # A cell with no backing parameter must never push an edit under
            # the key None -- see the panels' editable= guards.
            return
        if (name == "TRACE_FLOOR" or name in chelation.SETTING_BOUNDS
                or name in EC_SETTING_BOUNDS):
            try:
                if name == "TRACE_FLOOR":
                    ParameterSet.validate_trace_floor(value)
                elif name in EC_SETTING_BOUNDS:
                    validate_ec_setting(name, value, self._ec_context())
                else:
                    chelation.validate_setting(name, value)
            except ValueError as exc:
                self.edit_rejected.emit(str(exc))
                return
        old = self.edits.get(name, self._baseline_parameters.get(name))
        if old == value:
            return
        self.undo_stack.push(EditParameterCommand(self, name, old, value))

    def push_edits(self, values: dict[str, Any], label: str) -> None:
        """Set several parameters as ONE undo step with one rebuild -- the
        multi-parameter sibling of push_edit, for an edit that is
        inherently more than one dial (a "%" edit on a lone buffer member
        moves P_Buffer_Total and the member's own weight together, issue
        #185). Same baseline round-trip rule as edit_parameter: a value
        equal to the chain's own starting value drops the edit instead of
        recording it. A single-entry dict is just push_edit."""
        values = {name: value for name, value in values.items() if name}
        try:
            if "TRACE_FLOOR" in values:
                ParameterSet.validate_trace_floor(values["TRACE_FLOOR"])
            for name in chelation.SETTING_BOUNDS:
                if name in values:
                    chelation.validate_setting(name, values[name])
            ec_after = self._ec_context(values)
            for name in EC_SETTING_BOUNDS:
                if name in values:
                    validate_ec_setting(name, values[name], ec_after)
        except ValueError as exc:
            self.edit_rejected.emit(str(exc))
            return
        if len(values) == 1:
            ((name, value),) = values.items()
            self.push_edit(name, value)
            return
        new_edits = dict(self.edits)
        for name, value in values.items():
            if value == self._baseline_parameters.get(name):
                new_edits.pop(name, None)
            else:
                new_edits[name] = value
        if new_edits == self.edits:
            return
        self.undo_stack.push(
            ApplyResultCommand(self, self.edits, new_edits, label))

    def push_clear_edit(self, name: str) -> None:
        """The undoable entry point for clear_edit -- "restore derivation."
        A no-op (no command pushed) when there is nothing to restore, so a
        stale/disabled menu action firing twice can't corrupt the stack."""
        if name not in self.edits:
            return
        self.undo_stack.push(ClearEditCommand(self, name, self.edits[name]))

    def push_product_field_edit(self, product: str, field: str,
                                 value: Any) -> None:
        """The undoable entry point for setting one ingredient-spec field --
        what a grid cell's delegate commit on the Ingredients panel, and
        the ingredient editor dialog (M5.2), both call instead of
        edit_product_field directly."""
        old = self.product_edits.get(product, {}).get(
            field, self._product_baseline(product, field))
        if old == value:
            return
        self.undo_stack.push(
            EditProductFieldCommand(self, product, field, old, value))

    def push_product_field_edits(self, product: str, values: dict[str, Any],
                                 label: str) -> None:
        """Push one atomic, undoable product-field update.

        Kept internal to the GUI session contract: inline single-cell edits
        continue through ``push_product_field_edit`` while paired editor
        controls use this to avoid a transient half-written spec.
        """
        if not values:
            return
        raw, _ = self._load_product_raw(product)
        pending = self.product_edits.get(product, {})
        old = {
            field: pending.get(field, raw.get(field) if raw is not None else None)
            for field in values
        }
        if old == values:
            return
        self.undo_stack.push(EditProductFieldsCommand(
            self, product, old, values, label))

    def push_clear_product_field_edit(self, product: str, field: str) -> None:
        """The undoable entry point for clear_product_field_edit. A no-op
        (no command pushed) when there is nothing to restore."""
        if field not in self.product_edits.get(product, {}):
            return
        self.undo_stack.push(ClearProductFieldEditCommand(
            self, product, field, self.product_edits[product][field]))

    def reevaluate(self) -> None:
        """Re-score the display formulation in place. Nothing here changes
        which override layers are applied, so formulation.settings is
        already correctly mirrored from whenever this formulation was last
        built (Formulation.load()/apply() -- see issue #63) -- no need to
        re-run that mirror just to re-score."""
        if self.formulation is None:
            return
        self.snapshot = Snapshot.evaluate(self.formulation)
        self.snapshot_changed.emit()

    def adopt(self, formulation: Formulation, snapshot: Snapshot) -> None:
        """Adopt a formulation and snapshot built elsewhere -- a solve
        finishing on its own worker-owned Formulation (see the module
        docstring on why that is a separate instance from self.formulation).

        Emits chain_changed, not just snapshot_changed: every ProductRow
        holds a reference to a specific Product instance, and
        Formulation.__init__ builds fresh Product objects on every load, so
        a new formulation instance means every row's reference is stale even
        though the chain of override layers has not changed.
        """
        self.formulation = formulation
        self._product_specs = {
            entry.get("name"): entry
            for entry in formulation.spec.get("products", [])}
        self.snapshot = snapshot
        self.chain_changed.emit()
        self.snapshot_changed.emit()

    def set_snapshot(self, snapshot: Snapshot, *, live: bool = False) -> None:
        """Adopt a snapshot against the *same* formulation instance -- a
        streamed generation tick (`live=True`) or a plain re-evaluate
        (`live=False`). Cheaper than adopt(): row objects stay valid, so
        this only repaints. `live=True` emits live_tick, not
        snapshot_changed -- see live_tick's docstring for why the two must
        stay separate signals. Also appends to progress_history (M13) on a
        live tick only -- a plain re-evaluate has no rate to plot and would
        otherwise inject a spurious, un-timed point into the trend."""
        self.snapshot = snapshot
        if live:
            self.progress_history.append(ProgressSample.from_snapshot(snapshot))
        (self.live_tick if live else self.snapshot_changed).emit()

    def append_log(self, text: str) -> None:
        if not text:
            return
        self.log_text += text
        self.log_appended.emit(text)

    def clear_log(self) -> None:
        self.log_text = ""
        self.log_reset.emit()

    def clear_progress_history(self) -> None:
        self.progress_history.clear()
        self.progress_history_reset.emit()

    # -- provenance ---------------------------------------------------------

    def product_spec(self, name: str) -> dict:
        """The raw spec entry for one product -- fields `Product` itself drops
        (common_name) lives only here until B6 carries them onto the
        dataclass. Indexed at load: this is read per cell per repaint, so a
        scan over the product list would be paid thousands of times a
        second once live updates land."""
        return self._product_specs.get(name, {})

    def is_derived(self, name: str) -> bool:
        """A formula output rather than a stored input."""
        if self.formulation is None:
            return False
        entry = self.formulation.spec.get("scalars", {}).get(name) or {}
        if entry.get("derived"):
            return True
        parameters = self.formulation.parameter_set
        return (name in getattr(parameters, "_expressions", {})
                or name in getattr(parameters, "_weight_rules", {}))

    def origin_of(self, name: str) -> str:
        """Which applied layer last set a parameter, or one of three other
        tiers a resolved name can come from instead (M19.1 -- confirmed by a
        no-live-solve check that "blank means untouched default" was wrong;
        104 of 387 names on a bare default load fell through all three of
        the tiers this method used to check, all real, none actually blank):

            "defaults"  a literal key of data/defaults.json, untouched by
                        any applied override layer.
            "computed"  a formula output seeded from Formulation.baseline /
                        spec["scalars"] (data/scalars.json) -- never a
                        settable input, so never stored in defaults.json/
                        overrides at all (e.g. every *_Min_Norm, *_Total,
                        *_Rate, HCO3_Capacity, Score/Quality/Model and their
                        siblings, the solved P_* ingredient proportions).
                        Named "TEST" before issue #112's full migration of
                        every settable scalars.json input out to
                        defaults.json -- with that migration done, nothing
                        landing in this tier is a provisional or
                        not-yet-migrated value any more, so the label no
                        longer needs to read that way.
            "constant"  a Python-only physical/unit constant
                        (fertz.model.UNIT_CONSTANTS or MODEL_CONSTANTS,
                        e.g. HCO3_pKa), never on the sheet as a defined name.

        A remaining "" should not be reachable -- every name in a resolved
        parameter table traces to one of these four sources -- so it would
        mean a fifth, still-unaccounted-for source turned up; worth treating
        as a bug report if it ever happens, not as "no origin to show"."""
        if self.formulation is None:
            return ""
        parameters = self.formulation.parameter_set
        for layer in reversed(parameters.applied):
            if name in parameters.available.get(layer, {}):
                return layer
        if name in getattr(parameters, "defaults", {}):
            return "defaults"
        if name in self.formulation.spec.get("scalars", {}):
            return "computed"
        if name in UNIT_CONSTANTS or name in MODEL_CONSTANTS:
            return "constant"
        return ""

    def describe_parameter(self, name: str | None) -> str:
        """The tooltip shown on any cell backed by a named parameter."""
        if not name:
            return ""
        if self.snapshot is None:
            return name
        parts = [name]
        value = self.snapshot.parameters.get(name)
        if value is not None:
            parts.append(f"= {value}")
        origin = self.origin_of(name)
        if origin:
            parts.append(f"from {origin}")
        if self.is_derived(name):
            parts.append("[derived]")
        text = "  ".join(parts)
        note = self.parameter_note(name)
        if note:
            text += "\n" + "\n".join(textwrap.wrap(note, 90))
        return text

    def parameter_note(self, name: str) -> str:
        """The `note` field of `name`'s data/defaults.json entry (sourcing,
        judgment or placeholder flags; ParameterSet itself reads only
        "value"), or "". Read once per session (issue #202)."""
        if self._parameter_notes is None:
            try:
                defaults, _ = store.load_defaults(self.data_dir)
            except (OSError, ValueError):
                defaults = {}
            self._parameter_notes = {
                key: entry["note"] for key, entry in defaults.items()
                if isinstance(entry, dict) and isinstance(entry.get("note"), str)}
        return self._parameter_notes.get(name, "")

    def describe_chain(self) -> str:
        if self.formulation is None:
            return "nothing loaded"
        return self.formulation.parameter_set.describe()

    # -- cell annotations (M10) ----------------------------------------

    def chain_key(self) -> str:
        """The key a recipe-scoped flag is filed under in annotations.json's
        "recipes" bucket -- the resolved chain, joined so it's stable for
        both a named SAVED_RECIPES chain and a custom Advanced-section
        combination alike (session.chain has no single human name for the
        latter). "+" rather than "-", since a layer token can itself
        contain "-" (e.g. "LEAFY-100")."""
        return "+".join(self.chain)

    def _annotation_data(self) -> dict:
        """Cached whole-file load -- get_flag is called once per visible
        cell on every repaint (tablemodel.flag_at), so re-reading
        annotations.json from disk on every call would mean a JSON parse
        per cell. Invalidated by any set_flag/clear_flag through this
        session; an external hand-edit of the file mid-session (rare, same
        assumption every other cached read in this app already makes)
        needs a fresh load() to pick up."""
        if self._annotations_cache is None:
            self._annotations_cache = flags.load_annotations(self.data_dir)
        return self._annotations_cache

    def flag_records(self, bucket: str, key1: str, key2: str | None = None) -> dict:
        """Exact and effective scoped records for FlagDialog."""
        return flags.scope_records(
            self._annotation_data(), flags.CellKey(bucket, key1, key2), self.chain)

    def resolved_flag(self, bucket: str, key1: str,
                      key2: str | None = None) -> flags.ResolvedFlag | None:
        return flags.resolve_cell(
            self._annotation_data(), flags.CellKey(bucket, key1, key2), self.chain)

    def get_flag(self, bucket: str, key1: str,
                 key2: str | None = None) -> dict[str, Any] | None:
        resolved = self.resolved_flag(bucket, key1, key2)
        return resolved.flag if resolved else None

    def set_scoped_flag(self, bucket: str, key1: str, key2: str | None,
                        target: flags.FlagTarget, *,
                        color: str | None | flags._Unset = flags.UNSET,
                        comment: str | None | flags._Unset = flags.UNSET) -> None:
        flags.set_scoped_flag(self.data_dir, flags.CellKey(bucket, key1, key2), target,
                              color=color, comment=comment)
        self._annotations_cache = None
        self.annotations_changed.emit()

    def clear_scoped_flag(self, bucket: str, key1: str, key2: str | None,
                          target: flags.FlagTarget, *, whole_group: bool = True) -> None:
        flags.clear_scoped_flag(self.data_dir, flags.CellKey(bucket, key1, key2), target,
                                whole_group=whole_group)
        self._annotations_cache = None
        self.annotations_changed.emit()
