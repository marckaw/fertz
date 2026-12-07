"""Lifecycle-aware refresh delivery for eagerly-built workspace tabs.

Panels retain their models and widgets while hidden.  This gate keeps their
session signal handlers immediate while a tab is current, but reduces a run
of hidden updates to the one strongest operation needed when it becomes
current again.  It deliberately knows nothing about tables: the callbacks
supplied by each panel also keep that panel's auxiliary controls in sync.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Callable

from PySide6.QtCore import QObject


class _Invalidation(IntEnum):
    NONE = 0
    LIVE = 1
    ANNOTATIONS = 2
    SETTLED = 3
    STRUCTURE = 4


class TabRefreshGate(QObject):
    """Defer a tab's refresh callbacks until it is the current tab.

    ``Session`` always emits ``snapshot_changed`` immediately after a
    ``chain_changed`` that installed a new formulation.  A structural
    callback already reads that new snapshot, so the paired settled signal is
    coalesced by snapshot identity.  A genuinely later snapshot is delivered
    normally.
    """

    def __init__(self, session, *, rebuild: Callable[[], None],
                 settled: Callable[[], None] | None = None,
                 live: Callable[[], None] | None = None,
                 annotations: Callable[[], None] | None = None,
                 parent=None):
        super().__init__(parent)
        self._session = session
        self._callbacks = {
            _Invalidation.STRUCTURE: rebuild,
            _Invalidation.SETTLED: settled,
            _Invalidation.LIVE: live,
            _Invalidation.ANNOTATIONS: annotations,
        }
        # Standalone panel construction has historically meant "live now";
        # MainWindow explicitly parks non-current tabs after building them.
        self._active = True
        self._pending = _Invalidation.NONE
        self._chain_snapshot = None

        session.chain_changed.connect(self._on_chain_changed)
        if settled is not None:
            session.snapshot_changed.connect(self._on_snapshot_changed)
        if live is not None:
            session.live_tick.connect(self._on_live_tick)
        if annotations is not None:
            session.annotations_changed.connect(self._on_annotations_changed)

    @property
    def pending(self) -> bool:
        """Whether this hidden tab needs a catch-up refresh."""
        return self._pending is not _Invalidation.NONE

    def set_active(self, active: bool) -> None:
        """Set whether callbacks should run now; catch up on activation."""
        if self._active == active:
            return
        self._active = active
        if active:
            self._flush()

    def _on_chain_changed(self) -> None:
        self._chain_snapshot = self._session.snapshot
        self._deliver(_Invalidation.STRUCTURE)

    def _on_snapshot_changed(self) -> None:
        # Session's paired emit carries exactly the snapshot the structural
        # callback just consumed.  Clear the marker so only that one signal
        # is suppressed; a later evaluation must still refresh the tab.
        if self._chain_snapshot is self._session.snapshot:
            self._chain_snapshot = None
            return
        self._chain_snapshot = None
        self._deliver(_Invalidation.SETTLED)

    def _on_live_tick(self) -> None:
        self._deliver(_Invalidation.LIVE)

    def _on_annotations_changed(self) -> None:
        self._deliver(_Invalidation.ANNOTATIONS)

    def _deliver(self, invalidation: _Invalidation) -> None:
        callback = self._callbacks[invalidation]
        if callback is None:
            return
        if self._active:
            callback()
            return
        self._pending = max(self._pending, invalidation)

    def _flush(self) -> None:
        invalidation = self._pending
        self._pending = _Invalidation.NONE
        if invalidation is _Invalidation.NONE:
            return
        callback = self._callbacks[invalidation]
        if callback is not None:
            callback()


def bind_tab_refresh(widget, session, **callbacks) -> TabRefreshGate:
    """Install and retain a panel's refresh gate on its root widget."""
    gate = TabRefreshGate(session, parent=widget, **callbacks)
    widget._tab_refresh_gate = gate
    return gate
