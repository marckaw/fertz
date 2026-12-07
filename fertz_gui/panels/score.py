"""
Score breakdown -- every term Quality/Nudges/Shapers(Internal)/
Shapers(External) actually add, itemized (M6).

The sheet never showed this at all: B87/B89/B91/B92/B93 are SUM formulas
over a few dozen cells apiece, and TEST has no equivalent of "which of those
cells is actually costing score right now." `Result.breakdown` is the same
list `_quality`/`_nudges`/`_shapers_internal`/`_shapers_external` build for
themselves and normally discard -- this panel only reads it.

Every row here is None-safe against a Result with no breakdown attached.
Live-solve ticks do carry one now (issue #189): Driver._search evaluates each
generation's best with breakdown=True, at roughly the same cost, on the
solver thread (Formulation.evaluate is not thread-safe, so the GUI cannot do
it). A row reads its term from the *current* snapshot's breakdown
(BreakdownRow.live_value), so a percentage's numerator and denominator come
from the same result; the stored value is only the fallback for a tick
without one (phase-start/-end notifications). The grid is rebuilt only when
the breakdown's key set changes (a term appearing or vanishing); otherwise a
tick just repaints the live columns.
"""

from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..columns import ColumnSpec, columns_for, register_columns
from ..registry import panel
from ..rows import BreakdownRow, SectionRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, make_grid

PANEL = "score"

_BUCKET_TITLES = [
    ("quality", "Quality terms"),
    ("nudge", "Nudges"),
    ("shaper_internal", "Shapers (internal)"),
    ("shaper_external", "Shapers (external)"),
]


def _bucket_heat(row: BreakdownRow) -> float:
    """Warm as a term accounts for more of its own bucket -- the reason
    this panel exists is to show which few cells are actually binding."""
    return min(abs(row.percent_of_bucket), 1.0)


def _score_heat(row: BreakdownRow) -> float:
    """Warm as a term accounts for more of the overall score."""
    return min(abs(row.percent_of_score), 1.0)


# No explicit widths for this whole panel except `key` below -- M9.4's
# display-width fitting (views.apply_widths()) sizes every other column
# correctly off real content, confirmed by an offscreen smoke test
# against three real chains (LEAFY-100, SUCCZ-60-ACID, LEAFY-100-ACID).
register_columns(PANEL, [
    # `key`'s one exception: confirmed by that same smoke test that
    # the prior Qt content scan sized this column 3px short of its own
    # real longest value ("shaper_internal.push.Mg(C2H4NO2)2", a
    # per-product push term's dotted path -- present, and clipped with a
    # visible "..." ellipsis, in all three chains checked), not a guess --
    # this is exactly the "genuine case Qt's own sizing gets wrong"
    # ColumnSpec.width's docstring keeps the field for.
    ColumnSpec(key="key", title="Term", kind="text", tone="plain",
               width=236, get=lambda r: r.key),
    ColumnSpec(key="value", title="Value", fmt="{:.4f}", live=True,
               get=lambda r: r.live_value,
               tooltip=lambda r: "this term's own contribution"),
    ColumnSpec(key="pct_bucket", title="% of bucket", kind="percent",
               fmt="{:.1%}", live=True, heat=_bucket_heat,
               get=lambda r: r.percent_of_bucket,
               tooltip=lambda r: ("this term's share of its own bucket "
                                  "(Quality/Nudges/Shapers) -- blank for a "
                                  "Totals row, which already is its bucket")),
    ColumnSpec(key="pct_score", title="% of score", kind="percent",
               fmt="{:.1%}", live=True, heat=_score_heat,
               get=lambda r: r.percent_of_score,
               tooltip=lambda r: "this term's share of the total Score (B86)"),
])


_BUCKET_ATTRS = {
    "quality": "quality",
    "nudge": "nudges",
    "shaper_internal": "shapers_internal",
    "shaper_external": "shapers_external",
}


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []
    result = session.snapshot.result
    if result.breakdown is None:
        return []

    rows: list = [SectionRow("Totals")]
    rows.extend(
        BreakdownRow(session=session, key=bucket,
                    value=getattr(result, _BUCKET_ATTRS[bucket]))
        for bucket, _ in _BUCKET_TITLES)

    by_bucket: dict[str, list[tuple[str, float]]] = {}
    for key, value in result.breakdown:
        by_bucket.setdefault(key.split(".", 1)[0], []).append((key, value))

    for bucket, title in _BUCKET_TITLES:
        items = by_bucket.get(bucket, [])
        if not items:
            continue
        rows.append(SectionRow(f"{title}  ({len(items)})"))
        rows.extend(BreakdownRow(session=session, key=key, value=value)
                   for key, value in items)
    return rows


@panel(key=PANEL, title="Score", order=30)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("score", row.key, spec.key))
    view = make_grid(model, panel_key=PANEL)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view)

    shown_keys: list[tuple[str, ...] | None] = [None]

    def breakdown_keys() -> tuple[str, ...] | None:
        snapshot = session.snapshot
        breakdown = snapshot.result.breakdown if snapshot is not None else None
        return None if breakdown is None else tuple(key for key, _ in breakdown)

    def rebuild() -> None:
        shown_keys[0] = breakdown_keys()
        model.rebuild()

    def repaint(repaint_rows) -> None:
        """Repaint in place, unless the incoming breakdown has a different
        key set than the rows on screen -- then the row set itself changed."""
        keys = breakdown_keys()
        if keys is not None and keys != shown_keys[0]:
            rebuild()
        else:
            repaint_rows()

    bind_tab_refresh(widget, session, rebuild=rebuild,
                     settled=lambda: repaint(model.refresh_all),
                     live=lambda: repaint(model.refresh_live),
                     annotations=model.refresh_all)
    return widget
