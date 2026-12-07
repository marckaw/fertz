"""
An immutable view bundle -- the only thing panels are allowed to read.

Panels never touch a live `Formulation`. `Driver` mutates the formulation it
is solving (`Driver._set` -> `ParameterSet.pin`, called from `_prepare`,
`_rescale` and `_minimize_step`), so a panel reaching into the formulation
mid-solve would be reading a value that changes underneath it. A `Snapshot`
pairs a `Result` with the formulation it was produced from and is never
mutated afterward, which makes it safe to hand across threads by reference:
`Formulation.evaluate` builds fresh dicts on every call, and nothing writes
back into a returned `Result`.

`parameters` is `result.parameters` -- the fully resolved flat table, after
the fixed-point loop. Read target weights and ceilings from here, not from a
fresh `formulation.parameters()` call, so every cell in a repaint agrees with
every other.
"""

from __future__ import annotations

from dataclasses import dataclass

from fertz import Formulation, Result


@dataclass(frozen=True)
class Snapshot:
    """One coherent view of one evaluation."""

    formulation: Formulation
    result: Result

    phase: str | None = None
    """Which solve phase produced this, or None for a plain evaluation."""

    slope: float = 0.0
    slope_current: float = 0.0
    slope_ready: bool = False
    """The solver's signed robust score improvement per active second:
    `slope` covers up to 30s, `slope_current` up to 5s. Positive improves;
    negative worsens. Readiness requires 1s, including initial hold. A plain evaluation has no rate and `slope_ready` stays
    False, which the status strip renders as "--" rather than a
    misleading 0.000."""

    elapsed: float = 0.0
    generation: int = 0

    @property
    def parameters(self) -> dict:
        return self.result.parameters

    @property
    def active_count(self) -> int:
        return self.formulation.count_active(self.result.doses)

    @classmethod
    def evaluate(cls, formulation: Formulation,
                 vector: list[float] | None = None) -> "Snapshot":
        """Score a formulation as it currently stands.

        Always asks for the M6 score breakdown (`breakdown=True`): every
        caller of this classmethod is a one-off plain evaluate (a recipe
        load, an edit, an explicit re-evaluate), never the solver's own
        per-generation hot path, so the extra bookkeeping is cheap and the
        score dashboard/contribution grid panels need it to have anything
        to show. A streamed mid-solve tick (`Progress.result`, built
        straight from the solver's own `evaluate(breakdown=False)` calls,
        never through this classmethod) is the one kind of Result that
        still carries no breakdown -- see those panels' own docstrings.
        """
        if vector is None:
            vector = formulation.initial_vector()
        return cls(formulation=formulation,
                  result=formulation.evaluate(vector, breakdown=True))


@dataclass(frozen=True)
class ProgressSample:
    """One point in a live solve's rate history (M13) -- just the fields
    `fertz_gui.progress_chart.ProgressChartWidget` needs to draw a trend,
    stripped of `Snapshot`'s own `formulation`/`result` (a history buffer
    holding thousands of these should not also be holding thousands of
    Formulation/Result references). Built from a live Snapshot's own
    fields in Session.set_snapshot(..., live=True) -- see that method."""

    elapsed: float
    phase: str | None
    slope: float
    slope_current: float
    slope_ready: bool

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot) -> "ProgressSample":
        return cls(elapsed=snapshot.elapsed, phase=snapshot.phase,
                  slope=snapshot.slope, slope_current=snapshot.slope_current,
                  slope_ready=snapshot.slope_ready)
