"""
The phased solver.

In the workbook this was split in two: Excel's Frontline Solver add-in did the
searching (evolutionary first, GRG nonlinear to refine), and ShowTrial -- a
callback Solver invoked on every trial -- supervised it, deciding when a
weight-ladder step was finished (escalating within LIMITS/MINIMIZE, not just
between phases) and when the phase itself was finished.

Here pymoo's DE (ask/tell) does the searching and the classes below do the
supervising. The search engine is replaceable; the supervision is not,
because it encodes judgement about this particular problem that a general
optimizer cannot know.

SEARCH ENGINE

Swapped from scipy's `differential_evolution` convenience function to
pymoo's `DE`, driven by an explicit ask/tell loop (`Driver._search`), to
close issue #17 (RESOLVED_ISSUES.md): `best1bin` (scipy's default, still one option
pymoo could run) builds every trial from the single best member, which is
exactly the mechanism that collapses population diversity once a phase
settles -- once every member is near-identical to the best, the difference
vectors driving mutation are near zero and nothing changes step to step,
even as LIMITS/MINIMIZE keep escalating their weight underneath it. This
port makes three Python-only changes (VBA's Frontline engine has no
equivalent of any of them -- confirmed by reading `Module1.bas`'s single
`SolverOptions` call, which sets only `MaxTime`, `Precision`, `StepThru`,
`Convergence`, `AssumeNonNeg`, `MutationRate`, `MaxTimeNoImp`,
`PopulationSize`):

  * `target-to-best/1/bin` in place of `best1bin` -- every trial still
    blends toward the best member, but starts from its own target
    individual rather than the best itself, which keeps per-individual
    variation alive instead of letting the whole population converge onto
    one point.
  * F/CR dithering, reassigned every generation (`_dither`) -- pymoo has no
    built-in dithering (its `RandomParameterControl` dithers F and CR but
    also randomises the selection/crossover scheme out from under this
    design, so it isn't used). CR is centered on a real ported VBA value
    for the first time: `MutationRate = min(0.2, MutationItems / ItemCount)`
    (`Module1.bas`, `RunTheSolver`, `MUTATION_ITEMS`/`MUTATION_RATE_CAP`
    below) sets how many ingredients change per trial, tuned by hand
    against the Excel solver to 5-7. `differential_evolution` never carried
    this over and ran at scipy's default `recombination=0.7` instead
    (~20 of ~29 ingredients changing per trial for a typical recipe) --
    this was a real unported mechanism, not a deliberate Python choice.
    pymoo's own binomial crossover (`mut_binomial`) flips each coordinate
    independently with probability CR (floored at one flip per trial), so
    its nominal expected count is `ItemCount * CR` -- which is exactly
    `MutationItems` again below the 0.2 cap, a cleaner match to VBA's
    formula than classic textbook DE's `1 + (N-1)*CR` (which guarantees one
    dimension via a fill point pymoo's implementation doesn't have).
    Measured live against LEAFY-100-ACID (29 free products): nominal 5.0,
    but boundary repair (`repair_random_init`, which reverts an
    out-of-bounds donor coordinate to the target's own value before
    crossover applies) quietly no-ops some of those flips near a bound,
    so the realized mean was ~3.8 -- still far below scipy's unported
    ~18.7, but below the 5-7 target band; a candidate first tuning knob if
    verification wants it closer.
  * `_ZeroInjection`, a per-generation repair operator that snaps a
    coordinate of a freshly-bred offspring to exactly zero
    (`ZERO_INJECT_MAX`/`ZERO_INJECT_RANK_DECAY`/`PhaseConfig.zero_inject`).
    A product's dose can only ever reach zero at `proportion == 0` exactly,
    or (hard-limits phases) below its dispensing floor -- and DE's own
    mutation/crossover has no mechanism that snaps a continuous coordinate
    to a bound, so "drop this ingredient" was reachable only by a trial
    vector drifting under a moving, product-specific floor by luck. This
    runs every generation, not just at initialization, since dropping a
    second or third product matters as much as the first; pymoo's
    `ImprovementReplacement` keeps an injected offspring only if it actually
    scores better, so this is safe to run unconditionally. Target selection
    (the user's call, 2026-09-03) ranks eligible, currently-nonzero coordinates
    ascending by value and samples one without replacement with probability
    decaying geometrically by rank -- the smallest (likeliest drop
    candidate) is likeliest, but every coordinate stays reachable, tapering
    smoothly rather than the earlier hard 75/25 split between "always
    smallest" and "uniformly random." `ZERO_INJECT_MAX` is 1 as of the same
    date -- no observed value in more than one drop attempt per trial.

`popsize`/`PopulationSize` is unaffected by the swap -- scipy's `popsize`
was already a *multiplier* on the variable count, matching VBA's
`ItemCount * 10` almost exactly (the only divergence, now closed: INITIAL
used `15` where VBA and every other phase use `10`); this was never the
part of issue #17 that needed fixing.

The fix above stops a population collapsing to a single point, but not a
different, much larger failure confirmed live 2026-09-03: a population
could go completely static -- zero individuals, out of hundreds, staying
fully *diverse* (every individual distinct) yet producing a single
improving offspring for 20,000+ generations straight, for multiple
consecutive ladder steps -- immediately after `_minimize_react`'s
mid-escalation reset. Two mechanisms were tried and live-verified as NOT
the cause (an elitist partial reseed of the population, and JADE's
"current-to-pbest" widening of the mutation anchor -- both fired exactly
as designed and neither budged the freeze even slightly), before the real
cause was found: `Driver._rescale` (below) was evaluating its before/after
continuity pair at `Formulation.initial_vector()` -- a fixed point, the
original saved recipe -- rather than wherever the search currently *is*.
Confirmed against the user's own recollection of Excel's behavior and a fresh
read of `Module1.bas`'s `SetRatioMin`/`SetRatioLim`, which never reset a
cell before their `Recalculate` pair -- they evaluate around whatever the
live sheet already holds. Every ladder rung after the first several was
rescaling relative to a point tens of rungs away from where the population
actually lived, leaving pymoo's `ImprovementReplacement` (which compares a
fresh trial's score against its parent's *cached* one) comparing numbers
whose discontinuity dwarfed any real per-rung progress -- confirmed live,
~0.038 against a ~1e-5 per-rung signal -- so no offspring, anywhere in the
population, could structurally ever win until the ladder climbed back
near where the stale reference had been. `_rescale` now takes the current
vector as a required argument, matching VBA, and every call site passes
whatever the search is actually sitting on at that moment (see
`_rescale`'s own docstring for the full account, including why this
residual is inherent to using one global scalar to correct a per-vector-
varying shift, and why the reference-point choice still matters despite
that).

PHASES

    INITIAL   soft limits, wide search. Find the shape of a good answer
              before worrying about whether it can be dispensed.
    LIMITS    soft limits throughout its own ladder -- escalate Limits_W_max
              in repeated steps (Driver._limits_step) until no product sits
              below the minimum its dispenser can measure, then hard limits
              switch on for every phase after this one.
    PRE-MIN   introduce the minimize pressure gently, one rung.
    MINIMIZE  escalate Minimize_W in repeated steps (Driver._minimize_step)
              until dropping another product would cost more quality than
              the simplicity is worth.
    BOUNCE    final polish with the product set pinned.

Both ladders are geometric and their constants come verbatim from
Increase_Minimize_W and LimitsStepDone (LIMITS also has its own opening seed,
LIMITS_SEED, distinct from the ladder formula's own step-0 value -- verbatim
from RunTheSolver's literal Limits_W_max = 0.001). Each escalation also
rescales ErrorValueFactor so the objective stays continuous: without that, a
weight change looks like a sudden regression and convergence detection fires
at once. The two ActiveX checkboxes that gate alternate branches of
MinimizeStepDone/SwitchToMinimize in VBA (chkDrrtyMin, chkMinAfterPre) have no
Python-GUI equivalent and are eliminated rather than carried as toggles --
Python always takes the branch that doesn't depend on them.

MINIMIZE also has a second, faster mechanism layered on top of its ladder
(Driver._minimize_react, ShowTrial's inline "Minimize stuff" block): the
instant a trial's active product set differs from the last one reacted to,
the ladder restarts from its gentle rung right there, without waiting for
patience to expire -- notice fast, decide slow. Whether that new set is
actually worth keeping is still decided later, by the patience-gated
_minimize_step, once the monitor says a step has settled. VBA throttles this
check to every 100 raw Solver trials (BigLoopCount Mod 100 = 0) purely
because recalculating the Excel sheet that often was too slow -- not because
checking less often was the wanted behaviour -- so it runs on every callback
tick here instead: one differential_evolution generation is already far
coarser than one raw trial, so no separate throttle is needed to stand in
for VBA's. Landing back on the last genuinely *accepted* set stops the phase
outright (VBA's "ERROR: LOOP": the phase is oscillating between two states
rather than making progress).

CONVERGENCE

Every stopping threshold below (hold, patience, step timeout, slope stop) is
a count of evaluations (#103): vectors scored for the search objective,
counted by Driver.objective/objective_batch -- generations, parent refreshes
and polish probes alike; reporting `Formulation.evaluate` calls are not
counted. No stopping decision reads a clock, so a seeded search stops at the
same evaluation on any CPU (contention or a pause cannot move a stop), and a
parent refresh spends one generation of patience like any other work. The
VBA second values were converted once, at 2,000 evaluations per second (a
round figure inside the 1,458-2,511 evaluations/s of the saved 2026-10-07
LEAFY-100 windows): 180 s -> 360,000, 600 s -> 1,200,000. Active seconds
(pause-free wall time) remain as human-facing readouts only: the log's step
times and OFF:/TIME: lines, the 5 s / 30 s display slopes and
Progress.elapsed (the user's scope decision, 2026-11-16).

Deciding a step (LIMITS/MINIMIZE) or a whole phase (everything else) is
finished is not simply "the score stopped moving". Five mechanisms interact,
all ported from ShowTrial (a sixth, BOUNCE's slope stop, is Python-only and
described after them), and there is no overall time or evaluation budget
anywhere in this (#10: the user chose no ceiling and no wall-clock backstop,
2026-11-16) -- like VBA (whose SolverOptions MaxTime is set in hours per phase, a
backstop that never actually governs a normal run: NoChangeSecs = 180 *
20/100 = 3600-18000s), the only things that end a phase or a ladder step are
these (plus, for MINIMIZE specifically, the immediate reaction above,
which runs before and independently of them):

  * initial hold -- after a weight change the score jumps. Detection is
    suppressed until the score moves on its own or the hold expires
    (InitialHoldSecs = 600 -> 1,200,000 evaluations, a backstop that in
    practice releases within a generation or two), so the jump is not misread as the search having
    stalled. Armed once, at the true start of the phase (RunTheSolver's
    InitialHold = True) -- NOT re-armed on each LIMITS/MINIMIZE escalation
    step. ResetScores (what VBA calls between ladder steps) only resets the
    per-step tracking below; it never touches InitialHold, and with
    chkMinAfterPre eliminated (see above) nothing else shortens
    InitialHoldSecs either, so it is the same hold for every phase.
  * significance -- a change counts only if it moves the value at a
    significance-adjusted number of digits, so the search does not chase
    floating-point noise in the low-order bits.
  * patience -- how long to wait without a significant change before calling
    a step/phase finished. Per-phase (PHASE_PATIENCE: 120,000 evaluations
    for INITIAL/LIMITS/PRE-MIN, 36,000 for MINIMIZE, 360,000 for BOUNCE --
    NoChangeSecs' own 60/18/180 s, not a single constant), cut further when the active product set has just
    changed AND quality and model are both still under 95% of ideal, because
    there is obviously more to gain.
  * step timeout -- independent of the above. A step whose model value has
    not moved at all *since the phase itself began* (start_model is captured
    once, at the phase's first observation, and left alone by every later
    reset -- matching FullStartModelAbs, which ResetScores never touches
    either) gives up after 120,000 evaluations; one still making progress is
    allowed 1,080,000.
  * changed-at-all (LIMITS/MINIMIZE only) -- patience alone is not enough to
    call one of their steps done: LimitsStepDone/MinimizeStepDone are no-ops
    in VBA when the patience clock fires (no Override) if the model has not
    moved at all -- not even insignificantly, an exact-equality check, not
    the significance-adjusted one above -- since the last reset
    (full_changed / FullScoreChanged). Patience measures how long there has
    been no *significant* change; this catches the narrower case where
    there has been no change whatsoever, which is not "the search settled",
    it is "the search has not produced a second data point yet" -- e.g. the
    very first callback tick after a rescale, before differential_evolution
    has actually advanced a generation. Once the model moves even one ULP,
    this releases and the very next patience-elapsed tick acts normally.
    Exempt from step timeout, matching Override:=True bypassing the same
    check in VBA.

  * slope stop (BOUNCE only, #102; not in VBA) -- BOUNCE improves in steps
    with plateaus between them, then waits out its 360,000-evaluation
    patience. The monitor keeps a second robust trend of the score per
    evaluation (60,000-evaluation window) and its peak since the phase
    began; once 60,000 evaluations have passed and the hold is off, BOUNCE
    ends when the trend falls to SLOPE_STOP_PEAK_FRACTION (0.1) of that
    peak. Chosen by the user, 2026-11-16 from the replay in
    docs/reports/stopping-rules-replay-2026-10-12.md (one seed, one recipe:
    the stop came at 353k of 867k evaluations with model and quality equal
    to the natural end). Not applied elsewhere: in INITIAL every tested rule
    left quality 10-47 % worse at the hand-off, and in LIMITS it changed the
    product set.

None of this is scaled by a caller-supplied budget. A phase, and each ladder
step within LIMITS/MINIMIZE, runs until one of the mechanisms above actually
says it is done -- exactly the VBA design, just without VBA's multi-hour
MaxTime backstop, which is so far beyond these figures it is not worth
porting as a real limit.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Callable

import numpy as np
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import qmc

from pymoo.algorithms.soo.nonconvex.de import DE, Variant
from pymoo.algorithms.soo.nonconvex.ga import FitnessSurvival
from pymoo.core.problem import ElementwiseProblem, Problem
from pymoo.core.repair import Repair
from pymoo.core.termination import NoTermination
from pymoo.operators.control import NoParameterControl

from .errors import count_zeros
from .model import Formulation, Result, pass_fail

# Ladder constants, verbatim from Module1.
MINIMIZE_BASE = 1.27878082776124e-02
MINIMIZE_RATIO = 1.44914936035512
MINIMIZE_EXPONENT = 0.455396218438497

LIMITS_BASE = 1.32910252811139e-02
LIMITS_RATIO = 1.1003831006127
LIMITS_EXPONENT = 1.68734342276292

# Limits_W_0 is always Limits_W_max/100 -- not an independent
# ladder value, so the log derives it rather than tracking it separately.
LIMITS_W_0_DIVISOR = 100.0

# RunTheSolver's literal opening seed for Limits_W_max, before the ladder
# formula (limits_weight) ever runs.
LIMITS_SEED = 0.001

# Patience and timeout constants (ShowTrial), in evaluations of the search
# objective (#103; converted once from VBA's seconds at 2,000 evaluations per
# second -- see the module docstring). NoChangeSecs starts at 180 s (360,000)
# and each phase divides it down at RunTheSolver's setup -- /3 for INITIAL and
# PRE-MIN, /10 for LIMITS and MINIMIZE, unchanged for BOUNCE. LIMITS' own /10
# seed barely matters in practice, though: ShowTrial's "Limits stuff" block
# unconditionally resets NoChangeSecs to 180/3 on every checkpoint (both
# branches of its own If/Else set the same value), so LIMITS' *effective*
# steady patience is the same as INITIAL/PRE-MIN's, not its setup value.
PATIENCE_EVALUATIONS = 360_000
PATIENCE_HURRIED = PATIENCE_EVALUATIONS // 6      # 60,000: set changed, far from ideal
PATIENCE_INITIAL = PATIENCE_EVALUATIONS // 3      # 120,000: INITIAL, PRE-MIN, and (effectively) LIMITS
PATIENCE_LADDER = PATIENCE_EVALUATIONS // 10      # 36,000: MINIMIZE's baseline
STEP_TIMEOUT_STALLED = PATIENCE_EVALUATIONS // 3  # 120,000: model has not moved at all
STEP_TIMEOUT_PROGRESSING = PATIENCE_EVALUATIONS * 3   # 1,080,000

PHASE_PATIENCE = {
    "INITIAL": PATIENCE_INITIAL,
    "LIMITS": PATIENCE_INITIAL,
    "PRE-MIN": PATIENCE_INITIAL,
    "MINIMIZE": PATIENCE_LADDER,
    "BOUNCE": PATIENCE_EVALUATIONS,
}

# InitialHoldSecs, RunTheSolver's setup -- 600 s (1,200,000 evaluations)
# unconditionally, every phase. (VBA has a path that shortens this to 60 on
# the PRE-MIN -> MINIMIZE transition, gated by chkMinAfterPre; that checkbox
# is eliminated per project decision, so the shortened value is never reached
# here and this stays flat across all five phases.)
INITIAL_HOLD_EVALUATIONS = 1_200_000

# Slope stop (#102, the user's decision 2026-11-16): phases listed here end when
# the decision trend falls to this fraction of its peak since the phase's
# seed (or last ladder reset). The decision trend is a second _ScoreTrend on
# the evaluation axis, separate from the display trend below; its window,
# recent window and warm-up are the display trend's 30 / 5 / 1 at 2,000
# evaluations each, which is what the 2026-10-12 replay used. A rule may not
# fire before SLOPE_STOP_MIN_EVALUATIONS of the segment. Code constants, not
# Settings entries: like patience, they are solver tuning backed by one
# recorded trajectory, not a per-recipe choice.
SLOPE_STOP_PEAK_FRACTION = {"BOUNCE": 0.1}
SLOPE_STOP_MIN_EVALUATIONS = 60_000
DECISION_TREND_WINDOW = 60_000
DECISION_TREND_RECENT_WINDOW = 10_000
DECISION_TREND_MIN_EVALUATIONS = 2_000

# Below this fraction of the best-known score there is enough left on the
# table to justify the hurried patience.
NEAR_IDEAL = 0.95

# ShowTrial's ModelSigFigs block anchors its adaptive shrink at a fixed
# literal `6` -- never a default parameter value, and never the same number
# as CONVERGENCE_SIG_FIGS below by construction (VBA used two separate
# literals; issue #115).
SIGNIFICANT_FIGURES = 6

# BaseSigFigs (Module1.bas RunTheSolver: `BaseSigFigs =
# wsTest.Range("SigFigs").Value2`, live every run) -- the base figure count
# both of VBA's convergence-rounding rules were fed from. The live scalar
# itself was deleted as dead data (issue #112); this is a fixed replacement,
# set to `3` -- its last-cached live value -- per the user's decision (issue
# #115) to restore the original relative strictness gap between Score's
# flat round and Model's adaptive round that a unified default of 6 had
# collapsed. Not the same number as SIGNIFICANT_FIGURES above by
# coincidence of VBA's own two separate literals, not by construction.
CONVERGENCE_SIG_FIGS = 3

# Display-only score trends in active seconds, independent of callback cadence.
# No stopping condition reads these rates (#105); #102's slope stop reads the
# separate evaluation-axis trend configured above.
SLOPE_WINDOW = 30.0
SLOPE_RECENT_WINDOW = 5.0
SLOPE_MIN_SECONDS = 1.0
SLOPE_BINS = 9

# VBA's DoSlopes writes SlopeCur/SlopeAvg as `Slope * 1000000` (Module1.bas,
# confirmed live 2026-09-03, issue #35) -- the raw |score| change per second
# is typically ~1e-5 to 1e-4 at MINIMIZE's scale, five-plus orders of
# magnitude below the log's 3-decimal display resolution. Without this, the
# slope field reads 000.000 for essentially every real step (observed live,
# 18+ consecutive MIN: lines in one session) even though the search is
# genuinely moving.
SLOPE_DISPLAY_SCALE = 1_000_000

PHASES = ("INITIAL", "LIMITS", "PRE-MIN", "MINIMIZE", "BOUNCE")

# Every weight/switch a phase mutates on its way through a run (_prepare,
# _rescale, _minimize_react/_minimize_step). Snapshotted at run entry and
# restored around the START/END evaluates so both endpoints of the reported
# triple are measured against one objective -- issue #57.
#
# RunTheSolver keeps that invariant per phase rather than per run: it takes
# ErrorStart after its own setup, and where the phase moves a weight during
# its search (n = 4, MINIMIZE escalating Minimize_W) it restores the entry
# value before the ErrorEnd read and puts the working value back after --
# "Reset some values for proper ErrorEnd calculation", alongside
# ErrorValueFactor = 1 (error_factor here). Where a phase moves nothing
# (n = 5, BOUNCE) it restores nothing, because start and end already share
# a state. Python's START/END spans the whole run, so it has to restore the
# run's entry state rather than any single phase's.
#
# Confirmed load-bearing, not defensive: at a fixed vector on
# LEAFY-100-ACID, Minimize_W 0 -> 0.010 moves shapers_external 0.155684 ->
# 0.162848 with Quality/Model unchanged. The rest were inert at that one
# vector but are listed because they are mutated all the same.
REPORTING_PARAMETERS = (
    "Minimize_W", "Bounce_W", "Bounce_Mode", "Bounce_Max",
    "Limits_W_Max", "Limits_On_Max", "Limits_On_0",
    "Discourage_On", "Unalloc_N_W", "Acid_100_W",
)

# The log's label field is 8 characters wide, including the colon, which is
# what keeps every subsequent column aligned in a monospaced font. Two phase
# names do not fit, so they get the abbreviations the VBA itself used.
LOG_LABELS = {"INITIAL": "INIT", "MINIMIZE": "MIN", "PRE-MIN": "PREMIN"}

# --------------------------------------------------------------------------
# Search engine (pymoo DE) -- see the module docstring's SEARCH ENGINE
# section for why these exist. Every one of MUTATION_ITEMS/MUTATION_ITEMS_
# BOUNCE/MUTATION_RATE_CAP/POPULATION_MULTIPLIER is verbatim from Module1.
# bas's RunTheSolver; DITHER_*/ZERO_INJECT_* have no VBA source and are
# untuned starting guesses pending live verification against the LEAFY-100/
# Resinator stuck-LIMITS case (issue #17, RESOLVED_ISSUES.md).
# --------------------------------------------------------------------------

# RunTheSolver: `MutationItems = 5`, halved to 5/3 in the n = 5 BOUNCE
# branch (`MutationItems = MutationItems / 3`); `MutationRate = IIf(
# (MutationItems / ItemCount) > 0.2, 0.2, MutationItems / ItemCount)`.
# pymoo's binomial crossover flips each coordinate independently with
# probability CR, so its nominal expected count is `ItemCount * CR` --
# below the 0.2 cap that's exactly MutationItems again, reproducing "about
# five ingredients change per trial", the count the user tuned the Excel
# solver's own MutationItems against (see the module docstring's SEARCH
# ENGINE section for the measured realized count, which runs a bit lower
# once boundary repair is accounted for).
MUTATION_ITEMS = 5.0
MUTATION_ITEMS_BOUNCE = MUTATION_ITEMS / 3.0
MUTATION_RATE_CAP = 0.2

# RunTheSolver: `PopulationSize = ItemCount * 10`, every phase alike.
POPULATION_MULTIPLIER = 10

# Issue #21, phase 2: whether _search dispatches a whole generation to
# Formulation.evaluate_batch() in one call (_BatchObjectiveProblem, pymoo's
# batched Problem) instead of Formulation.evaluate() once per individual
# (_ObjectiveProblem, pymoo's ElementwiseProblem). Phase 1 (evaluate_batch
# itself) is validated byte-for-byte against evaluate() by
# test_evaluate_batch.py; this flag is the one-line rollback if the batched
# path ever misbehaves under real DE population dynamics in a way phase 1's
# fixed-vector equivalence tests don't cover -- flip it back to False and
# _ObjectiveProblem (never modified) takes over again, no other change
# needed. See docs/issues/21-evaluate-vectorization-candidate.md.
USE_BATCH_OBJECTIVE = True

# F/CR dithering range, reassigned every generation by _dither. F's range
# matches scipy's own default dithering ((0.5, 1)), which this swap
# otherwise leaves unchanged. CR is dithered proportionally around its
# MutationRate-derived center, not an absolute range, since that center
# already varies with each recipe's free-product count.
DITHER_F = (0.5, 1.0)
DITHER_CR_SPREAD = 0.5  # CR ~ U[(1-spread)*center, (1+spread)*center]

# Shared by _ZeroInjection and _ThresholdSnapInjection: at most this many
# coordinates snapped per offspring, per generation. 1 (the user's call,
# 2026-09-03): no advantage to zeroing/snapping two at once over one --
# a single-coordinate change keeps the injected offspring closer to its
# parent everywhere else, more likely to survive ImprovementReplacement --
# and no reason foreseen to change that, so both injectors share the one
# constant rather than tracking it separately.
#
# ZERO_INJECT_RANK_DECAY replaces the old hard 75/25 split between "always
# the smallest nonzero eligible coordinate" and "uniformly random eligible
# coordinate" with one continuously-decaying weighting: eligible,
# currently-nonzero coordinates are ranked ascending by current value
# (rank 0 = smallest) and sampled without replacement, per offspring, with
# probability proportional to `ZERO_INJECT_RANK_DECAY ** rank`. Every
# eligible coordinate stays reachable -- nothing is ever hard-excluded the
# way the old scheme's branches were independent of each other -- just
# increasingly unlikely as its current value grows. 0.5 is a starting
# point, not yet tuned: it still concentrates roughly half the probability
# mass on the smallest candidate (geometric series), tapering smoothly
# rather than uniformly beyond it.
ZERO_INJECT_MAX = 1
ZERO_INJECT_RANK_DECAY = 0.5

# Per-phase probability that _ZeroInjection fires on a given offspring.
# INITIAL is 0.0 (the user's call, 2026-09-04): it runs with Minimize_W=0 and no
# drop-seeking pressure at all -- its job is finding the best-quality
# baseline before any minimize pressure applies, so nudging toward zero here
# works against that job. VBA's INITIAL phase has no analog to _ZeroInjection
# either -- dropping is LIMITS/PRE-MIN/MINIMIZE's concern only.
# BOUNCE is 0.0 deliberately: it runs with the product set already pinned
# (RunTheSolver's ZeroItems(True) before BOUNCE starts), so injecting a
# fresh drop there would fight the phase's own purpose.
ZERO_INJECT = {
    "INITIAL": 0.0,
    "LIMITS": 0.15,
    "PRE-MIN": 0.15,
    "MINIMIZE": 0.20,
    "BOUNCE": 0.0,
}

# Same backstop maxiter served scipy's differential_evolution: bounds the
# loop against a runaway search, nothing more. 10_000 turned out not to be
# "never actually reached in practice" as originally assumed here -- a live
# SUCCZ-60 MINIMIZE phase most likely hit it silently mid-escalation
# (2026-09-02; no ingredient ever dropped, no loop/stop reason logged
# either, and the generation-count math lines up) rather than any of
# ConvergenceMonitor's own real stopping conditions ever firing. `range()`
# and CPython sequence/loop indices are bounded by Py_ssize_t, so
# sys.maxsize is the actual largest value this can meaningfully be --
# functionally unbounded, while still a real (if enormous) cap rather than
# a literal `while True`.
MAX_GENERATIONS = sys.maxsize


def minimize_weight(step: int) -> float:
    """The MINIMIZE ladder. Step -1 is the gentle rung PRE-MIN uses."""
    if step < 0:
        return 0.01
    return MINIMIZE_BASE * MINIMIZE_RATIO ** (MINIMIZE_EXPONENT * step)


def limits_weight(step: int) -> float:
    """The LIMITS ladder."""
    return LIMITS_BASE * LIMITS_RATIO ** (LIMITS_EXPONENT * step)


def mutation_rate(item_count: int, mutation_items: float = MUTATION_ITEMS) -> float:
    """
    RunTheSolver's MutationRate: `IIf((MutationItems / ItemCount) > 0.2,
    0.2, MutationItems / ItemCount)`. `item_count` is the number of free
    (changing) products -- the same count `SolverAdd`'s loop increments in
    VBA and `Formulation.free_products()` returns here.
    """
    if item_count <= 0:
        return MUTATION_RATE_CAP
    return min(MUTATION_RATE_CAP, mutation_items / item_count)


def model_significant(value: float, figures: int = CONVERGENCE_SIG_FIGS) -> float:
    """
    Round to a significance-adjusted number of digits (ShowTrial's
    ModelSigFigs block) -- Model's half of the convergence-rounding split.

    The digit count shrinks with the value, so a model of 0.0004 is not held
    to the same absolute precision as one of 0.4. Without this the search
    reads floating-point churn in the last bits as genuine progress and
    never converges. `figures` is VBA's live `BaseSigFigs` role
    (CONVERGENCE_SIG_FIGS); SIGNIFICANT_FIGURES supplies the formula's
    separate, fixed anchor literal -- VBA never used the same number for
    both (issue #115).

    The exponent truncates (`int()`) where VBA's `Int()` floors. They agree
    for |value| >= 1; below 1 (non-negative log10 fractional part) the
    truncated exponent is one higher, so the result keeps one fewer digit
    than VBA would (0.0041234 -> 0.0041, VBA: 0.00412). Deliberate -- the user's
    call, 2026-10-04: keep the truncation; do not "fix" it to floor.
    """
    if not value:
        return 0.0
    extra = SIGNIFICANT_FIGURES - (figures + count_zeros(value))
    adjusted = max(figures - (abs(extra) if extra < 0 else 0), 1)
    exponent = int(math.log10(abs(value)))
    return round(value, adjusted - (exponent + 1))


def score_significant(value: float, figures: int = CONVERGENCE_SIG_FIGS) -> float:
    """
    Flat round at `figures` significant digits -- Score's half of the
    convergence-rounding split (ShowTrial's ScoreChanged block: `Round(
    ScoreAbs, SigFigs - (Int(Log(ScoreAbs)/Log(10))+1))`). No adaptive
    shrinking: VBA never applied ModelSigFigs' small-value adjustment to
    Score, only to Model (issue #115).

    The exponent truncates (`int()`) where VBA's `Int()` floors. They agree
    for |value| >= 1; below 1 (non-negative log10 fractional part) the
    truncated exponent is one higher, so the result keeps one fewer digit
    than VBA would (0.0041234 -> 0.0041, VBA: 0.00412). Deliberate -- the user's
    call, 2026-10-04: keep the truncation; do not "fix" it to floor.
    """
    if not value:
        return 0.0
    exponent = int(math.log10(abs(value)))
    return round(value, figures - (exponent + 1))


# --------------------------------------------------------------------------
# Logging format: 8-character label field, then fixed-width numeric fields
# so columns align in a monospaced log.
# --------------------------------------------------------------------------


def fixed(value: float, integer_digits: int, decimals: int) -> str:
    """VBA Format() with a zero-padded mask, e.g. "00.000", "000.0"."""
    return f"{value:0{integer_digits + decimals + 1}.{decimals}f}"


def clock(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return (f"{seconds // 3600:02d}:"
            f"{seconds % 3600 // 60:02d}:{seconds % 60:02d}")


def wall_clock() -> str:
    """VBA's `Format(Now, "yyyy-MM-dd h:mm:ss AM/PM")` -- WriteToLogsStart/
    WriteToLogsEnd's own per-phase timestamp (issue #61's minimal-parity
    slice). Close but not byte-identical: `%I` zero-pads the hour where
    VBA's `h` doesn't (e.g. "09" vs VBA's "9") -- a cosmetic difference in
    a display-only wall-clock stamp, not worth a manual no-leading-zero
    formatter for."""
    return time.strftime("%Y-%m-%d %I:%M:%S %p")


@dataclass
class SolveLog:
    """Accumulates lines in a fixed-width log format."""

    entries: list[str] = field(default_factory=list)
    echo: bool = False

    def write(self, label: str, text: str) -> None:
        line = f"{label + ':':<8}{text}"
        self.entries.append(line)
        if self.echo:
            print(line)

    def __str__(self) -> str:
        return "\n".join(self.entries)


# --------------------------------------------------------------------------
# Convergence supervision
# --------------------------------------------------------------------------


class _ScoreTrend:
    """Signed score improvement per axis unit; positive means improving.

    The axis is active seconds for the display trend (the defaults) and
    evaluations for the monitor's decision trend (#102).

    Integrate the piecewise-linear observations into nine equal-duration
    bins, then take the median of all pairwise slopes of their mean levels.
    Time integration prevents dense callbacks from gaining extra weight;
    the median suppresses a brief spike affecting one or two bins. This is
    a trend, not an endpoint derivative: an isolated new step may take time
    to register, and sustained contamination is not rejected as noise.
    """

    def __init__(self, window: float = SLOPE_WINDOW,
                 recent_window: float = SLOPE_RECENT_WINDOW,
                 minimum: float = SLOPE_MIN_SECONDS):
        self.window = window
        self.recent_window = recent_window
        self.minimum = minimum
        self.samples: deque[tuple[float, float]] = deque()
        self.clear()

    def clear(self) -> None:
        self.samples.clear()
        self.average = self.recent = 0.0
        self.ready = False

    def reset(self, now: float, score: float) -> None:
        self.samples.clear()
        self.samples.append((now, score))
        self.average = self.recent = 0.0
        self.ready = False

    def observe(self, now: float, score: float) -> None:
        if not self.samples or now < self.samples[-1][0]:
            # A backward clock jump invalidates only the displayed trend.
            self.reset(now, score)
            return
        if now == self.samples[-1][0]:
            self.samples.pop()  # no duration/extra weight for duplicate time
        self.samples.append((now, score))
        cutoff = now - self.window
        while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
            self.samples.popleft()  # retain the segment crossing the cutoff
        self.ready = now - self.samples[0][0] >= self.minimum
        self.average = self._rate(self.window) if self.ready else 0.0
        self.recent = self._rate(self.recent_window) if self.ready else 0.0

    def _rate(self, window: float) -> float:
        points = list(self.samples)
        end = points[-1][0]
        start = max(points[0][0], end - window)
        width = (end - start) / SLOPE_BINS
        means = []
        segment = 0
        # Subtract a reference level before integration to avoid cancellation
        # when a small improvement sits on a much larger baseline score.
        reference = points[-1][1]
        for index in range(SLOPE_BINS):
            left = start + index * width
            right = end if index == SLOPE_BINS - 1 else start + (index + 1) * width
            area = 0.0
            while segment + 1 < len(points) and points[segment][0] < right:
                t0, s0 = points[segment]
                t1, s1 = points[segment + 1]
                a, b = max(left, t0), min(right, t1)
                if b > a:
                    gradient = (s1 - s0) / (t1 - t0)
                    ya = s0 - reference + gradient * (a - t0)
                    yb = s0 - reference + gradient * (b - t0)
                    area += (ya + yb) * 0.5 * (b - a)
                if t1 >= right:
                    break
                segment += 1
            means.append(area / (right - left))
        return median((means[i] - means[j]) / ((j - i) * width)
                      for i in range(SLOPE_BINS)
                      for j in range(i + 1, SLOPE_BINS))


class ConvergenceMonitor:
    """
    Decides when a phase has run its course. One instance per phase.
    """

    def __init__(self, phase: str, formulation: Formulation,
                 hold: float, patience: float,
                 log: "SolveLog | None" = None,
                 clock_source: Callable[[], float] = time.time,
                 work_source: Callable[[], float] | None = None):
        self.phase = phase
        self.formulation = formulation
        self.patience = patience
        # Optional -- lets observe()/finished() write ShowTrial's "OFF:"
        # line at either hold-release point (issue #32). None in the unit
        # tests that construct a monitor directly with no log to write to.
        self.log = log
        # Driver supplies an active-time clock for live solves, so a Console
        # pause does not burn hold/patience/timeout time or distort slopes.
        # Direct users keep the historical wall-clock default.
        self._clock = clock_source
        # Every stopping decision runs on this axis, in the same units as
        # the thresholds (#103). Driver supplies its evaluation count.
        # Without one the clock stands in, for tests that construct a bare
        # monitor: `hold`/`patience` are then read in clock units, while the
        # module's step timeouts and slope-stop windows stay evaluation
        # counts. `started`/`last_change` stay on the active clock
        # (reporting); `work_started`/`work_last_change` shadow them on the
        # decision axis.
        self._work = work_source if work_source is not None else clock_source

        # The hold suppresses detection immediately after a weight change,
        # when the score has jumped for reasons unrelated to whether the
        # search is still making progress.
        self.initial_hold = True
        self.hold = hold

        now = self._clock()
        self.started = now
        self.last_change = now
        work = self._work()
        self.work_started = work
        self.work_last_change = work

        self.start_model: float | None = None
        self.last_model: float | None = None
        self.last_score: float | None = None

        # FullScoreChanged: has the model value differed *at all* (exact
        # comparison, not significance-rounded) from `last_model` since the
        # last reset? Sticky -- set once, cleared only by reset()/__init__,
        # same as VBA's FullScoreChanged (RunTheSolver sets it False at
        # phase setup, ResetScores clears it between ladder steps, and
        # nothing else ever un-sets it). Gates whether LIMITS/MINIMIZE are
        # allowed to treat "patience elapsed" as the step actually being
        # finished -- see finished()'s docstring.
        self.full_changed = False

        # Independent of significance/hold stopping state: show small real
        # improvements and plateaus even while the initial hold remains on.
        self._score_trend = _ScoreTrend()
        self._slope_samples = self._score_trend.samples

        # Decision trend (#102): score per evaluation, its peak since the
        # seed or the last reset, and whether the slope stop is due. Kept
        # apart from the display trend above, which no decision reads.
        self._decision_trend = _ScoreTrend(
            DECISION_TREND_WINDOW, DECISION_TREND_RECENT_WINDOW,
            DECISION_TREND_MIN_EVALUATIONS)
        self._slope_fraction = SLOPE_STOP_PEAK_FRACTION.get(phase)
        self._trend_started = work
        self.trend_peak = 0.0
        self.slope_stop_due = False

    def seed(self, result: Result) -> None:
        """
        Baseline the monitor from the phase's actual starting point, before
        any search generation has run -- matching RunTheSolver's own setup
        tail (`FullStartModelAbs = FullLastModelAbs = ModelAbs`,
        `FullLastScoreAbs = ScoreAbs`, captured right after a phase's weight
        changes are applied and recalculated, immediately before
        `WriteToLogsStart`/`InitialHold = True`).

        Without this, `last_model`/`last_score`/`start_model` all start at
        `None`, and observe()'s `moved` check (`last_model is None or ...`)
        treats that missing baseline as "always different" -- so the very
        first observe() call, on the first generation's best individual,
        trivially satisfies "moved" and releases initial_hold immediately
        regardless of whether the model has actually changed at all since
        the phase began. Found live 2026-09-03: the user watching a real
        LEAFY-100 solve noticed PRE-MIN's hold releasing in the same
        generation it started, when Excel's equivalent normally takes
        seconds to minutes -- exactly this. Call once, right after
        constructing a fresh per-phase monitor (not on a mid-phase ladder
        reset(), which intentionally leaves start_model/initial_hold alone).
        """
        model = abs(result.model)
        self.start_model = model
        self.last_model = model
        self.last_score = abs(result.score)
        self._score_trend.reset(self._clock(), result.score)
        self._trend_started = self._work()
        self._decision_trend.reset(self._trend_started, result.score)
        self.trend_peak = 0.0
        self.slope_stop_due = False

    def observe(self, result: Result) -> None:
        now = self._clock()
        work = self._work()
        model = abs(result.model)
        score = abs(result.score)

        # A caller that skipped seed() gets a silent, transparent seed from
        # its own first observation instead -- so `moved` below compares
        # against a real baseline (itself, trivially equal) rather than
        # `None`, and doesn't spuriously report movement on this first call.
        if self.last_model is None:
            self.seed(result)

        # (The patience re-arm after an active-product-set change lives in
        # Driver._minimize_react's reset, not here -- see issue #184.)

        # Raw (exact) difference from the last-significant-change baseline,
        # checked before that baseline potentially moves below -- matches
        # VBA computing FullScoreChanged from FullCurModelAbs <>
        # FullLastModelAbs ahead of the significance-rounded comparison
        # that would update FullLastModelAbs.
        if self.last_model is not None and model != self.last_model:
            self.full_changed = True

        # An unseeded monitor (last_model still None -- seed() was never
        # called) can't tell whether anything has moved, so it reports no
        # movement rather than trivially "moved" -- the reverse of this
        # method's previous behavior, which is what caused the bug seed()'s
        # docstring describes. A real per-phase _search() call always seeds
        # first, so this branch is a safe degrade for a caller that doesn't
        # (initial_hold then only ever releases via its own timeout in
        # finished()), not the normal path.
        moved = (
            self.last_model is not None
            and (model_significant(model) != model_significant(self.last_model)
                 or score_significant(score) != score_significant(self.last_score or 0.0))
        )
        if moved:
            # The first genuine movement releases the hold: the score has
            # started responding to the search rather than to the weight
            # change that preceded it. WriteToLogs "OFF:    " & ... fires
            # here in VBA too -- inside the significance-rounded ScoreChanged
            # block, not the raw FullScoreChanged one just above (issue #32).
            if self.initial_hold:
                if self.log is not None:
                    self.log.write("OFF", clock(now - self.started))
                self.initial_hold = False
                self.started = now
                self.work_started = work
            self.last_change = now
            self.work_last_change = work
            self.last_model = model
            self.last_score = score

        self._score_trend.observe(now, result.score)
        self._observe_decision_trend(work, result.score)

    def _observe_decision_trend(self, work: float, score: float) -> None:
        """Advance the evaluation-axis trend and its peak (#102).

        The peak and the due flag move only once the trend has a full
        SLOPE_STOP_MIN_EVALUATIONS behind it, so the seed population's first
        generations cannot set a peak or fire the rule. Tracked in every
        phase (the recorder reads it); finished() acts on it only where
        SLOPE_STOP_PEAK_FRACTION names the phase.
        """
        trend = self._decision_trend
        if not trend.samples:
            self._trend_started = work  # first observation after a reset
        trend.observe(work, score)
        self.slope_stop_due = False
        if not (trend.ready
                and work - self._trend_started >= SLOPE_STOP_MIN_EVALUATIONS):
            return
        self.trend_peak = max(self.trend_peak, trend.average)
        self.slope_stop_due = (
            self._slope_fraction is not None and self.trend_peak > 0
            and trend.average <= self._slope_fraction * self.trend_peak)

    @property
    def decision_slope(self) -> float:
        """Robust signed improvement per evaluation over up to
        DECISION_TREND_WINDOW evaluations (#102's signal)."""
        return self._decision_trend.average

    @property
    def slope(self) -> float:
        """Robust signed improvement over up to 30 active seconds."""
        return self._score_trend.average

    @property
    def elapsed(self) -> float:
        """Active seconds since this phase/rung was last baselined."""
        return max(0.0, self._clock() - self.started)

    @property
    def has_slope(self) -> bool:
        """At least one active second of evidence, including initial hold."""
        return self._score_trend.ready

    @property
    def slope_current(self) -> float:
        """Robust signed recent improvement over up to 5 active seconds."""
        return self._score_trend.recent

    def reset(self, result: Result, patience: float | None = None) -> None:
        """
        Re-baseline after a mid-phase weight escalation (ShowTrial's
        ResetScores): the per-step score/slope tracking restarts against the
        result the step just settled on, same as VBA's FullLastModelAbs =
        FullCurModelAbs / ScoreTime = Now / SmolStepTime = Now.

        Two things ResetScores does NOT touch, so neither do we:
          * initial_hold -- already released before any ladder step can run
            (both step-done checks in ShowTrial require InitialHold = False
            to even fire), so there is nothing to re-arm.
          * start_model -- the phase's true starting point (FullStartModelAbs
            is set once, before the search loop, and read by every
            step-timeout check for the rest of the phase).
        """
        now = self._clock()
        work = self._work()
        self.patience = patience if patience is not None else self.patience
        self.started = now
        self.last_change = now
        self.work_started = work
        self.work_last_change = work
        self.last_model = abs(result.model)
        self.last_score = abs(result.score)
        self.full_changed = False
        # Driver resets after changing weights, but `result` was evaluated
        # before that change. Do not let its old-objective score seed a rate.
        # The first post-reset observation supplies the new display baseline;
        # stopping baselines above intentionally retain their existing values.
        self._score_trend.clear()
        self._decision_trend.clear()
        self._trend_started = work
        self.trend_peak = 0.0
        self.slope_stop_due = False

    def far_from_ideal(self, result: Result) -> bool:
        """Quality and model both below 95% of the unconstrained best."""
        parameters = result.parameters
        quality_ideal = parameters.get("Quality_Ideal") or 0.0
        model_ideal = parameters.get("Model_Ideal") or 0.0
        if not (quality_ideal and model_ideal
                and result.quality and result.model):
            return False
        return (quality_ideal / result.quality <= NEAR_IDEAL
                and model_ideal / result.model <= NEAR_IDEAL)

    def finished(self) -> tuple[bool, str]:
        """
        "no change" fires purely on the patience clock, same as always --
        LIMITS/MINIMIZE additionally require `full_changed` before treating
        that as the step actually being done (see `full_changed` and
        `_search`'s callback); "step timeout" is a hard backstop, exempt
        from that gate everywhere, matching VBA's Override:=True calls.

        "slope stop" (#102) fires only in a phase SLOPE_STOP_PEAK_FRACTION
        names (BOUNCE), from the state observe() last computed; it is checked
        after step timeout and before patience, which it exists to pre-empt.

        Step timeout is checked BEFORE "no change" -- not just "also checked"
        -- because patience (36,000-360,000 evaluations; 18-180 s when this
        was found) is always far shorter than step timeout (120,000-
        1,080,000; 60-540 s): once patience has elapsed once, `now - self.last_change`
        stays >= patience on every later call too (nothing resets
        last_change once the search has genuinely stopped moving), so a
        patience-first check returns "no change" on every subsequent call
        and the step-timeout branch below it never runs again. Combined with
        LIMITS/MINIMIZE's full_changed gate in `_search` (silently `continue`
        on "no change" while full_changed is False -- meant only for the one
        tick right after a reset), a genuine plateau -- the search truly
        stops improving, not even by a float ULP -- fell into an infinite
        loop with no log line and no exit: "step timeout"'s job is exactly to
        rescue this case, but it was unreachable. Found live 2026-09-02: a
        MINIMIZE step ran 49+ minutes with zero new log output after issue
        #27's LIMITS fix changed the search landscape enough to trigger a
        real plateau for the first time in observed testing (not something
        that fix caused directly -- this check-ordering defect was already
        latent). Reproduced and confirmed in isolation before this fix
        (test_paths.py's "a genuine plateau reaches step timeout, not an
        infinite 'no change' loop" case).
        """
        now = self._clock()
        work = self._work()

        # The hold expires on its own even if nothing ever moves, so a phase
        # that genuinely cannot improve does not sit forever. The log line
        # reports active seconds; the decision runs on the work axis.
        if self.initial_hold:
            if work - self.work_started >= self.hold:
                if self.log is not None:
                    self.log.write("OFF", f"{clock(now - self.started)} (TIMEOUT)")
                self.initial_hold = False
                self.started = now
                self.work_started = work
            return False, ""

        # Step timeout, independent of the patience clock: a step whose model
        # value has not moved at all since the phase began is abandoned much
        # sooner than one still making progress.
        stalled = (self.last_model is not None
                   and self.start_model is not None
                   and self.last_model == self.start_model)
        limit = STEP_TIMEOUT_STALLED if stalled else STEP_TIMEOUT_PROGRESSING
        if work - self.work_started >= limit:
            return True, "step timeout"

        if self.slope_stop_due:
            return True, "slope stop"

        if work - self.work_last_change >= self.patience:
            return True, "no change"

        return False, ""


# --------------------------------------------------------------------------
# Search engine plumbing (pymoo) -- see the module docstring's SEARCH ENGINE
# section.
# --------------------------------------------------------------------------


class _ObjectiveProblem(ElementwiseProblem):
    """
    Wraps Driver.objective for pymoo. Formulation.evaluate works one vector
    at a time (a dict-keyed fixed-point iteration, not vectorized numpy), so
    this is an ElementwiseProblem -- one vector per call, matching
    differential_evolution's own objective signature exactly -- not pymoo's
    batched Problem.
    """

    def __init__(self, driver: "Driver", bounds: list[tuple[float, float]]):
        super().__init__(
            n_var=len(bounds), n_obj=1,
            xl=np.array([b[0] for b in bounds], dtype=float),
            xu=np.array([b[1] for b in bounds], dtype=float),
        )
        self._driver = driver

    def _evaluate(self, x, out, *args, **kwargs) -> None:
        out["F"] = self._driver.objective(x)


class _BatchObjectiveProblem(Problem):
    """
    Issue #21, phase 2. Wraps Driver.objective_batch for pymoo -- the
    batched counterpart to _ObjectiveProblem above, gated by
    USE_BATCH_OBJECTIVE. `elementwise` defaults to False on plain `Problem`
    (unlike `ElementwiseProblem`, which forces it True), so pymoo's own
    Evaluator dispatches `_evaluate` once per generation with the WHOLE
    population as one (pop_size, n_var) array, rather than once per
    individual -- see Formulation.evaluate_batch's docstring for why that
    collapses the per-individual Python-interpreter overhead that made
    _ObjectiveProblem's own docstring rule this out originally.
    """

    def __init__(self, driver: "Driver", bounds: list[tuple[float, float]]):
        super().__init__(
            n_var=len(bounds), n_obj=1,
            xl=np.array([b[0] for b in bounds], dtype=float),
            xu=np.array([b[1] for b in bounds], dtype=float),
        )
        self._driver = driver

    def _evaluate(self, x, out, *args, **kwargs) -> None:
        out["F"] = self._driver.objective_batch(x)[:, None]


class _ZeroInjection(Repair):
    """
    Snap a few coordinates of a freshly-bred offspring to exactly zero.

    DE on a continuous box can never reach an exact zero on its own -- the
    differential and binomial-crossover steps have no mechanism that snaps
    a coordinate to a bound -- yet an exact zero (or, in hard-limits phases,
    a dose that falls under Formulation._minimum_floor) is the only way a
    product's dose, and therefore its bit in Formulation.bitmask, actually
    clears. Without this, "drop this ingredient" is reachable only by a
    trial vector drifting under a moving, product-specific floor by luck --
    which is the mechanical reason issue #17 (RESOLVED_ISSUES.md) kept watching
    LIMITS/MINIMIZE escalate without ever dropping anything.

    Runs every generation (pymoo's Variant.do calls self.repair last, after
    its own polynomial mutation, so injected zeros survive into the trial
    vector), not just at population initialization -- dropping a second or
    third product matters as much as the first. Safe to run
    unconditionally: pymoo's ImprovementReplacement (DE._advance) keeps an
    injected offspring only if it actually scores better than the parent it
    would replace, so a bad zeroing costs one evaluation and is discarded.

    Python-only -- see this plan's / the module docstring's both-sides note;
    Frontline's evolutionary engine has no equivalent operator to mirror
    this into.

    Target selection (the user's call, 2026-09-03, replacing an earlier hard
    75/25 split between "always the smallest nonzero eligible coordinate"
    and "uniformly random eligible coordinate"): eligible, currently-
    nonzero coordinates are ranked ascending by current value -- rank 0 is
    the smallest, the genuine drop candidate closest to its dispensing
    floor (the same population limits_shortfall_count measures) -- and one
    is drawn without replacement per offspring with probability
    proportional to `ZERO_INJECT_RANK_DECAY ** rank`. One continuously-
    decaying weighting instead of two branches: every eligible coordinate
    stays reachable, nothing is hard-excluded, and the smallest candidate
    is simply the likeliest, tapering off smoothly rather than in a step.
    """

    def __init__(self, eligible: np.ndarray, probability: float,
                 max_count: int = ZERO_INJECT_MAX,
                 rank_decay: float = ZERO_INJECT_RANK_DECAY):
        super().__init__()
        self.eligible = np.flatnonzero(eligible)
        self.probability = probability
        self.max_count = max_count
        self.rank_decay = rank_decay

    def _do(self, problem, X, random_state=None, **kwargs):
        if self.probability <= 0 or len(self.eligible) == 0:
            return X
        rng = random_state or np.random.default_rng()
        for row in range(X.shape[0]):
            if rng.random() >= self.probability:
                continue
            values = X[row, self.eligible]
            nonzero = np.flatnonzero(values > 0)
            pool = self.eligible[nonzero] if len(nonzero) else self.eligible

            count = int(rng.integers(1, self.max_count + 1))
            count = min(count, len(pool))

            order = np.argsort(X[row, pool])
            ranked = pool[order]  # ascending by current value -- rank 0 first
            weights = self.rank_decay ** np.arange(len(ranked), dtype=float)
            weights /= weights.sum()
            targets = rng.choice(ranked, size=count, replace=False, p=weights)

            X[row, targets] = 0.0
        return X


class _ThresholdSnapInjection(Repair):
    """
    LIMITS-only: snap a straddling coordinate (0 < dose < its dispensing
    floor -- exactly what Formulation.straddling_products/
    limits_shortfall_count count) to either exactly 0 or exactly its floor,
    chosen at random per coordinate -- the user's request, matching how the
    Excel solver's own runs usually resolve a LIMITS shortfall: a below-
    floor product typically ends up snapped cleanly to one side or the
    other, not left straddling indefinitely.

    _ZeroInjection's exact 0.0 is one of the two targets here, but DE's own
    mutation/crossover has no equivalent way to land a continuous
    coordinate exactly on a product-specific, nonzero floor -- that value
    depends on this generation's rates/anchor chain (Formulation._add_dosed),
    not just the coordinate's own bounds, so it can't be a fixed constant
    the way 0.0 is. The floor-equivalent proportion is recovered from the
    row's OWN just-evaluated dose/proportion ratio,
    `proportion_at_floor = proportion * (floor / dose)` -- exact for a
    plain dosed product (dose is a strict linear function of its own raw
    coordinate for a fixed rates/totals context) but only a close estimate
    for a buffer/acid group member, whose raw coordinate is
    self-referentially normalized within its own group sum
    (Formulation._proportions: `raw[name] / buffer_sum * buffer_total`,
    where `buffer_sum` itself includes `raw[name]`), making dose a rational
    rather than linear function of that coordinate. Verified live: for a
    buffer product this lands within a few percent of the true floor, not
    exact -- acceptable since, like _ZeroInjection, any resulting trial is
    only kept if it scores better, never trusted outright. Doses for every
    row come from one evaluate_batch() call up front (issue #92) rather
    than a scalar Formulation.evaluate() per RNG-selected row -- the RNG
    gate/count/choice draws themselves stay a plain per-row loop, since
    they must interleave in exactly the original order (see _do).

    Used only for LIMITS (_search); every other phase keeps the plain
    _ZeroInjection -- LIMITS is the one phase whose own escalation
    criterion (limits_shortfall_count) is specifically about this
    straddling set, so it's the natural, narrowly-scoped place for this.
    """

    def __init__(self, driver: "Driver", free_products, eligible: np.ndarray,
                 probability: float, max_count: int = ZERO_INJECT_MAX):
        super().__init__()
        self._driver = driver
        self._free_products = free_products
        self.eligible = set(np.flatnonzero(eligible).tolist())
        self.probability = probability
        self.max_count = max_count

    def _do(self, problem, X, random_state=None, **kwargs):
        if self.probability <= 0 or not self.eligible:
            return X
        rng = random_state or np.random.default_rng()
        formulation = self._driver.formulation
        # One evaluate_batch() call for every row in X, up front, instead of
        # one scalar evaluate() call per RNG-selected row (issue #92).
        # Doses depend only on X, not on any RNG draw, so precomputing all
        # of them here never touches `rng` -- unlike gating row selection
        # itself, which MUST stay a plain rng.random() per row, drawn right
        # where the original scalar loop drew it (interleaved with that
        # row's own extra draws, before the next row's gate check). Gating
        # every row up front via one rng.random(X.shape[0]) call was tried
        # and looks equivalent in isolation, but desyncs the RNG stream the
        # moment more than one row is selected: verified live (issue #92)
        # against a scalar per-row reference -- the two agree until a
        # selected row's own extra draws (rng.integers/choice/random) run,
        # after which a later row's "gate" silently consumes what should
        # have been that row's own first extra draw instead.
        batch = formulation.evaluate_batch(X)
        for row in range(X.shape[0]):
            if rng.random() >= self.probability:
                continue
            doses = {name: values[row] for name, values in batch.doses.items()}
            straddling = {p.name: p for p in formulation.straddling_products(doses)}
            candidates = [
                i for i in self.eligible
                if self._free_products[i].name in straddling
            ]
            if not candidates:
                continue
            count = min(int(rng.integers(1, self.max_count + 1)), len(candidates))
            targets = rng.choice(candidates, size=count, replace=False)
            for index in targets:
                product = self._free_products[index]
                dose = doses.get(product.name, 0.0)
                proportion = X[row, index]
                if dose <= 0 or proportion <= 0:
                    continue
                if rng.random() < 0.5:
                    X[row, index] = 0.0
                else:
                    floor = formulation.minimum_floor(product)
                    # Exact for a plain dosed product, an estimate for a
                    # buffer/acid group member -- see the class docstring.
                    # Clipped to the declared bound since nothing else in
                    # the pipeline guarantees a custom repair's output
                    # stays in-box.
                    target = proportion * (floor / dose)
                    X[row, index] = min(target, problem.xu[index])
        return X


def _dither(variant: Variant, rng: np.random.Generator,
            f_range: tuple[float, float], cr_center: float,
            cr_spread: float) -> None:
    """
    Reassign F and CR before each generation's ask(). pymoo's Variant
    stores both as Real "parameters" (read once per ask() under
    NoParameterControl, which is why setting them here, right before ask(),
    is enough) with no built-in dithering of its own -- see the module
    docstring's SEARCH ENGINE section for why pymoo's own
    RandomParameterControl isn't used instead.
    """
    variant.F.set(float(rng.uniform(*f_range)))
    low = cr_center * (1.0 - cr_spread)
    high = cr_center * (1.0 + cr_spread)
    variant.CR.set(float(np.clip(rng.uniform(low, high), 1e-3, 1.0)))


def _seed_population(x0: np.ndarray, bounds: list[tuple[float, float]],
                      pop_size: int, eligible: np.ndarray,
                      rng: np.random.Generator) -> np.ndarray:
    """
    Build the initial population: row 0 is the warm start (the previous
    phase's result, clipped into bounds -- matching differential_evolution's
    own x0= behaviour, which replaces the best member of its initial
    population with x0 after Latin hypercube sampling); a Latin-hypercube
    block matching differential_evolution's default init='latinhypercube';
    and a zero-seeded block (the warm start with 1-3 random eligible
    coordinates forced to zero) so a few genuine drop candidates are present
    from the very first generation, not just found later by _ZeroInjection.
    """
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    n_var = len(bounds)

    remaining = pop_size - 1
    n_zero_seeded = max(1, remaining // 4) if len(eligible) else 0
    n_lhs = remaining - n_zero_seeded

    rows = [np.clip(x0, lo, hi)]

    if n_lhs > 0:
        sampler = qmc.LatinHypercube(d=n_var, seed=rng)
        unit = sampler.random(n=n_lhs)
        rows.append(qmc.scale(unit, lo, hi))

    eligible_idx = np.flatnonzero(eligible)
    for _ in range(n_zero_seeded):
        row = np.clip(x0, lo, hi).copy()
        if len(eligible_idx):
            count = min(int(rng.integers(1, 4)), len(eligible_idx))
            targets = rng.choice(eligible_idx, size=count, replace=False)
            row[targets] = 0.0
        rows.append(row)

    return np.vstack(rows) if len(rows) > 1 else np.array(rows)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


@dataclass
class PhaseConfig:
    name: str
    population: int = POPULATION_MULTIPLIER
    polish: bool = False
    hard_limits: bool = False
    mutation_items: float = MUTATION_ITEMS
    zero_inject: float = 0.0


@dataclass(frozen=True)
class Progress:
    """
    One streamed tick from a running Driver, handed to `observer` by
    reference -- Qt-free so this module never imports PySide6. Mirrors what
    a Result-producing point in Driver.run()/_search already has in scope;
    nothing here costs an extra evaluate() call.

    Contract for `observer`: called synchronously on the solver thread (the
    QThread SolveWorker.run() runs on, not the GUI thread). Must not block,
    must not raise, and must not touch Qt widgets directly -- the intended
    consumer is a latest-wins mailbox (fertz_gui/worker.py's
    ProgressMailbox), the same plain-attribute-under-the-GIL idiom this
    project already uses for SolveLog.entries, not a direct signal emit
    from this thread.
    """
    kind: str              # "generation" | "phase-start" | "phase-end" | "step"
    phase: str
    generation: int
    result: Result
    slope: float            # signed robust 30s improvement trend
    slope_current: float    # signed robust 5s improvement trend
    slope_ready: bool       # ConvergenceMonitor.has_slope
    elapsed: float           # active seconds since Driver.run() started
    active_count: int
    limits_step: int
    minimize_step: int
    evaluations: int = 0     # Driver.evaluations: search-objective work so far


class Driver:
    """Runs a formulation through the five phases."""

    def __init__(self, formulation: Formulation, log: SolveLog | None = None,
                 observer: Callable[["Progress"], None] | None = None,
                 name: str | None = None):
        self.formulation = formulation
        self.log = log or SolveLog()
        self.observer = observer
        self.name = name
        """VBA's module-level `FormulaName` -- purely a log label (issue
        #61's SHEET: line), nothing else reads it. Optional and None by
        default: Formulation itself carries no recipe-name concept (it's
        built straight from an override chain), so most callers -- tests,
        ad hoc scripts, a bare `solve()` call -- have no name to give and
        the SHEET: line is simply omitted rather than guessed at."""
        self._run_started: float = 0.0
        # Evaluation-work accounting (#103): one count per vector scored for
        # the search objective, whichever way it arrives (a generation, a
        # parent refresh, an L-BFGS-B polish probe). Written only by the
        # solver thread; other threads read plain ints under the GIL.
        # Reporting/rescale `Formulation.evaluate` calls are not search work
        # and stay uncounted (their cost shows up in active seconds).
        self._evaluations = 0
        self._refresh_evaluations = 0
        # Pause/resume is intentionally a Driver concern rather than a GUI
        # concern: CLI callers and both worker kinds then get identical,
        # timer-safe semantics. The condition sleeps the solver thread with
        # no polling; GUI calls only set flags and wake that condition.
        self._control = threading.Condition()
        self._pause_requested = False
        self._paused = False
        self._pause_started: float | None = None
        self._paused_seconds = 0.0
        self._monitor: ConvergenceMonitor | None = None  # set by _search
        self.error_factor = 1.0
        self._population_dirty = False
        self.minimize_step = -1
        self.limits_step = 0
        # Two bitmasks, matching VBA's LastBitMask/SmolBitMask -- both
        # seeded fresh at the start of MINIMIZE (_search):
        #   _minimize_bitmask       LastBitMask -- the last *accepted* set
        #                           (_minimize_step promotes it, on a pass).
        #   _minimize_smol_bitmask  SmolBitMask -- the last set *reacted to*,
        #                           updated on every callback tick that sees
        #                           a change (_minimize_react), whether or
        #                           not it's ever accepted.
        self._minimize_bitmask: int | None = None
        self._minimize_smol_bitmask: int | None = None
        # The buffer total has no dose/bitmask bit (#140), but crossing
        # zero is still a structural MINIMIZE change (#163).
        self._minimize_buffer_active: bool | None = None
        self._minimize_smol_buffer_active: bool | None = None
        # Bounce ratchet, matching VBA's SmolItemCount/LastItemCount (see
        # Formulation._shapers_external's Bounce comment for the term this
        # feeds). Both seeded fresh at the start of MINIMIZE (_search):
        #   _bounce_max   SmolItemCount -- the smallest active-product count
        #                 accepted or reacted to so far; only ever ratchets
        #                 down (_minimize_react), reset up to the current
        #                 count only on a genuinely accepted step
        #                 (_minimize_step). Pinned to Bounce_Max.
        #   _bounce_last  LastItemCount -- gates the ratchet's one-decrement-
        #                 per-reaction rule (VBA: only decrement if
        #                 LastItemCount - SmolItemCount = 0, i.e. nothing's
        #                 already been shaved off since the last reset).
        self._bounce_max: int | None = None
        self._bounce_last: int | None = None
        # VBA's saved formula column on the Data sheet -- what SaveThatShit
        # writes and LoadThatShit reads back (issue #42). Only a state that
        # cleared Quality_PassFail/Model_PassFail is ever written here, so
        # when MINIMIZE's ladder stops on a product-set change that fails
        # that bar, run() restores this instead of keeping the failing
        # trial. None until the first save; see _save_baseline/_load_baseline.
        self._baseline: dict[str, float] | None = None
        # Set from the GUI thread (SolveWorker.request_stop -> Driver.
        # request_stop) while a solve is in progress; read from the worker
        # thread inside _search's callback and run()'s phase loop below. A
        # plain bool, no lock -- the same cross-thread GIL-safety this
        # project already relies on for SolveLog reads (gui.py's module
        # docstring).
        self._stop_requested = False
        # Set from the GUI thread (M7's Console NEXT STEP button) while a
        # LIMITS/MINIMIZE ladder is running; read and consumed (one-shot,
        # not sticky -- a second press is needed for the next rung too)
        # inside _search's generation loop. See request_next_step's
        # docstring for the VBA mapping.
        self._next_step_requested = False
        # A distinct one-shot from NEXT STEP: ends the current whole phase
        # cleanly, rather than only one LIMITS/MINIMIZE ladder rung.
        self._next_phase_requested = False

    def _active_now(self) -> float:
        """Wall-clock timestamp with acknowledged pauses removed."""
        now = time.time()
        paused = self._paused_seconds
        if self._paused and self._pause_started is not None:
            paused += now - self._pause_started
        return now - paused

    @property
    def elapsed(self) -> float:
        """Active seconds consumed by the current run."""
        return max(0.0, self._active_now() - self._run_started)

    @property
    def evaluations(self) -> int:
        """Search-objective vectors scored by this Driver, refreshes and
        polish probes included (cumulative across runs)."""
        return self._evaluations

    @property
    def refresh_evaluations(self) -> int:
        """The part of `evaluations` spent re-scoring parents after a weight
        change (#53) rather than on new trial vectors."""
        return self._refresh_evaluations

    def _work_now(self) -> float:
        """Evaluation work, in evaluations: the axis ConvergenceMonitor
        decides hold/patience/timeouts/slope stop on (#103). It only
        advances while the objective is being scored, so pauses and CPU
        speed cannot move a stop."""
        return float(self._evaluations)

    @property
    def is_paused(self) -> bool:
        """True after Pause is requested, including its safe-point wait."""
        with self._control:
            return self._pause_requested or self._paused

    def request_stop(self) -> None:
        """
        The Python analogue of btnLetsStop_Click setting Public LetsStop =
        True (Module1.bas). Checked first thing in _search's per-generation
        loop -- ShowTrial's LetsStop check, throttled to every 100th raw
        Solver-trial callback there, returns 1 to abort SolverSolve; here
        it's checked once per generation and breaks out of the loop to the
        same effect -- and in run()'s phase loop, the analogue of
        RunTheSolver's post-SolverSolve `If LetsStop = True` exit and
        Test.cls's outer `If LetsStop = True Then GoTo EndIt`.

        Deliberate simplification vs. ShowTrial: VBA logs one more
        WriteToLogsLimits/WriteToLogsMinimize step-summary line before
        aborting LIMITS/PRE-MIN/MINIMIZE specifically (INITIAL/BOUNCE abort
        silently there too); here every phase gets the same one-line STOP
        entry from run() instead, regardless of which phase it interrupts.
        """
        with self._control:
            self._stop_requested = True
            self._control.notify_all()

    def request_pause(self) -> None:
        """Pause at the next safe search/polish callback boundary.

        The request itself does not freeze elapsed time: the currently
        executing generation or local-optimizer iteration is real work and
        completes first. `_checkpoint()` acknowledges the request, records
        the pause start, and blocks until Resume, Stop, or NEXT PHASE.
        """
        with self._control:
            if not self._stop_requested:
                self._pause_requested = True

    def request_resume(self) -> None:
        """Resume an acknowledged pause, or cancel a pending pause request."""
        with self._control:
            self._pause_requested = False
            if self._paused:
                if self._pause_started is not None:
                    self._paused_seconds += time.time() - self._pause_started
                self._pause_started = None
                self._paused = False
            self._control.notify_all()

    def request_next_phase(self) -> None:
        """Finish the current phase now and advance to the next selected one.

        Unlike NEXT STEP, this applies to every phase. It is consumed at the
        next safe point, skips remaining evolutionary work and local polish,
        but leaves `run()` to perform the ordinary phase-end acceptance,
        restore, drop, and reference bookkeeping. A paused driver remains
        paused after that phase has been finalized.
        """
        with self._control:
            if not self._stop_requested:
                self._next_phase_requested = True
                self._control.notify_all()

    def _checkpoint(self) -> str | None:
        """Honor control requests at a solver-thread safe point.

        Returns ``"stopped"`` or ``"next phase"`` to end the current
        search. Pause itself returns only after Resume; a NEXT PHASE while
        paused wakes this checkpoint but deliberately leaves pause active
        for the phase that follows.
        """
        resumed = False
        with self._control:
            if self._stop_requested:
                return "stopped"
            if self._next_phase_requested:
                self._next_phase_requested = False
                self.log.write("NEXT", "phase")
                return "next phase"
            if self._pause_requested:
                self._pause_requested = False
                self._paused = True
                self._pause_started = time.time()
                self.log.write("PAUSE", wall_clock())
            while self._paused:
                self._control.wait()
                if self._stop_requested:
                    return "stopped"
                if self._next_phase_requested:
                    self._next_phase_requested = False
                    self.log.write("NEXT", "phase")
                    return "next phase"
                resumed = True
            if resumed:
                self.log.write("RESUME", wall_clock())
        return None

    def request_next_step(self) -> None:
        """
        The Python analogue of btnNextStep_Click / Public NextStep = True
        (Module1.bas): force the *current ladder rung* to conclude, without
        aborting the phase or the run the way request_stop does. Only
        LIMITS and MINIMIZE have a ladder (an `escalator` in _search's
        terms) -- a request arriving during INITIAL/PRE-MIN/BOUNCE is
        consumed and silently ignored, matching that there is no "next
        rung" for a single-shot phase to skip to.

        One-shot: consumed the first time _search's generation loop checks
        it, exactly like the sheet's own NextStep flag (VBA clears it right
        after ShowTrial reads it), so forcing five rungs in a row needs five
        presses, one per rung, the same as five clicks on the sheet.

        Bypasses the "no change at all" guard next to this check in
        _search (monitor.full_changed) the same way VBA's own
        Override:=True argument to LimitsStepDone/MinimizeStepDone does for
        a step timeout -- an explicit human request to move on outranks
        "nothing has been tried yet" the same way a timeout does.
        """
        self._next_step_requested = True

    def _notify(self, kind: str, phase: str, generation: int, result: Result,
                monitor: "ConvergenceMonitor | None" = None) -> None:
        """
        Build and hand one Progress tick to `observer`, if any -- a no-op
        with zero Progress construction cost when nothing is listening,
        same discipline as B3's evaluate(breakdown=False). `monitor`
        supplies slope/slope_current/slope_ready when this phase actually
        has one running: "generation" always does; "phase-start" never does
        (_prepare runs before _search creates one); "phase-end" has one
        only if this phase's _search actually built it (see self._monitor,
        reset to None at the top of _search, for the LIMITS-skip case).
        """
        if self.observer is None:
            return
        self.observer(Progress(
            kind=kind, phase=phase, generation=generation, result=result,
            slope=monitor.slope if monitor is not None else 0.0,
            slope_current=monitor.slope_current if monitor is not None else 0.0,
            slope_ready=monitor.has_slope if monitor is not None else False,
            elapsed=self.elapsed,
            active_count=self.formulation.count_active(result.doses),
            limits_step=self.limits_step,
            minimize_step=self.minimize_step,
            evaluations=self._evaluations,
        ))

    # -- objective ---------------------------------------------------------

    def objective(self, vector) -> float:
        self._evaluations += 1
        return self.error_factor * self.formulation.evaluate(
            list(vector)).error_value

    def objective_batch(self, vectors) -> np.ndarray:
        """Batched sibling of objective() (issue #21, phase 2) -- one call
        scores a whole (pop_size, n_var) generation via
        Formulation.evaluate_batch, returning an (pop_size,) array."""
        self._evaluations += len(vectors)
        return (self.error_factor
               * self.formulation.evaluate_batch(vectors).error_value)

    # -- weights -----------------------------------------------------------

    def _set(self, name: str, value) -> None:
        self.formulation.parameter_set.pin(name, value)
        self._population_dirty = True

    def _refresh_population_fitness(self, algorithm: DE, problem: Problem) -> None:
        """Score parents and refresh DE ranks/best after parameter changes.

        A rescale preserves the objective only at its reference vector;
        replacement must compare every parent under the current objective
        (#53). Use the evaluator so scalar/batch mode and evaluation counts
        remain consistent with ordinary generations.
        """
        if not self._population_dirty:
            return
        population = algorithm.pop
        assert population is not None  # only refreshed after the first tell()
        algorithm.evaluator.eval(problem, population,
                                 skip_already_evaluated=False)
        self._refresh_evaluations += len(population)
        FitnessSurvival().do(problem, population, return_indices=True)
        algorithm._set_optimum()
        self._population_dirty = False

    def _rescale(self, name: str, weight: float, vector: list[float]) -> None:
        """
        Change a weight and keep the objective continuous across the change.

        Ported from SetRatioMin / SetRatioLim: evaluate at the old weight,
        evaluate at the new one, carry the ratio forward. Without it the first
        trial after an escalation looks like a large regression and the
        monitor ends the phase immediately.

        `vector` must be wherever the search currently *is* -- confirmed by a
        fresh read of SetRatioMin/SetRatioLim, 2026-09-04, neither ever
        resets a cell before its `Recalculate` pair; they toggle
        Minimize_W/Limits_W_Max around whatever the sheet's live cells
        already hold (the trial in progress), never a fixed reference point.
        Every call site here passes the vector the search is actually
        sitting on right now (the reacting/escalating result, or the
        phase's own entry vector before any search has run yet) -- never
        `Formulation.initial_vector()` (an earlier version of this used
        that, unconditionally; wrong, and the reason issue #17's freeze
        happened at all, see below).

        Why the reference point matters despite this being "just a scalar":
        the ratio this computes holds `error_value(vector, ...)` exactly
        continuous *at that one vector* -- for any other point x, whatever
        residual the weight change leaves behind is proportional to how far
        x's own minimize-term contribution differs from vector's. Using a
        reference far from where the population actually lives (the
        original saved recipe, tens of ladder rungs back) left every
        individual's *cached* score arbitrarily discontinuous relative to a
        freshly-evaluated one under the new weight -- pymoo's
        `ImprovementReplacement` compares exactly those two numbers, so a
        wrong-reference discontinuity large enough (confirmed live,
        2026-09-03, ~0.038 against a ~1e-5 per-rung signal) made every
        replacement decision in the population structurally impossible to
        win, for as long as it took the ladder to climb back to where the
        reference vector had been evaluated. Using the current vector keeps
        that residual small for whoever the search is actually near,
        matching VBA's own guarantee.

        The remaining non-reference residual is handled by refreshing all
        parent fitness before the next DE generation (#53).
        """
        before = self.formulation.evaluate(vector).error_value
        self._set(name, weight)
        after = self.formulation.evaluate(vector).error_value
        if after:
            self.error_factor = (before * self.error_factor) / after

    def _snapshot_reporting(self) -> dict:
        """The run-entry values of every weight a phase goes on to mutate."""
        parameters = self.formulation.parameters()
        return {name: parameters.get(name) for name in REPORTING_PARAMETERS}

    def _reporting_evaluate(self, vector: list[float], snapshot: dict,
                            hard_limits: bool,
                            breakdown: bool = False) -> Result:
        """
        Evaluate for the reported START/END triple, at the run's entry state.

        Restores `snapshot` (and `hard_limits`, a setting rather than a
        parameter but mutated per phase just the same), evaluates, then puts
        the working values back untouched -- the search continues from
        exactly where it was. Mirrors RunTheSolver's Minimize_W_Temp
        save/restore around its ErrorEnd read; see REPORTING_PARAMETERS.

        VBA's companion `ErrorValueFactor = 1` has no analogue to port here:
        `error_factor` scales `objective()`/`objective_batch()` only, never
        `Formulation.evaluate()`, so it cannot reach the Quality/Model/Score
        this reads. Deliberately not reset, rather than reset for the look
        of fidelity.

        `breakdown` (M6) is threaded straight through to `evaluate()` --
        only `run()`'s own END call ever passes it True, and only on
        request. It must go through this method rather than a caller
        re-evaluating `vector` afterward: `score`/`shapers_external` are
        measured against the *reporting* (run-entry) weights this method
        temporarily restores, which are not what `self.formulation` holds
        once `run()` returns them to their working (possibly escalated,
        e.g. Bounce_W ratcheted to 1e6) values -- a caller-side re-evaluate
        would reproduce `quality`/`model` but not `score`.
        """
        working = self._snapshot_reporting()
        working_hard_limits = self.formulation.settings.hard_limits
        for name, value in snapshot.items():
            self._set(name, value)
        self.formulation.settings.hard_limits = hard_limits
        try:
            return self.formulation.evaluate(vector, breakdown=breakdown)
        finally:
            for name, value in working.items():
                self._set(name, value)
            self.formulation.settings.hard_limits = working_hard_limits

    # -- phases ------------------------------------------------------------

    def run(self, phases=PHASES, seed: int | None = None,
            vector: list[float] | None = None,
            breakdown: bool = False) -> Result:
        """
        `vector`, if given, overrides the starting point that would
        otherwise come from Formulation.initial_vector() (the saved/current
        parameter values) -- e.g. a uniformly random starting point, to see
        how the search behaves with no warm start at all. Clipped to
        Formulation.bounds() for safety.

        `breakdown` (M6, default False) asks the final END evaluate --
        and only that one, not START, not any phase's own internal evaluate
        -- to attach Result.breakdown/contributions, so a caller can inspect
        why a just-finished solve scored what it did. See
        _reporting_evaluate's docstring for why this has to be threaded
        through it rather than done by the caller afterward.
        """
        if vector is None:
            vector = self.formulation.initial_vector()
        else:
            bounds = self.formulation.bounds()
            vector = [min(max(v, lo), hi) for v, (lo, hi) in zip(vector, bounds)]
        # Keep controls requested before the worker enters run() (the brief
        # GUI-thread race) but reset only this run's accumulated active time.
        self._paused_seconds = 0.0
        self._pause_started = None
        self._run_started = self._active_now()

        # Both endpoints of START/END/DELTA are measured here, at the run's
        # entry weights, so the triple compares like with like (issue #57).
        # That state is also the recipe's own resolved parameters -- the
        # state it has when archived and when re-loaded -- which makes the
        # reported END directly comparable to the residual it started from,
        # and reproducible later from the saved proportions alone.
        reporting = self._snapshot_reporting()
        reporting_hard_limits = self.formulation.settings.hard_limits

        opening = self._reporting_evaluate(vector, reporting,
                                           reporting_hard_limits)
        self.log.write("START", self._triple(opening))
        last_result = opening  # kept fresh for phase-start notifications below

        for name in phases:
            config = self._configure(name)
            self.formulation.settings.hard_limits = config.hard_limits
            self._prepare(name, vector)
            self._notify("phase-start", name, 0, last_result)

            # RunTheSolver's own per-phase WriteToLogsStart/SHEET:/STEP:
            # trio (issue #61's minimal-parity slice -- ported: the
            # wall-clock timestamp and formula/phase labels; NOT ported:
            # RATE:/DIGITS:/POP:/ITEMS:/MASK:/CODE:/BLC-S:/SLOPE: or a
            # second, per-phase Q/M/S START bracket -- left open in #61,
            # already covered by the one-line phase summary below or with
            # no real pymoo equivalent). Written before logged_before is
            # captured, same as OFF: is excluded below, so these three
            # lines never count as "the phase logged something of its
            # own". VBA reuses the literal "START"/"END" labels for both
            # this wall-clock stamp and the Q/M/S triple elsewhere in the
            # same log -- kept as-is rather than inventing a label VBA
            # doesn't have; position in the log (right after STEP:, before
            # any Q=/M=/S= line) disambiguates the two.
            self.log.write("START", wall_clock())
            if self.name:
                self.log.write("SHEET", self.name)
            # Unabbreviated -- VBA's ThisStep here is "INITIAL"/"LIMITS"/
            # "PRE-MIN"/"MINIMIZE"/"BOUNCE" verbatim; LOG_LABELS' INIT/MIN/
            # PREMIN abbreviations are only for the fixed-width per-step
            # ladder lines below, not this setup line.
            self.log.write("STEP", name)

            # LIMITS/MINIMIZE log each escalation step themselves, from
            # inside _search -- as many lines as the real stopping condition
            # takes, matching ShowTrial. Only fall back to the one-line
            # summary below if the phase ended before logging anything of
            # its own (e.g. no free variables at all, so _search returns
            # immediately).
            logged_before = len(self.log.entries)
            vector, reason = self._search(vector, config, seed)

            if reason == "stopped":
                # RunTheSolver's post-SolverSolve `If LetsStop = True Then
                # WriteToLogs "**STOP: STOP BUTTON" ... Exit Sub` -- skip
                # this phase's commit bookkeeping (_finish/_record) and
                # break the phase sequence, the analogue of Test.cls's
                # multi-phase drivers' own `If LetsStop = True Then GoTo
                # EndIt`. The final evaluate/END/DELTA/TIME tail below still
                # runs on whatever vector the aborted phase left behind, so
                # a stopped solve returns a valid partial Result rather
                # than raising.
                self.log.write("STOP", "stop button")
                # WriteToLogsEnd still runs after the STOP branch in VBA
                # (Module1.bas reaches it before its own later `If LetsStop
                # = True Then ... Exit Sub`) -- issue #61's minimal-parity
                # wall-clock close for this phase, same label caveat as the
                # START write above.
                # (VBA's own trailing vbNewLine skipped, matching every
                # other vbNewLine-suffixed WriteToLogs call already ported
                # here without it -- e.g. "SKIP"/"NO CHANGE" -- rather than
                # reproducing whitespace this port has never tried to.)
                self.log.write("END", wall_clock())
                break

            if name == "MINIMIZE":
                # RunTheSolver's post-solve n=4 block: `If LetsStop <> True
                # Then LoadThatShit FormulaName` -- reload the saved column,
                # discarding whatever the just-stopped search was holding
                # (issue #42). MinimizeStepDone only ever wrote the recipe
                # there on a step that cleared Quality/Model_PassFail, so a
                # ladder that stopped on a failing product-set change reverts
                # to the last accepted step -- or, if none ever passed, to
                # PRE-MIN's state, or LIMITS' if PRE-MIN was worse too. The
                # `LetsStop` guard is the `reason == "stopped"` break above.
                # Done before the evaluate below so END/DELTA, _finish and
                # the phase-end line all report the restored state, matching
                # VBA computing its ErrorEnd figures after LoadThatShit.
                vector = self._load_baseline(vector)

            result = self.formulation.evaluate(vector)

            if name == "PRE-MIN":
                # SwitchToMinimize: PRE-MIN's result becomes the fallback
                # baseline only if it clears both pass/fail flags, otherwise
                # VBA logs "SKIP: PREMIN WORSE" and moves to n=4 without
                # saving, leaving LIMITS' state as the fallback (issue #42).
                # Checked before _finish below, which would otherwise lower
                # Quality/Model_Ideal_Limits to this very result and make the
                # comparison self-referential (threshold = own value / 0.8,
                # which always passes). The chkMinAfterPre early-out that
                # guards this whole branch in VBA is eliminated per project
                # decision -- Python always takes the pass/fail-gated path
                # (README, "Not ported").
                parameters = self.formulation.parameters()
                if (pass_fail(result.quality,
                              parameters.get("Quality_Ideal_Limits"))
                        and pass_fail(result.model,
                                      parameters.get("Model_Ideal_Limits"))):
                    self._save_baseline(vector)
                else:
                    self.log.write("SKIP", "PREMIN WORSE")

            # Update the reference before logging, so a phase that improves on
            # the reference is reported against the value it just set rather
            # than the stale one.
            self._finish(name, result)
            self._notify("phase-end", name, 0, result, self._monitor)
            if name == "MINIMIZE":
                # BOUNCE's own product-drop commit (issue #13): VBA's
                # ZeroItems(True) fires unconditionally at BOUNCE's setup
                # (Module1.bas, n=5), locking in whatever MINIMIZE
                # settled on before BOUNCE's own search ever runs.
                vector = self._commit_zero_items(vector, result)
            last_result = result
            # "Logged something of its own" means a real step/skip summary
            # (LIMITS:/MIN:/OLD:/NEW:/ERROR:/SKIP:), not just the "OFF:"
            # hold-release marker (issue #32) that every phase can emit
            # incidentally -- otherwise INITIAL/PRE-MIN/BOUNCE's only
            # content is that bare marker and their real one-line summary
            # (N=/Q=/M=/S=) never gets recorded at all. Found live
            # 2026-09-03: every completed phase's log was missing its
            # INIT:/PREMIN:/BOUNCE: line the moment #32 landed.
            logged_own_summary = any(
                not entry.startswith("OFF:")
                for entry in self.log.entries[logged_before:])
            if not logged_own_summary:
                self._record(name, result, reason)

            # WriteToLogsEnd -- the very last thing RunTheSolver logs for
            # this phase, after any step/skip summary above (issue #61's
            # minimal-parity slice; same label-reuse note as the START
            # write earlier in this loop).
            self.log.write("END", wall_clock())

        # Normalized the same way START was, and returned that way too: the
        # caller's `result.score` is then the same number the END line
        # reports, and the same one re-evaluating the saved proportions
        # gives back. Proportions and Quality/Model are unaffected by these
        # weights, so only `score` moves.
        vector = self._zero_idle_buffer_total(vector)
        final = self._reporting_evaluate(vector, reporting,
                                         reporting_hard_limits,
                                         breakdown=breakdown)
        self.log.write("END", self._triple(final))
        self.log.write("DELTA", self._triple_delta(opening, final))
        self.log.write("TIME", clock(self.elapsed))
        return final

    @staticmethod
    def _triple(result: Result) -> str:
        return (f"Q = {result.quality:.6f}, M = {result.model:.6f}, "
                f"S = {result.score:.6f}")

    @staticmethod
    def _triple_delta(first: Result, last: Result) -> str:
        return (f"Q = {last.quality - first.quality:.6f}, "
                f"M = {last.model - first.model:.6f}, "
                f"S = {last.score - first.score:.6f}")

    def _record(self, phase: str, result: Result, reason: str) -> None:
        """One line per phase, in a fixed-width layout."""
        # Read the parameter table fresh rather than the snapshot taken when
        # the result was evaluated: _finish has just updated the reference
        # values this line reports against.
        parameters = self.formulation.parameters()
        quality_ideal = parameters.get("Quality_Ideal") or result.quality
        model_ideal = parameters.get("Model_Ideal") or result.model
        quality_percent = (quality_ideal / result.quality * 100
                           if result.quality else 0.0)
        model_percent = (model_ideal / result.model * 100
                         if result.model else 0.0)

        self.log.write(
            LOG_LABELS.get(phase, phase),
            f"W = {fixed(parameters.get('Minimize_W', 0.0) or 0.0, 2, 3)}, "
            f"N = {self.formulation.count_active(result.doses):02d}, "
            f"Q = {result.quality:.6f}, {fixed(quality_percent, 3, 1)}%, "
            f"M = {result.model:.6f}, {fixed(model_percent, 3, 1)}%, "
            f"S = {result.score:.6f}, {reason}"
        )

    def _record_limits(self, result: Result, count: int,
                        monitor: ConvergenceMonitor) -> None:
        """WriteToLogsLimits: W_0/W_max (not the generic weight field),
        Limits_count, Q/M/S with no percent, elapsed-this-step, slope."""
        w_max = self.formulation.parameters().get("Limits_W_Max", 0.0) or 0.0
        w_0 = w_max / LIMITS_W_0_DIVISOR
        self.log.write(
            "LIMITS",
            f"W_0 = {fixed(w_0, 2, 5)}, W_max = {fixed(w_max, 2, 5)}, "
            f"N = {count:02d}, "
            f"Q = {result.quality:.6f}, M = {result.model:.6f}, "
            f"S = {result.score:.6f}, "
            f"{clock(monitor.elapsed)}, "
            f"{fixed(monitor.slope * SLOPE_DISPLAY_SCALE, 3, 3)}"
        )

    def _record_minimize(self, result: Result, accepted: bool,
                          monitor: ConvergenceMonitor) -> None:
        """WriteToLogsMinimize: Minimize_W, Total_Count (not Minimize_count),
        Q/M/S with percent, elapsed-this-step, slope, asterisk on an accepted
        (product-dropping) step."""
        parameters = self.formulation.parameters()
        weight = parameters.get("Minimize_W", 0.0) or 0.0
        quality_ideal = parameters.get("Quality_Ideal") or result.quality
        model_ideal = parameters.get("Model_Ideal") or result.model
        quality_percent = (quality_ideal / result.quality * 100
                           if result.quality else 0.0)
        model_percent = (model_ideal / result.model * 100
                         if result.model else 0.0)
        self.log.write(
            "MIN",
            f"M = {fixed(weight, 2, 3)}, "
            f"N = {self.formulation.count_active(result.doses):02d}, "
            f"Q = {result.quality:.6f}, {fixed(quality_percent, 3, 1)}%, "
            f"M = {result.model:.6f}, {fixed(model_percent, 3, 1)}%, "
            f"S = {result.score:.6f}, "
            f"{clock(monitor.elapsed)}, "
            f"{fixed(monitor.slope * SLOPE_DISPLAY_SCALE, 3, 3)}{'*' if accepted else ''}"
        )

    # -- escalation ladders --------------------------------------------------
    # LimitsStepDone / MinimizeStepDone, minus the Excel save/exit side
    # effects and minus chkDrrtyMin (eliminated per project decision -- its
    # OR-alternative accept condition in MinimizeStepDone is simply dropped,
    # always taking the plain Quality_PassFail-and-Model_PassFail path).
    # Called from _search's callback once ConvergenceMonitor decides a step
    # has settled; return True to keep searching (weight stepped, monitor
    # reset), False to genuinely stop the phase.

    def _minimize_react(self, vector: list[float], result: Result,
                         monitor: ConvergenceMonitor) -> str | None:
        """
        Immediate reaction to a structural change mid-MINIMIZE (ShowTrial's
        inline "Minimize stuff" block: `If MakeBitMask <> SmolBitMask`,
        checked every `BigLoopCount Mod 100 = 0` calls in VBA -- a throttle
        that exists purely because recalculating the Excel sheet on every
        raw trial was too slow, not because checking less often is the
        actually-wanted behaviour. The search loop's own generation cadence
        already fires far less often than a raw trial -- one per generation,
        not one per population member -- so every call here stands in for
        that throttle with no separate gate needed; this runs on every tick.

        This is separate from, and runs before, the patience-gated
        accept/reject decision (_minimize_step / MinimizeStepDone): the
        instant a trial's active product set differs from the last one
        reacted to (SmolBitMask), the ladder restarts from its gentle rung
        (Increase_Minimize_W) so the search re-explores around the new
        point at once, without waiting for patience to expire. Whether that
        new set is actually worth keeping is still decided later, by
        _minimize_step, once the monitor says a step has settled.

        The total's zero/nonzero state supplements the product mask for
        reaction, acceptance and loop detection (#163).

        Returns "loop" if this lands back on the last genuinely *accepted*
        set (SmolBitMask = LastBitMask -- VBA's "ERROR: LOOP": the phase is
        oscillating between two states rather than making progress, so it
        stops for real instead of escalating forever), "reacted" if the
        ladder just restarted, or None if the set hasn't moved and the
        caller should fall through to the normal observe/finished check.
        """
        bitmask = self.formulation.bitmask(result.doses)
        buffer_active = self._buffer_total_active(result)
        if (bitmask == self._minimize_smol_bitmask
                and (self._minimize_smol_buffer_active is None
                     or buffer_active == self._minimize_smol_buffer_active)):
            return None

        self._record_minimize(result, False, monitor)
        # Matches bitmask()'s own scope (issue #40): a supplemental-water
        # row (is_supplemental_water, issue #85) never gets a bit at all, so
        # the dump shouldn't reserve width for it.
        width = sum(1 for p in self.formulation.products
                   if not p.is_supplemental_water)
        self.log.write("OLD", format(self._minimize_smol_bitmask or 0, f"0{width}b"))
        self._minimize_smol_bitmask = bitmask
        self._minimize_smol_buffer_active = buffer_active
        self.log.write("NEW", format(bitmask, f"0{width}b"))
        self.log.write("BUFFER", f"total active={buffer_active}")

        # Bounce ratchet (ShowTrial's counterpart): the ceiling only ever
        # tightens, even when this reaction's new count is *higher* than
        # before -- and only by one step per reaction (`LastItemCount -
        # SmolItemCount = 0` guards against decrementing twice before a step
        # is ever accepted). Mode 2 -- strict equality -- holds until
        # _minimize_step next accepts a step and resets it.
        count = self.formulation.count_active(result.doses)
        if (self._bounce_max is not None and count < self._bounce_max
                and (self._bounce_last - self._bounce_max) == 0):
            self._bounce_max -= 1
        self._set("Bounce_Mode", 2)
        self._set("Bounce_Max", self._bounce_max)

        self.minimize_step = -1
        step = self.minimize_step
        self.minimize_step += 1
        self._rescale("Minimize_W", minimize_weight(step), vector)
        # A change in the active product set means the search has moved to a
        # structurally different formulation, so patience re-arms -- and if
        # there is still ground to make up, to a much shorter fuse. VBA
        # scopes this to MINIMIZE only (ShowTrial's `If n = 4 Then`
        # "Minimize stuff" block, confirmed against Module1.bas 2026-09-03,
        # issue #14); INITIAL/LIMITS/PRE-MIN/BOUNCE never get it there. It
        # lives here, not in ConvergenceMonitor.observe: this reaction runs
        # first on every generation and consumes the changed mask, so a
        # check inside observe never saw one (issue #184).
        monitor.reset(result, patience=(
            PATIENCE_HURRIED if monitor.far_from_ideal(result)
            else PATIENCE_EVALUATIONS))

        if (bitmask == self._minimize_bitmask
                and (self._minimize_buffer_active is None
                     or buffer_active == self._minimize_buffer_active)):
            self.log.write("ERROR", "LOOP")
            self._record_minimize(result, False, monitor)
            return "loop"
        return "reacted"

    def _limits_step(self, vector: list[float], result: Result,
                      monitor: ConvergenceMonitor) -> bool:
        count = self.formulation.limits_shortfall_count(result.doses)
        self._record_limits(result, count, monitor)
        if count == 0:
            # LimitsStepDone's stop branch does the full SaveThatShit before
            # returning True -- LIMITS' settled state is the fallback until
            # PRE-MIN or a MINIMIZE step replaces it (issue #42).
            self._save_baseline(vector)
            return False
        step = self.limits_step
        self.limits_step += 1
        self._rescale("Limits_W_Max", limits_weight(step), vector)
        monitor.reset(result)
        return True

    def _save_baseline(self, vector: list[float]) -> None:
        """
        VBA's full `SaveThatShit FormulaName` -- write the current state to
        the Data sheet's saved formula column (issue #42).

        Only called where VBA calls the full, one-argument form: LIMITS'
        skip branches and LimitsStepDone's stop, SwitchToMinimize when
        PRE-MIN clears both pass/fail flags, and MinimizeStepDone's accept
        branch. The two-argument `SaveThatShit FormulaName, True` form that
        also appears at those sites (and, alone, in MinimizeStepDone's
        *fail* branch) skips every row whose SaveColumn isn't 3 -- it saves
        only the Minimize_W bookkeeping cells, which Python keeps in
        self.minimize_step and the parameter table rather than in a saved
        column, so it needs no snapshot of its own. That asymmetry is the
        whole mechanism: a failing step saves the ladder position but NOT
        the recipe, so the recipe stays at the last state that passed.

        Stored as the raw search vector keyed by product name -- not
        `result.doses` (dispensed quantities) and not `result.proportions`
        (group-normalized shares, which equal the vector only for a saved
        recipe's own stored values and diverge on any searched one). Keyed
        by name rather than positionally so a later _commit_zero_items that
        shrinks free_products() can't misalign the restore.
        """
        self._baseline = {p.name: value for p, value
                          in zip(self.formulation.free_products(), vector)}

    def _load_baseline(self, vector: list[float]) -> list[float]:
        """
        VBA's `LoadThatShit FormulaName`, called from RunTheSolver's
        post-solve `n = 4` block under `If LetsStop <> True` (issue #42):
        reload the sheet from the saved formula column, discarding whatever
        the just-stopped MINIMIZE search was holding.

        With no baseline saved yet (nothing ever cleared the pass/fail bar)
        there is nothing to fall back to, so the current vector stands --
        matching VBA, where LoadThatShit would read back whatever the
        column already held from an earlier phase.
        """
        if self._baseline is None:
            return vector
        return [self._baseline.get(p.name, 0.0)
                for p in self.formulation.free_products()]

    def _commit_zero_items(self, vector, result: Result) -> list[float]:
        """
        Port of VBA's ZeroItems(SetFalse:=True) (Module1.bas, issue #13).
        Every free product whose dose has settled at (or below) zero gets
        permanently dropped: its On_* flag pinned False, so
        free_products()/bounds() genuinely shrink for every later phase
        (matching SolverAdd's narrowed range) instead of staying a live,
        searchable variable that can drift nonzero again.

        VBA also explicitly zeroes the dropped row's own raw proportion cell
        alongside flipping On? off -- ported here too, pinning the product's
        own P_* parameter to 0. Without that, a disabled product's stale
        pinned parameter would still resurface through _proportions()'s
        per-product fallback and silently inflate its group's raw-proportion
        sum -- exactly the landmine issue #19 flagged as latent; this commit
        is the first mechanism that actually creates the scenario it warned
        about.

        Called from three places, matching ZeroItems' real call sites in
        Module1.bas's RunTheSolver (n=2's two paths, and n=5 -- several
        further intermediate calls at each collapse to the same net effect,
        since dropping is idempotent):
          * inside _search, for LIMITS specifically, between its DE
            ladder settling and its own local-polish pass -- VBA locks a
            product off before LIMITS' LinearSolverPass sub-call runs, so
            that pass can't wiggle it back nonzero.
          * inside _search, for LIMITS' own entry-shortfall skip (issue
            #33/#39-adjacent, added 2026-09-04) -- VBA's SkipLinear = True
            branch doesn't exit RunTheSolver early; it falls through to
            n=2's own unconditional `If LetsStop <> True Then ZeroItems
            (True)` cleanup, which runs whether or not the skip fired. The
            original #33 port only matched the skip *decision*, not this;
            without it, everything already inactive coming out of INITIAL
            stayed a live, searchable variable straight into PRE-MIN.
          * here in run(), right after MINIMIZE finishes and before
            BOUNCE begins -- VBA's n=5 setup, an unconditional
            ZeroItems(True) call.

        Which products to drop is read from `result.doses` -- VBA's
        ZeroItems tests the Qty column (`wsTest.Cells(i, QtyColumn) <= 0`),
        which is the dispensed quantity, not the percent column. The
        P_Buffer_Total pseudo-product (issue #140) is the one exception:
        it has no dose at all, so it's excluded from this generic path and
        handled by its own branch below, matching ZeroItems' explicit
        `"Total"`-prefix carve-out.

        The rebuilt `vector`, though, must come from the incoming `vector`
        itself -- no field of `result` carries the raw parameter values.
        The search vector is the raw percent/weight parameter (bounded
        [0, 2] by SolverAdd); `doses` are dispensed mg/ml/qt quantities (Ca
        Prills reads 0.44 as a parameter and 6659 as a dose), and
        `proportions` are the group-normalized shares, which coincide with
        the vector only for a saved recipe's own stored values and diverge
        on any searched one. Rebuilding from doses handed the next phase a
        vector orders of magnitude outside its own bounds, which
        `_search`'s `np.clip(vector, ...)` then pinned to the upper bound
        wholesale (issue #43).

        Survivors are carried across by name into the new, shrunk
        free_products() list rather than by removing an index out of the
        old vector -- that avoids any alignment bug from dropping a product
        out of the middle of the list, and reproduces what VBA's ZeroItems
        actually does: zero the dropped rows' percent cells and leave every
        surviving row untouched.
        """
        doses = result.doses
        free_before = self.formulation.free_products()
        buffer_total = self.formulation.buffer_total_product
        # Keyed off the incoming vector itself, which is the only place the
        # raw parameter values exist. Neither result field works here:
        # doses are dispensed quantities, and proportions are the
        # group-normalized shares (they happen to equal the vector for a
        # saved recipe's own stored values, which is exactly what made an
        # earlier attempt at this look correct in a round-trip test and
        # then fail on a searched vector).
        previous = {p.name: value for p, value in zip(free_before, vector)}
        # Issue #140: the searched P_Buffer_Total pseudo-product never gets
        # a `doses` entry (Formulation._dose skips it), so the generic
        # dose<=0 test below would read it as permanently settled at zero
        # and disable On_Buffers after the very first commit -- exactly
        # what VBA's ZeroItems avoids. ZeroItems' actual rule for a
        # "Total"-labeled row (confirmed fresh against Module1.bas): its
        # own value cell zeroes when nothing free is currently contributing
        # to the group (mirrors the masked-sum-is-zero fallback
        # Formulation._shapers_external already computes), but its On?
        # flag is explicitly excluded from ever being disabled through this
        # path -- ported as its own branch rather than folding into the
        # generic per-product one below. Never disabled means it's never
        # removed from free_products(), so unlike the per-product path
        # (idempotent by construction -- a dropped product simply stops
        # appearing in free_before on the next call), this branch needs its
        # own explicit "already zero" guard to stay a true no-op once the
        # group has nothing left enabled.
        dropped = [p for p in free_before
                  if p.kind != "buffer_total" and doses.get(p.name, 0.0) <= 0.0]
        zero_buffer_total = False
        if buffer_total in free_before and previous.get(buffer_total.name, 0.0) != 0.0:
            parameters = self.formulation.parameters()
            # Members dropped by this very call don't count: `result` still
            # carries their pre-drop raw dials, so counting them left
            # P_Buffer_Total at its old value whenever the last buffers went
            # in the same commit as everything else (the post-MINIMIZE call
            # is often the final one, so no later call came to zero it) --
            # issue #195, four of the five saved layers kept 0.004-0.25.
            dropped_names = {p.name for p in dropped}
            free_total = sum(
                result.raw_proportions.get(p.name, 0.0)
                for p in self.formulation.products
                if p.kind == "buffer"
                and p.name not in dropped_names
                and self.formulation.is_enabled(p, parameters)
                and not self.formulation.is_static(p, parameters))
            zero_buffer_total = free_total <= 0.0
        if not dropped and not zero_buffer_total:
            return vector
        for p in dropped:
            self.formulation.parameter_set.pin(p.enable_parameter, False)
            if p.parameter:
                self.formulation.parameter_set.pin(p.parameter, 0.0)
            self.log.write("DROP", p.name)
        if zero_buffer_total:
            self.formulation.parameter_set.pin(buffer_total.parameter, 0.0)
            self.log.write("DROP", buffer_total.name)
            # Unlike a regular dropped product (which disappears from
            # free_products() entirely, so the stale `previous` entry never
            # surfaces), buffer_total stays free -- On_Buffers is never
            # disabled -- so it still appears in the rebuilt vector below.
            # Without this, that slot would keep echoing back its pre-pin
            # value forever instead of the zero just pinned.
            previous[buffer_total.name] = 0.0
        return [previous.get(p.name, 0.0)
                for p in self.formulation.free_products()]

    def _zero_idle_buffer_total(self, vector) -> list[float]:
        """Zero P_Buffer_Total at the end of a run when no enabled, free
        buffer member is left to use it (issue #195).

        `_commit_zero_items` zeroes it when the last members drop, but
        P_Buffer_Total is never removed from free_products() (On_Buffers is
        never disabled, #140) and, once the group is empty, has no effect on
        the objective -- so the later PRE-MIN/MINIMIZE/BOUNCE searches let
        it wander, and nothing commits after BOUNCE. Three of the five
        2026-10-06 re-solved layers saved 0.08-2.0 with no buffer dosed.
        Evaluate is unchanged by it (checked), so this only keeps the saved
        parameter honest; a still-dosed group is left alone."""
        buffer_total = self.formulation.buffer_total_product
        free = self.formulation.free_products()
        if buffer_total not in free:
            return list(vector)
        slot = free.index(buffer_total)
        if vector[slot] == 0.0:
            return list(vector)
        parameters = self.formulation.parameters()
        raw = self.formulation.evaluate(list(vector)).raw_proportions
        free_total = sum(
            raw.get(p.name, 0.0)
            for p in self.formulation.products
            if p.kind == "buffer"
            and self.formulation.is_enabled(p, parameters)
            and not self.formulation.is_static(p, parameters))
        if free_total > 0.0:
            return list(vector)
        self.formulation.parameter_set.pin(buffer_total.parameter, 0.0)
        self.log.write("DROP", buffer_total.name)
        zeroed = list(vector)
        zeroed[slot] = 0.0
        return zeroed

    def _buffer_total_active(self, result: Result) -> bool:
        """Zero/nonzero dial state, separate from physical product counts."""
        return result.raw_proportions.get(
            self.formulation.buffer_total_product.name, 0.0) > 0.0

    def _minimize_step(self, vector: list[float], result: Result,
                        monitor: ConvergenceMonitor) -> bool:
        parameters = self.formulation.parameters()
        bitmask = self.formulation.bitmask(result.doses)
        buffer_active = self._buffer_total_active(result)
        changed = (bitmask != self._minimize_bitmask
                   or (self._minimize_buffer_active is not None
                       and buffer_active != self._minimize_buffer_active))
        passed = (pass_fail(result.quality, parameters.get("Quality_Ideal_Limits"))
                  and pass_fail(result.model, parameters.get("Model_Ideal_Limits")))
        accepted = changed and passed
        self._record_minimize(result, accepted, monitor)

        # A structural change that doesn't clear the pass/fail bar stops
        # the ladder: something just dropped, but the result isn't good
        # enough to build on, so it isn't worth pushing further.
        if changed and not passed:
            return False

        if accepted:
            # MinimizeStepDone's accept branch runs the full SaveThatShit
            # before touching LastBitMask/the bounce ratchet -- this step is
            # now the state a later failing step falls back to (issue #42).
            self._save_baseline(vector)
            self._minimize_bitmask = bitmask
            self._minimize_buffer_active = buffer_active
            # Bounce ratchet resets, not just tightens, on a genuinely
            # accepted step (MinimizeStepDone: LastItemCount = SmolItemCount
            # = Minimize_count; Bounce_mode = 1; Bounce_max = LastItemCount)
            # -- the ceiling snaps to exactly the count just accepted, and
            # Mode returns to 1 (ceiling) from _minimize_react's 2 (strict
            # equality).
            count = self.formulation.count_active(result.doses)
            self._bounce_last = count
            self._bounce_max = count
            self._set("Bounce_Mode", 1)
            self._set("Bounce_Max", count)
        step = self.minimize_step
        self.minimize_step += 1
        self._rescale("Minimize_W", minimize_weight(step), vector)
        monitor.reset(result, patience=PATIENCE_LADDER if accepted else None)
        return True

    def _configure(self, name: str) -> PhaseConfig:
        return PhaseConfig(
            name=name,
            # PopulationSize = ItemCount * 10, every phase alike (VBA has no
            # INITIAL-specific multiplier; the earlier 15-for-INITIAL split
            # here was a Python-only divergence, now closed).
            population=POPULATION_MULTIPLIER,
            # Gradient refinement wherever VBA's LinearSolverPass follows the
            # evolutionary pass (RunTheSolver: n = 1, 2, 5).
            polish=name in ("INITIAL", "LIMITS", "BOUNCE"),
            # Soft throughout LIMITS -- its whole escalation ladder runs with
            # sub-minimum doses penalized but kept, not zeroed, so the search
            # approaches a dispensing boundary smoothly. Hard mode only
            # switches on once LIMITS' ladder has actually settled
            # (RunTheSolver's post-SolverSolve block for n = 2), i.e. from
            # PRE-MIN onward, not from LIMITS itself.
            hard_limits=name in ("PRE-MIN", "MINIMIZE", "BOUNCE"),
            # RunTheSolver's n = 5 (BOUNCE) branch: `MutationItems =
            # MutationItems / 3`.
            mutation_items=(MUTATION_ITEMS_BOUNCE if name == "BOUNCE"
                            else MUTATION_ITEMS),
            zero_inject=ZERO_INJECT.get(name, 0.0),
        )

    def _prepare(self, name: str, vector: list[float]) -> None:
        if name == "INITIAL":
            # Nothing but nutritional quality matters yet: no minimize
            # pressure, no bounce, no dispensing limits.
            self._set("Minimize_W", 0.0)
            self._set("Bounce_W", 0.0)
            self._set("Limits_W_Max", 0.0)
            # Matching RunTheSolver's own common setup (reset every call,
            # before the n-specific branch): Limits_On_Max/Limits_On_0 off
            # everywhere except LIMITS itself. Not load-bearing on its own --
            # hard_limits mode (PRE-MIN onward) already zeroes any straddling
            # dose outright, so straddling_products() is empty there
            # regardless -- but explicit beats relying on that coincidence.
            self._set("Limits_On_Max", False)
            self._set("Limits_On_0", False)
            self._set("Discourage_On", True)
            self._set("Acid_100_W", 0.01)
            self.minimize_step = -1
            self.limits_step = 0

        elif name == "LIMITS":
            # Tighten the acid allocation too: once dispensability matters,
            # the acid split has to be real rather than nominal.
            self._set("Acid_100_W", 0.1)
            # RunTheSolver's n=2 setup (lines ~180-185 of Module1.bas):
            # Limits_On_0/Limits_On_Max both flip on before the weight seed
            # -- set first via plain _set (matching VBA's plain assignment,
            # not SetRatioLim/SetRatioMin) so they're already True by the
            # time _rescale below evaluates its before/after pair; harmless
            # either order in practice since Limits_W_Max is still 0 at that
            # instant (0 * anything is 0 regardless of the switches).
            self._set("Limits_On_Max", True)
            self._set("Limits_On_0", True)
            # The gentle opening seed (RunTheSolver's literal Limits_W_max =
            # 0.001), not the ladder formula itself -- the first real rung
            # (limits_weight(0)) is stepped by the escalation loop in
            # _search, same as LimitsStepDone's first call. A plain _set,
            # not _rescale -- confirmed 2026-09-04 against a fresh read of
            # this exact VBA line: `wsTest.Range("Limits_W_max").Value2 =
            # 0.001`, no SetRatioLim wrapper. Unlike every other weight
            # change in this file, VBA never rescales this one opening seed;
            # it relies on the same 600s InitialHold every phase already has
            # to absorb whatever jump results. An earlier version of this
            # called _rescale here -- wrong, and (confirmed by the fix
            # above landing the same day) not itself the cause of issue
            # #17's freeze, but a real divergence worth matching exactly.
            self._set("Limits_W_Max", LIMITS_SEED)
            self.limits_step = 0

        elif name == "PRE-MIN":
            # Bounce_W is NOT turned on here (RunTheSolver's n = 3 setup
            # has the Bounce_W = 1000000 line commented out) -- the Bounce
            # ceiling term (Formulation._shapers_external) stays inert
            # throughout PRE-MIN, same as it did in INITIAL/LIMITS.
            self.minimize_step = -1
            self._rescale("Minimize_W", minimize_weight(self.minimize_step), vector)
            self.minimize_step += 1

        elif name == "MINIMIZE":
            # This is where VBA's Bounce ceiling actually switches on
            # (RunTheSolver's n = 4 setup), not just BOUNCE as an earlier
            # reading of this project assumed -- a plain set, not a
            # _rescale, matching VBA (no SetRatio* call surrounds it there
            # either); the phase's own fresh initial_hold is what absorbs
            # the jump, same as VBA relies on. _bounce_max/_bounce_last and
            # Bounce_Mode/Bounce_Max are seeded from the current vector in
            # _search, where the vector is actually available (mirroring
            # where the existing _minimize_bitmask/_minimize_smol_bitmask
            # seeding already lives, for the same reason).
            self._set("Bounce_W", 1_000_000)
            self._rescale("Minimize_W", minimize_weight(self.minimize_step), vector)
            self.minimize_step += 1

        elif name == "BOUNCE":
            # Bounce pins the chosen product set and lets the proportions
            # settle. Discourage comes off so the push terms stop biasing a
            # decision already made; the unallocated-nitrogen nudge is
            # released for the same reason. Bounce_W is reaffirmed here too
            # (matching RunTheSolver's n = 5 setup, which sets it again even
            # though MINIMIZE already turned it on) -- redundant but
            # harmless, so kept for fidelity. Bounce_Mode/Bounce_Max are NOT
            # reset here (VBA doesn't either): whatever _minimize_step last
            # settled on carries forward unchanged into BOUNCE.
            self._set("Bounce_W", 1_000_000)
            self._set("Discourage_On", False)
            self._set("Unalloc_N_W", 0.0)

    def _finish(self, name: str, result: Result) -> None:
        """
        Record best-known references between phases.

        Quality_Ideal and Model_Ideal are set once, at the end of the
        unconstrained INITIAL phase: that is the best this formulation could
        do if dispensing and simplicity did not matter, and everything after
        is measured as a percentage of it. The *_Limits variants track the
        best seen once limits are on, which is the fair comparison later.
        """
        parameters_now = self.formulation.parameters()
        if name == "INITIAL":
            self._set("Quality_Ideal", result.quality)
            self._set("Model_Ideal", result.model)
        else:
            # The unconstrained INITIAL result is meant to be the best this
            # formulation can do, so later phases should never beat it. If
            # INITIAL's own patience/timeout ends it before it fully
            # converges and a later phase does better, that would leave the
            # reported percentage above 100%. Track the best seen instead:
            # the reference stays meaningful regardless.
            for key, value in (("Quality_Ideal", result.quality),
                               ("Model_Ideal", result.model)):
                best = parameters_now.get(key)
                if not isinstance(best, (int, float)) or value < best:
                    self._set(key, value)

        if name in ("LIMITS", "PRE-MIN", "MINIMIZE"):
            parameters = self.formulation.parameters()
            for key, value in (("Model_Ideal_Limits", result.model),
                               ("Quality_Ideal_Limits", result.quality)):
                best = parameters.get(key)
                if not isinstance(best, (int, float)) or value < best:
                    self._set(key, value)

    # -- search ------------------------------------------------------------

    def _search(self, vector, config: PhaseConfig,
                seed: int | None) -> tuple[list[float], str]:
        # Reset before any early return below (e.g. LIMITS' own skip a few
        # lines down) can leave a stale monitor from a previous phase
        # sitting behind for _notify("phase-end", ...) in run() to read.
        self._monitor = None
        control = self._checkpoint()
        if control is not None:
            return vector, control
        bounds = self.formulation.bounds()
        if not bounds:
            return vector, "no variables"

        # RunTheSolver's n = 2 setup checks Limits_count immediately after
        # turning on Limits_On_Max/Limits_On_0 and recalculating -- before
        # ever calling SolverSolve. If nothing is already straddling its
        # dispensing floor, LIMITS is skipped outright (SkipLinear = True):
        # Quality_Ideal_Limits/Model_Ideal_Limits are set from the
        # untouched vector and the phase ends with zero trials run, so its
        # output is bit-identical to whatever the previous phase left
        # behind. Without this, the search kept running under a live (if
        # small) LIMITS_W_Max penalty for a full patience/timeout window,
        # which both wastes that time and can drift the vector away from
        # the previous phase's point even though there was nothing to fix
        # (issue #33).
        #
        # But VBA's SkipLinear = True branch does NOT exit RunTheSolver --
        # it falls through to n=2's own unconditional post-solve cleanup,
        # `If LetsStop <> True Then ... ZeroItems (True)`, which runs
        # whether or not the skip fired. Confirmed live against Module1.bas
        # 2026-09-04: skipping that cleanup here (as the original #33 fix
        # did -- it only checked that the skip *decision* matched VBA, not
        # what else the branch touches) leaves every ingredient already
        # inactive coming out of INITIAL as a live, searchable free variable
        # all the way into PRE-MIN, instead of permanently pinned off --
        # observed as PRE-MIN's active count jumping *up* from INITIAL's
        # (e.g. 16 -> 23) rather than staying flat or dropping. Re-run
        # _commit_zero_items here too, so the skip path locks in exactly
        # what VBA's ZeroItems(True) would have (both-sides note: this
        # reopens/amends issue #33, not a fresh issue).
        if config.name == "LIMITS":
            # RunTheSolver's n=2 setup checks this -- `Min_ml<>0 Or
            # Min_ml_trace<>0 Or Min_mg<>0 Or Min_mg_trace<>0 Or Min_qt<>0`
            # -- *before* the shortfall check below, and it's a genuinely
            # different condition: no product has a floor to be short of at
            # all, vs. floors exist but nothing's under one right now. VBA's
            # `ElseIf LinearSolverPass = False Then ... Exit Sub` branch
            # takes this path with no SolverSolve call and, notably, no
            # ZeroItems(True) either -- unlike the shortfall==0 branch just
            # below, which falls through to that cleanup (issue #62).
            # Confirmed dormant with every recipe in data/ today (all five
            # settings default nonzero -- 0.4/0.01/50/0.01/0.25 -- and no
            # override layer touches any of them), kept as a real branch so
            # a future recipe that does zero them all out gets VBA's actual
            # behavior instead of silently taking the shortfall==0 path
            # below (which would incorrectly run _commit_zero_items).
            if not self.formulation.limits_thresholds_configured():
                self.log.write("SKIP", "NO LIMITS")
                self._save_baseline(vector)
                return vector, "no limits configured"
            result = self.formulation.evaluate(vector)
            if self.formulation.limits_shortfall_count(result.doses) == 0:
                self.log.write("SKIP", "NO CHANGE")
                vector = self._commit_zero_items(vector, result)
                # VBA's skip branch sets Quality/Model_Ideal_Limits and then
                # calls the full SaveThatShit (issue #42). Saved after the
                # commit rather than before it, unlike VBA's own ordering
                # (its ZeroItems runs later, in the post-solve n=2 block):
                # the pins _commit_zero_items sets are not undone by a
                # restore, so a pre-commit snapshot could only differ by
                # carrying stale percents for products that are already
                # pinned off and no longer in free_products() anyway.
                self._save_baseline(vector)
                return vector, "no limits shortfall"

        # LIMITS/MINIMIZE don't stop the first time the monitor settles --
        # they check the real stopping condition and, if it isn't met yet,
        # step the ladder and keep searching in the same continuous search
        # run (SolverSolve is likewise one continuous call per phase; the
        # escalation happens inside its own loop, not by restarting the
        # search).
        escalator = {"LIMITS": self._limits_step,
                     "MINIMIZE": self._minimize_step}.get(config.name)
        # The phase's true starting point, evaluated once before any search
        # generation runs -- reused below both for MINIMIZE's own bitmask/
        # bounce seeding and, for every phase, to seed the monitor's
        # baseline (RunTheSolver's own FullStartModelAbs/FullLastModelAbs/
        # FullLastScoreAbs, captured right after the phase's weight changes
        # settle and before WriteToLogsStart/InitialHold -- see
        # ConvergenceMonitor.seed's docstring).
        seed_result = self.formulation.evaluate(vector)
        # RunTheSolver line 372, `wsTest.Range("Bounce_max").Value2 =
        # wsTest.Range("Minimize_count").Value2` -- sits *after* the n-branch
        # and so runs at every phase's setup, not just MINIMIZE's (issue
        # #44). Without it BOUNCE inherits whatever _minimize_react's ratchet
        # last drove Bounce_Max down to, and since the Bounce ceiling costs
        # ~2000 in score for a single product over the cap, that silently
        # undoes issue #42's revert: MINIMIZE hands back a restored 15-product
        # vector and BOUNCE immediately crushes it to the ratchet's 14.
        # Re-seeded from the vector this phase is actually starting from,
        # which post-revert is the restored one.
        self._set("Bounce_Max", self.formulation.count_active(seed_result.doses))
        if config.name == "MINIMIZE":
            seed_bitmask = self.formulation.bitmask(seed_result.doses)
            self._minimize_bitmask = seed_bitmask
            self._minimize_smol_bitmask = seed_bitmask
            self._minimize_buffer_active = self._buffer_total_active(seed_result)
            self._minimize_smol_buffer_active = self._minimize_buffer_active
            # Bounce ratchet's own seed (RunTheSolver's n = 4 setup:
            # LastItemCount = SmolItemCount = Minimize_count; Bounce_mode
            # stays at whatever RunTheSolver's very start set -- 1 -- and
            # Bounce_max is set here too). See Formulation._shapers_external's
            # Bounce comment and __init__'s _bounce_max/_bounce_last comment.
            seed_count = self.formulation.count_active(seed_result.doses)
            self._bounce_last = seed_count
            self._bounce_max = seed_count
            self._set("Bounce_Mode", 1)
            self._set("Bounce_Max", seed_count)

        monitor = ConvergenceMonitor(
            config.name, self.formulation,
            hold=INITIAL_HOLD_EVALUATIONS,
            patience=PHASE_PATIENCE.get(config.name, PATIENCE_EVALUATIONS),
            log=self.log, clock_source=self._active_now,
            work_source=self._work_now,
        )
        monitor.seed(seed_result)
        self._monitor = monitor
        # No caller-supplied deadline: a phase (and each LIMITS/MINIMIZE
        # ladder step within it) ends only when the monitor's own patience/
        # hold/step-timeout mechanisms say it is done -- matching VBA, where
        # SolverOptions MaxTime is set in hours and never actually the thing
        # that ends a normal run (see the module docstring). The rare
        # fallback below covers only the loop exhausting MAX_GENERATIONS
        # without the monitor ever calling a stop.
        reason = "converged"

        # eligible: which free products the injection operator may target.
        # Base water is excluded -- the three sources are group-normalized
        # by their own sum (Formulation._proportions), so zeroing one is a
        # blend change, not an ingredient drop, and zeroing the last enabled
        # one is degenerate.
        free_products = self.formulation.free_products()
        eligible = np.array([not p.is_water for p in free_products])

        rng = np.random.default_rng(seed)
        x0 = np.clip(vector, [b[0] for b in bounds], [b[1] for b in bounds])
        cr_center = mutation_rate(len(bounds), config.mutation_items)

        # LIMITS gets the threshold-snap injection (_ThresholdSnapInjection)
        # instead of the plain zero-only _ZeroInjection every other phase
        # uses -- LIMITS' own escalation criterion (limits_shortfall_count)
        # is specifically about products straddling their dispensing floor,
        # so its injection targets exactly that set and snaps each to
        # either 0 or its floor, matching how the Excel solver's own runs
        # usually resolve a LIMITS shortfall (the user's request, 2026-09-02).
        if config.name == "LIMITS":
            injection = _ThresholdSnapInjection(
                self, free_products, eligible, config.zero_inject)
        else:
            injection = _ZeroInjection(eligible, config.zero_inject)

        # target-to-best/1/bin in place of scipy's best1bin -- see the
        # module docstring's SEARCH ENGINE section for why: best1bin builds
        # every trial from the single best member, which is the mechanism
        # that collapses population diversity once a phase settles.
        variant = Variant(
            selection="target-to-best", n_diffs=1, crossover="bin",
            F=DITHER_F[0], CR=cr_center, control=NoParameterControl,
            repair=injection,
        )
        problem = (_BatchObjectiveProblem(self, bounds) if USE_BATCH_OBJECTIVE
                  else _ObjectiveProblem(self, bounds))
        algorithm = DE(
            pop_size=config.population * len(bounds),
            sampling=_seed_population(
                np.asarray(x0, dtype=float), bounds,
                config.population * len(bounds), eligible, rng),
            variant=variant, seed=seed,
        )
        algorithm.setup(problem, termination=NoTermination(), verbose=False)
        # The first generation is evaluated under all phase-entry pins.
        self._population_dirty = False

        for _generation in range(MAX_GENERATIONS):
            control = self._checkpoint()
            if control is not None:
                reason = control
                break

            self._refresh_population_fitness(algorithm, problem)
            _dither(variant, rng, DITHER_F, cr_center, DITHER_CR_SPREAD)
            infills = algorithm.ask()
            algorithm.evaluator.eval(problem, infills)
            algorithm.tell(infills=infills)

            # algorithm.opt[0] is pymoo's per-generation best individual --
            # DE._advance replaces a population slot only if an offspring
            # beats it (ImprovementReplacement), so this is monotonically
            # non-increasing while the objective is unchanged, the direct
            # analogue of scipy's callback xk. Weight changes refresh both
            # parent fitness and the best before replacement (#53).
            xk = list(algorithm.opt[0].get("X"))
            # breakdown=True so the streamed tick carries the itemized
            # terms (issue #189): the Score panel's % columns then divide a
            # term by totals from the same result. ~6.8 ms either way, and
            # the GUI mailbox throttles what is displayed.
            result = self.formulation.evaluate(xk, breakdown=True)
            if config.name == "MINIMIZE":
                outcome = self._minimize_react(xk, result, monitor)
                if outcome == "loop":
                    reason = "loop"
                    break
                if outcome == "reacted":
                    continue
            monitor.observe(result)
            self._notify("generation", config.name, _generation, result, monitor)

            done, why = monitor.finished()
            # NEXT STEP (request_next_step): an explicit human request to
            # conclude the current rung right now, meaningful only where
            # there is a ladder to advance (escalator is not None) --
            # consumed here whether or not it actually fires below, so a
            # stray press during INITIAL/PRE-MIN/BOUNCE is silently dropped
            # rather than lingering to affect a later phase.
            next_step = escalator is not None and self._next_step_requested
            self._next_step_requested = False
            if done and not next_step:
                # LimitsStepDone/MinimizeStepDone are no-ops in VBA when
                # called via the patience clock (no Override) if the model
                # hasn't moved at all -- not even insignificantly -- since
                # the last reset. Without this, a step can complete (and the
                # ladder escalate) against a search that never actually
                # produced a different point, which is not "no change", it's
                # "nothing has been tried yet". Step timeout is exempt,
                # matching Override:=True bypassing the same check in VBA --
                # and so is an explicit NEXT STEP request, for the same
                # reason: both are told to move on, not detecting it.
                if (escalator is not None and why == "no change"
                        and not monitor.full_changed):
                    continue
            if done or next_step:
                if not done:
                    why = "next step"
                if escalator is not None and escalator(xk, result, monitor):
                    continue
                reason = why
                break

        # A reaction can change weights on the last generation or just
        # before a loop/control exit, with no next ask() to refresh them.
        self._refresh_population_fitness(algorithm, problem)
        best = list(algorithm.opt[0].get("X"))

        # LIMITS' own product-drop commit (issue #13): VBA locks a
        # product off (ZeroItems(True)) right after LIMITS' evolutionary
        # SolverSolve, before its own LinearSolverPass/polish sub-call
        # runs -- so that pass can't wiggle a dropped product back
        # nonzero. bounds is rebuilt to match the shrunk free_products()
        # list so the polish call below stays aligned with `best`.
        # A stopped search must not pin products off (same guard as the
        # post-polish commit below).
        if config.name == "LIMITS" and reason != "stopped":
            best = self._commit_zero_items(
                best, self.formulation.evaluate(best))
            bounds = self.formulation.bounds()

        # Then a local refinement, matching Engine:=1 (GRG nonlinear).
        # Stop and NEXT PHASE both skip any *new* polish. A request arriving
        # during a polish is handled by its callback below, which returns the
        # latest candidate rather than making the Console wait for all 500
        # L-BFGS-B iterations.
        if config.polish and reason not in ("stopped", "next phase"):
            control = self._checkpoint()
            if control is not None:
                return list(best), control
            polish_reason: str | None = None
            polish_best = list(best)

            def control_callback(intermediate_result) -> None:
                nonlocal polish_reason, polish_best
                polish_best = list(intermediate_result.x)
                control = self._checkpoint()
                if control is not None:
                    polish_reason = control
                    raise StopIteration

            refined = scipy_minimize(
                self.objective, best, bounds=bounds, method="L-BFGS-B",
                callback=control_callback,
                options={"maxiter": 500, "ftol": 1e-12})
            # LIMITS may have committed products and changed dimensions
            # since DE's last evaluation. Compare in the current space.
            if refined.fun < self.objective(best):
                best = list(refined.x)
            if polish_reason is not None:
                # scipy catches StopIteration and returns its last callback
                # point. Compare it explicitly in case a solver version
                # returns an older `refined.x` after interruption.
                if self.objective(polish_best) < self.objective(best):
                    best = polish_best
                reason = polish_reason

            # VBA re-runs ZeroItems(True) again after LIMITS' own
            # LinearSolverPass SolverSolve too (Module1.bas, same n=2
            # post-solve block) -- catches anything the polish step
            # itself drove to zero.
            if config.name == "LIMITS" and reason != "stopped":
                best = self._commit_zero_items(
                    best, self.formulation.evaluate(best))

        return list(best), reason


def solve(formulation: Formulation, seed: int | None = None,
          echo: bool = False,
          vector: list[float] | None = None,
          phases=PHASES,
          name: str | None = None) -> tuple[Result, SolveLog]:
    """Run the given phases (default: every phase) and return the final
    result with its log. Pass e.g. `phases=("INITIAL",)` for an
    INITIAL-only solve. `name`, if given, is Driver's log-only SHEET:
    label (issue #61) -- e.g. the recipe/override-chain name, for a caller
    that has one."""
    driver = Driver(formulation, SolveLog(echo=echo), name=name)
    return driver.run(phases=phases, seed=seed, vector=vector), driver.log
