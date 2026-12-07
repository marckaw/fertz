"""
The error kernels.

The workbook has roughly 400 error cells, but they are instances of six
shapes repeated across nutrients and ratio blocks. Every one is built on
squared natural logs, so error is scale-free: being 2x over a target costs
the same as being half of it, whatever the units. That property is why the
same weight can sit on a boron term and a nitrogen term.

The finite barrier carried over from the sheet is preserved deliberately:

  * A zero actual against a nonzero floor returns BIG (1e6), not infinity.
    The sheet uses it as a soft barrier -- huge but finite, so a search can
    still climb out of a region where a nutrient has gone to zero.

An absent ceiling is None and imposes no upper penalty. An explicit zero
uses a positive trace floor (default 0.001) to keep logarithms finite.
"""

from __future__ import annotations

import math

BIG = 1_000_000.0
NOMINAL_FLOOR = 0.001


def ln(x: float) -> float:
    return math.log(x)


def _sq_ln(a: float, b: float) -> float:
    """(ln(a/b))^2, the sheet's basic distance measure."""
    return ln(a / b) ** 2


def target_error(actual: float, target: float, weight: float) -> float:
    """
    Distance from a single target, unnormalized.

    Sheet shape: IFERROR(w * LN(target/actual)^2, 0)   -- e.g. H76 (N ppm),
    H121 (N:P2O5). The IFERROR swallows actual=0, so this returns 0 there
    rather than BIG. That asymmetry is intentional in the original.
    """
    if not weight:
        return 0.0
    try:
        return weight * _sq_ln(target, actual)
    except (ValueError, ZeroDivisionError):
        return 0.0


def ideal_error(actual: float, ideal: float, minimum: float, maximum: float,
                weight: float) -> float:
    """
    Distance from an ideal, normalized by the width of the acceptable band.

    Sheet shape: w * (LN(ideal/actual) / LN(hi/lo))^2, with LN(ideal) as the
    divisor when hi == lo (a degenerate band). Used by every "Ideal" row in
    the ratio blocks -- T79, T87, T95, T103, T112, V127, V130, V135, V138.

    Dividing by the band width is what lets a tight ratio (Fe:Mn, 2 to 4) and
    a loose one (K:Na, 4 to 1000) share a weight scale.
    """
    if not weight:
        return 0.0
    if actual == 0 or ideal <= 0:
        return weight * BIG
    if maximum == minimum:
        divisor = ln(ideal)
    elif minimum <= 0 or maximum <= 0:
        # HCO3's minimum is 0: no defined band width, so the same soft
        # barrier the batch twin uses rather than a ZeroDivisionError.
        return weight * BIG
    else:
        divisor = ln(maximum / minimum)
    if divisor == 0:
        return weight * BIG
    return weight * (ln(ideal / actual) / divisor) ** 2


def range_error(actual: float, minimum: float, maximum: float | None,
                weight: float, floor: float = NOMINAL_FLOOR) -> float:
    """
    Penalty for leaving a [lo, hi] band; zero inside it.

    Sheet shape: the V-column formula repeated ~30 times. Takes the worse of
    the two one-sided violations rather than summing them, so a value can
    only be punished for one side at a time.
    """
    if not weight:
        return 0.0

    if actual == 0:
        return weight * (BIG if actual < minimum else 0.0)

    under = 0.0 if actual > minimum else _sq_ln(minimum, actual)

    if maximum is None or maximum > actual:
        over = 0.0
    elif maximum == 0:
        over = 0.0 if actual < floor else _sq_ln(floor, actual)
    else:
        over = _sq_ln(maximum, actual)

    return weight * max(under, over)


def cap_error(actual: float, cap: float | None, weight: float,
              floor: float = NOMINAL_FLOOR) -> float:
    """
    One-sided ceiling penalty -- the toxicity row (AU97:BP97).

    None imposes no cap; an explicit zero uses the trace floor.
    """
    if not weight or cap is None:
        return 0.0
    if cap == 0:
        if actual == 0 or actual < floor:
            return 0.0
        return weight * _sq_ln(floor, actual)
    return weight * (_sq_ln(cap, actual) if actual > cap else 0.0)


def normalized_cap_error(actual: float, floor: float, ceiling: float | None,
                         weight: float, trace_floor: float = NOMINAL_FLOOR,
                         baseline_floor: float | None = None) -> float:
    """
    Ceiling penalty normalized by band width -- the BC90:BP90 "nudge" row.

    Same idea as ideal_error but one-sided: only fires when actual exceeds
    the floor, and scales by ln(ceiling/floor) so nutrients with wide
    tolerances nudge more gently than tight ones. With no ceiling there is
    no band width: retain the economy pressure as an unnormalized log error.

    `baseline_floor` (issue #219) is the unscaled minimum of a `clamp_scaled`
    nutrient. Its live floor rises with N toward the ceiling, so ln(ceiling /
    floor) shrinks to 0 and an over-ceiling total spikes. When 0 <
    baseline_floor < ceiling, actual > ceiling and the live width is the
    smaller one, the excess is measured with the wider baseline width w =
    ln(ceiling / baseline_floor): weight * (1 + ln(actual / ceiling) / w)^2.
    That equals the old value when w is the live width and weight at the
    ceiling, so it is continuous. In-band values (actual <= ceiling) and every
    N <= 100 value (live width the wider) are unchanged.
    """
    if not weight:
        return 0.0
    if floor == 0:
        if actual == 0 or actual < trace_floor:
            return 0.0
        return weight * _sq_ln(trace_floor, actual)
    if actual <= floor:
        return 0.0
    if (baseline_floor is not None and ceiling is not None
            and 0 < baseline_floor < ceiling and actual > ceiling):
        live = ln(ceiling / floor) if ceiling > floor else 0.0
        base = ln(ceiling / baseline_floor)
        if live < base:
            return weight * (1.0 + ln(actual / ceiling) / base) ** 2
    divisor = (1.0 if ceiling is None else
               ln(floor) if ceiling == floor else ln(ceiling / floor))
    if divisor == 0:
        return weight * BIG
    return weight * (ln(floor / actual) / divisor) ** 2


def band_error(low_total: float, high_total: float, minimum: float,
               maximum: float | None, weight: float,
               floor: float = NOMINAL_FLOOR) -> float:
    """
    The two-sided nutrient band (AU86:BP86), which is the bulk of Quality.

    Distinct from range_error in that it compares against two *different*
    aggregations of the same nutrient: the low-water total against the
    minimum, and the high-water total against the maximum. That is what
    makes a formulation safe across the whole hardness range of the base
    water rather than only at its average.
    """
    if not weight:
        return 0.0

    if low_total == 0:
        under = BIG if low_total < minimum else 0.0
    else:
        under = 0.0 if low_total >= minimum else _sq_ln(minimum, low_total)

    if maximum is None or maximum > high_total:
        over = 0.0
    elif maximum == 0:
        over = (0.0 if high_total < floor
                else _sq_ln(floor, high_total))
    else:
        over = _sq_ln(maximum, high_total)

    return weight * max(under, over)


def count_zeros(value: float) -> int:
    """
    Leading zeros after the decimal point.

    Ported from CountZeros in Module1. The solver uses it to decide how many
    significant figures a trial value is worth carrying, which is how the
    original avoids chasing noise in the low-order digits.
    """
    if value == 0:
        return 0
    return int(-math.log10(abs(value)))
