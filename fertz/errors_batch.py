"""
Batched (numpy array) siblings of errors.py's six error kernels.

Each function here does the identical math as its scalar counterpart in
errors.py -- same shape, same finite BIG barrier on a
zero actual against a nonzero floor and trace-floor substitution for an
explicit zero ceiling. Missing ceilings are None (or NaN in numeric arrays).
It takes and returns numpy arrays (one entry per individual in a population)
instead of scalars. See errors.py for the
derivation of each shape and the sheet-cell citations; this module exists
purely to make that math correct under array broadcasting, which the scalar
control flow does not survive unchanged:

  * `math.log`'s domain guards (an `if`/`try-except` per scalar call) become
    "substitute a safe placeholder value before the log, then np.where the
    real result back in" -- computing on raw invalid inputs and zeroing
    afterwards is NOT equivalent, because 0 * inf/nan is nan, not 0.
  * Python's builtin `max(a, b)` on two arrays does not compare elementwise
    (it compares the arrays themselves) -- every occurrence becomes
    `np.maximum(a, b)`.

Every argument may be a scalar or an (N,) array; numpy broadcasting makes a
population-invariant argument (e.g. a weight that isn't derived from
per-individual totals) work for free.
"""

from __future__ import annotations

import functools

import numpy as np

from .errors import BIG, NOMINAL_FLOOR

__all__ = [
    "target_error", "ideal_error", "range_error", "cap_error",
    "normalized_cap_error", "band_error",
]


def _quiet(fn):
    """
    Every function below deliberately computes a log/divide on a
    placeholder value (1.0) in lanes its own np.where masks back out --
    that's what makes the "sanitize inputs, then select" pattern safe (see
    the module docstring). The lanes numpy warns about are exactly the ones
    already guarded, so the warning is noise, not a signal; silence it
    rather than suppress it per-expression.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with np.errstate(divide="ignore", invalid="ignore"):
            return fn(*args, **kwargs)
    return wrapper


@_quiet
def target_error(actual, target, weight):
    """Batched errors.target_error."""
    actual = np.asarray(actual, dtype=float)
    target = np.asarray(target, dtype=float)
    weight = np.asarray(weight, dtype=float)

    ratio = np.where(actual != 0, target / actual, 0.0)
    valid = (weight != 0) & (actual != 0) & (ratio > 0)
    safe_ratio = np.where(valid, ratio, 1.0)
    value = weight * np.log(safe_ratio) ** 2
    return np.where(valid, value, 0.0)


@_quiet
def ideal_error(actual, ideal, minimum, maximum, weight):
    """
    Batched errors.ideal_error.

    Malformed input (e.g. `ideal <= 0`, or a non-degenerate band whose
    minimum is <= 0, as HCO3's is) degrades to the same BIG soft barrier the
    `actual == 0` case uses, in both this and the scalar version, rather
    than raising or leaking inf/nan -- one bad row must not corrupt the
    whole population's objective.
    """
    actual = np.asarray(actual, dtype=float)
    ideal = np.asarray(ideal, dtype=float)
    minimum = np.asarray(minimum, dtype=float)
    maximum = np.asarray(maximum, dtype=float)
    weight = np.asarray(weight, dtype=float)

    zero_actual = actual == 0
    invalid_ideal = (~zero_actual) & (ideal <= 0)
    safe_actual = np.where(zero_actual, 1.0, actual)
    degenerate = maximum == minimum
    safe_ideal_for_degenerate = np.where(degenerate & (ideal > 0), ideal, 1.0)
    safe_ratio_for_band = np.where(
        (~degenerate) & (minimum > 0) & (maximum > 0), maximum / minimum, 1.0)
    divisor = np.where(degenerate, np.log(safe_ideal_for_degenerate),
                       np.log(safe_ratio_for_band))
    # divisor == 0 means either an out-of-domain minimum/maximum/ideal fell
    # back to its safe placeholder above (log(1) == 0), or a genuine but
    # degenerate real value (e.g. ideal == 1.0 exactly under a degenerate
    # band) that would divide-by-zero in the scalar version too -- both
    # cases are the same "undefined ratio" signal, so both fall back to the
    # BIG soft barrier rather than computing 0/0.
    invalid_divisor = divisor == 0

    safe_ideal_ratio = np.where(ideal > 0, ideal / safe_actual, 1.0)
    safe_divisor = np.where(invalid_divisor, 1.0, divisor)
    value = weight * (np.log(safe_ideal_ratio) / safe_divisor) ** 2
    result = np.where(zero_actual | invalid_ideal | invalid_divisor,
                      weight * BIG, value)
    return np.where(weight != 0, result, 0.0)


@_quiet
def range_error(actual, minimum, maximum, weight, floor=NOMINAL_FLOOR):
    """Batched errors.range_error."""
    actual = np.asarray(actual, dtype=float)
    minimum = np.asarray(minimum, dtype=float)
    maximum = np.asarray(maximum, dtype=float)
    weight = np.asarray(weight, dtype=float)

    zero_actual = actual == 0
    safe_actual = np.where(actual > 0, actual, 1.0)

    under_needed = (~zero_actual) & (actual <= minimum)
    safe_minimum = np.where(under_needed & (minimum > 0), minimum, 1.0)
    under = np.where(under_needed, np.log(safe_minimum / safe_actual) ** 2, 0.0)

    over_generic = ((~zero_actual) & (~np.isnan(maximum))
                    & (maximum != 0) & (maximum <= actual))
    safe_maximum = np.where(over_generic & (maximum > 0), maximum, 1.0)
    over_generic_value = np.log(safe_maximum / safe_actual) ** 2

    over_zero_cap = (~zero_actual) & (maximum == 0) & (actual >= floor)
    over_zero_cap_value = np.log(floor / safe_actual) ** 2

    over = np.where(over_generic, over_generic_value,
                    np.where(over_zero_cap, over_zero_cap_value, 0.0))

    value = weight * np.maximum(under, over)
    zero_actual_value = weight * np.where(actual < minimum, BIG, 0.0)
    result = np.where(zero_actual, zero_actual_value, value)
    return np.where(weight != 0, result, 0.0)


@_quiet
def cap_error(actual, cap, weight, floor=NOMINAL_FLOOR):
    """Batched errors.cap_error."""
    actual = np.asarray(actual, dtype=float)
    cap = np.asarray(cap, dtype=float)
    weight = np.asarray(weight, dtype=float)

    safe_actual = np.where(actual > 0, actual, 1.0)

    zero_cap_nominal = (cap == 0) & (actual != 0) & (actual >= floor)
    zero_cap_value = np.log(floor / safe_actual) ** 2

    generic = (~np.isnan(cap)) & (cap != 0) & (actual > cap)
    safe_cap = np.where(generic & (cap > 0), cap, 1.0)
    generic_value = np.log(safe_cap / safe_actual) ** 2

    value = np.where(cap == 0,
                     np.where(zero_cap_nominal, zero_cap_value, 0.0),
                     np.where(generic, generic_value, 0.0))
    return np.where(weight != 0, weight * value, 0.0)


@_quiet
def normalized_cap_error(actual, floor, ceiling, weight, trace_floor=NOMINAL_FLOOR,
                         baseline_floor=None):
    """
    Batched errors.normalized_cap_error.

    Same malformed-domain caveat as ideal_error above: the scalar `else`
    branch's `ln(ceiling/floor)` has no guard against `ceiling <= 0` (with
    `floor` genuinely nonzero, i.e. not the `floor == 0` fallback path
    above it) -- real data never hits it while the weight is live, but a
    synthetic/degenerate combination degrades here to the same BIG soft
    barrier rather than crashing or leaking inf/nan.

    `baseline_floor` (issue #219) is None or an array (NaN or <= 0 means no
    baseline); the rule is errors.normalized_cap_error's over-ceiling branch.
    """
    actual = np.asarray(actual, dtype=float)
    floor = np.asarray(floor, dtype=float)
    ceiling = np.asarray(ceiling, dtype=float)
    weight = np.asarray(weight, dtype=float)

    safe_actual = np.where(actual > 0, actual, 1.0)

    zero_floor_nominal = (floor == 0) & (actual != 0) & (actual >= trace_floor)
    zero_floor_value = np.log(trace_floor / safe_actual) ** 2

    generic = (floor != 0) & (actual > floor)
    degenerate = ceiling == floor
    safe_floor_log_arg = np.where(generic & degenerate & (floor > 0), floor, 1.0)
    safe_band_ratio = np.where(
        generic & (~degenerate) & (floor > 0) & (ceiling > 0),
        ceiling / floor, 1.0)
    divisor = np.where(degenerate, np.log(safe_floor_log_arg),
                       np.log(safe_band_ratio))
    # No upper band width: retain unnormalized economy pressure.
    divisor = np.where(np.isnan(ceiling), 1.0, divisor)
    # Same "divisor == 0 is always an undefined ratio" reasoning as
    # ideal_error above -- covers both an out-of-domain ceiling/floor that
    # fell back to its placeholder, and a genuine degenerate value (floor
    # == ceiling == 1.0 exactly) that would divide-by-zero in scalar too.
    invalid_divisor = generic & (divisor == 0)
    safe_floor_over_actual = np.where(generic & (floor > 0), floor / safe_actual, 1.0)
    safe_divisor = np.where(invalid_divisor, 1.0, divisor)
    generic_value = (np.log(safe_floor_over_actual) / safe_divisor) ** 2
    generic_value = np.where(invalid_divisor, BIG, generic_value)

    value = np.where(floor == 0,
                     np.where(zero_floor_nominal, zero_floor_value, 0.0),
                     np.where(generic, generic_value, 0.0))

    if baseline_floor is not None:
        baseline = np.asarray(baseline_floor, dtype=float)
        # Scalar rule: 0 < baseline < ceiling, actual > ceiling, live width
        # (0 when ceiling <= floor) smaller than ln(ceiling / baseline).
        valid_base = (baseline > 0) & (ceiling > baseline)
        safe_ceiling = np.where(valid_base, ceiling, 1.0)
        safe_baseline = np.where(valid_base, baseline, 0.5)
        base = np.log(safe_ceiling / safe_baseline)
        live = np.where((floor > 0) & (ceiling > floor),
                        np.log(np.where((floor > 0) & (ceiling > floor),
                                        ceiling / np.where(floor > 0, floor, 1.0),
                                        1.0)),
                        0.0)
        over = (valid_base & (floor != 0) & (actual > floor) & (actual > ceiling)
                & (live < base))
        safe_over_ratio = np.where(over, actual / safe_ceiling, 1.0)
        over_value = (1.0 + np.log(safe_over_ratio) / np.where(over, base, 1.0)) ** 2
        value = np.where(over, over_value, value)
    return np.where(weight != 0, weight * value, 0.0)


@_quiet
def band_error(low_total, high_total, minimum, maximum, weight, floor=NOMINAL_FLOOR):
    """Batched errors.band_error."""
    low_total = np.asarray(low_total, dtype=float)
    high_total = np.asarray(high_total, dtype=float)
    minimum = np.asarray(minimum, dtype=float)
    maximum = np.asarray(maximum, dtype=float)
    weight = np.asarray(weight, dtype=float)

    zero_low = low_total == 0
    safe_low = np.where(low_total > 0, low_total, 1.0)
    safe_high = np.where(high_total > 0, high_total, 1.0)

    under_needed = (~zero_low) & (low_total < minimum)
    safe_minimum = np.where(under_needed & (minimum > 0), minimum, 1.0)
    under = np.where(under_needed, np.log(safe_minimum / safe_low) ** 2, 0.0)

    over_generic = ((~np.isnan(maximum)) & (maximum != 0)
                    & (maximum <= high_total) & (high_total > 0))
    safe_maximum = np.where(over_generic & (maximum > 0), maximum, 1.0)
    over_generic_value = np.log(safe_maximum / safe_high) ** 2

    over_zero_cap = (maximum == 0) & (high_total >= floor)
    over_zero_cap_value = np.log(floor / safe_high) ** 2

    over = np.where(maximum > high_total, 0.0,
                    np.where(over_generic, over_generic_value,
                            np.where(over_zero_cap, over_zero_cap_value, 0.0)))

    # A zero low total still gets the ceiling check (scalar parity): its
    # floor term is the BIG barrier (or 0 if the minimum is not positive),
    # and the high-water ceiling term competes with it.
    under = np.where(zero_low, np.where(low_total < minimum, BIG, 0.0), under)
    result = weight * np.maximum(under, over)
    return np.where(weight != 0, result, 0.0)
