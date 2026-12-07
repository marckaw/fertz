"""
Structured expressions -- the replacement for stored Excel formula strings.

The workbook kept live formulas in three places: the rate column, the
derived minimum parameters, and the conditional weights. Earlier versions of
this port stored those as Excel text and evaluated them with eval(), which
meant carrying cell references and Excel function names into Python for no
benefit.

They are all the same small shape once you look at them:

    an aggregate (max, min or sum) over one or more terms
    each term a product of factors
    each factor a named parameter, a running nutrient total, or a constant

So they are stored as data and evaluated by dispatch. No eval, no cell
references, no Excel function names. A rate that reads

    Excel:  =MAX(Cu_Min_Norm, Mn_Total*CuMn_Ideal_Ratio, Fe_Total/FeCu_Ideal_Ratio)

becomes

    {"aggregate": "max", "terms": [
        {"factors": [{"parameter": "Cu_Min_Norm"}]},
        {"factors": [{"total": "Mn"}, {"parameter": "CuMn_Ideal_Ratio"}]},
        {"factors": [{"total": "Fe"},
                     {"parameter": "FeCu_Ideal_Ratio", "invert": true}]}]}

which is readable, diffable, and safe to load from disk.
"""

from __future__ import annotations

import functools
import re

import numpy as np

AGGREGATES = {"max": max, "min": min, "sum": sum}
AGGREGATES_BATCH = {
    "max": lambda values: functools.reduce(np.maximum, values),
    "min": lambda values: functools.reduce(np.minimum, values),
    "sum": lambda values: functools.reduce(np.add, values),
}


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def evaluate(expression: dict, parameters: dict, totals: dict) -> float:
    """
    Resolve a structured expression.

    `parameters` supplies named scalars, `totals` the running per-nutrient
    ppm. A factor referencing something absent resolves to zero rather than
    raising, matching Excel's treatment of an empty cell -- a missing
    nutrient contributes nothing rather than poisoning the whole rate.
    """
    values = [_term(term, parameters, totals) for term in expression["terms"]]
    if not values:
        return 0.0
    aggregate = expression.get("aggregate")
    return AGGREGATES[aggregate](values) if aggregate else values[0]


def _term(term: dict, parameters: dict, totals: dict) -> float:
    result = 1.0
    for factor in term["factors"]:
        value = _factor(factor, parameters, totals)
        if factor.get("invert"):
            # Division by zero means the ratio is undefined, which in the
            # ratio chain means "this link imposes no floor" -- not an error.
            result = result / value if value else 0.0
        else:
            result *= value
    return result


def _factor(factor: dict, parameters: dict, totals: dict) -> float:
    if "constant" in factor:
        return float(factor["constant"])
    if "total" in factor:
        return float(totals.get(factor["total"], 0.0))
    value = parameters.get(factor["parameter"], 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def conditional_weight(rule: dict, parameters: dict, totals: dict,
                       aggregates: dict) -> float:
    """
    Resolve a switching weight.

    Excel shape:  =IF(<observed> <= <threshold>, <satisfied>, <violated>)

    The min weights (`<Nutrient>_Min_W`) switch on once the observed total
    is *above* its normalized floor (`observed <= threshold` gives the
    "satisfied" value, usually 0). They weight the min nudge
    (errors.normalized_cap_error), which only penalises actual above the
    floor -- economy pressure against overshoot, not a push up toward the
    floor. Below the floor the band term does that work.

    The observed value differs by nutrient, and the difference is deliberate:

      * micronutrients test the average total, because they come entirely
        from what is dosed and the average is the whole story;
      * macronutrients test the low-water aggregate, because the base water
        supplies part of them and the soft end of the supply is the case
        that can actually fall short.

    Note also that "satisfied" is not always zero. Chloride and sodium carry
    a small weight even when their floor is met (0.001 and 0.0001), which
    keeps a mild downward pressure on two nutrients that have no upper
    benefit -- they are tolerated, not wanted.
    """
    observed = _observed(rule, totals, aggregates)
    threshold = parameters.get(rule["threshold"], 0.0)
    if not isinstance(threshold, (int, float)):
        threshold = 0.0
    return float(rule["satisfied"] if observed <= threshold
                 else rule["violated"])


def _observed(rule: dict, totals: dict, aggregates: dict) -> float:
    source = rule.get("observed_from", "total")
    nutrient = rule["nutrient"]
    if source == "low":
        return aggregates.get("low", totals).get(nutrient, 0.0)
    if source == "high":
        return aggregates.get("high", totals).get(nutrient, 0.0)
    return totals.get(nutrient, 0.0)


# --------------------------------------------------------------------------
# Batched evaluation -- one call across a whole population instead of one
# call per individual. See docs/issues/21-evaluate-vectorization-candidate.md
# and CLAUDE.md's issue #21 entry. Same tree-walk, same dispatch on the same
# node shapes as the scalar functions above -- the only change is that a
# leaf value is now an (N,) numpy array (or, for a population-invariant
# entry like a pinned weight, a plain float that broadcasts against it for
# free) instead of a single float. Called once per Formulation.evaluate_batch
# call, not once per individual, so this walks the graph exactly as many
# times as the scalar path does per evaluate() call -- the population size
# only shows up inside each leaf's array width.
# --------------------------------------------------------------------------


def evaluate_batch(expression: dict, parameters: dict, totals: dict):
    """Batched sibling of evaluate(). Returns an (N,) array (or a plain
    float if every leaf reached happened to be population-invariant)."""
    values = [_term_batch(term, parameters, totals)
              for term in expression["terms"]]
    if not values:
        return 0.0
    aggregate = expression.get("aggregate")
    return AGGREGATES_BATCH[aggregate](values) if aggregate else values[0]


def _term_batch(term: dict, parameters: dict, totals: dict):
    result = 1.0
    for factor in term["factors"]:
        value = _factor_batch(factor, parameters, totals)
        if factor.get("invert"):
            # Same "no floor" semantic as _term's scalar invert branch:
            # division by zero -> 0.0, per-individual. Substituting a safe
            # 1.0 denominator before dividing (rather than computing on the
            # raw zero and zeroing after) avoids ever producing an inf/nan
            # that a later elementwise op could turn into a nan that leaks
            # past the np.where below -- see errors_batch.py's module
            # docstring for why that distinction matters.
            denominator = np.asarray(value, dtype=float)
            safe_denominator = np.where(denominator != 0, denominator, 1.0)
            result = np.where(denominator != 0, result / safe_denominator, 0.0)
        else:
            result = result * value
    return result


def _factor_batch(factor: dict, parameters: dict, totals: dict):
    if "constant" in factor:
        return float(factor["constant"])
    if "total" in factor:
        return totals.get(factor["total"], 0.0)
    value = parameters.get(factor["parameter"], 0.0)
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=False)
    return float(value) if isinstance(value, (int, float)) else 0.0


def conditional_weight_batch(rule: dict, parameters: dict, totals: dict,
                             aggregates: dict):
    """Batched sibling of conditional_weight(). Returns an (N,) array."""
    observed = _observed_batch(rule, totals, aggregates)
    threshold = parameters.get(rule["threshold"], 0.0)
    if isinstance(threshold, np.ndarray):
        threshold = threshold.astype(float, copy=False)
    elif not isinstance(threshold, (int, float)):
        threshold = 0.0
    return np.where(np.asarray(observed) <= threshold,
                    rule["satisfied"], rule["violated"])


def _observed_batch(rule: dict, totals: dict, aggregates: dict):
    source = rule.get("observed_from", "total")
    nutrient = rule["nutrient"]
    if source == "low":
        return aggregates.get("low", totals).get(nutrient, 0.0)
    if source == "high":
        return aggregates.get("high", totals).get(nutrient, 0.0)
    return totals.get(nutrient, 0.0)


# --------------------------------------------------------------------------
# Translation from Excel, used once at extraction time
# --------------------------------------------------------------------------

_AGGREGATE_CALL = re.compile(r"^(MAX|MIN)\((.*)\)$", re.IGNORECASE)
_CONDITIONAL = re.compile(
    r"^IF\(\s*(\w+)\s*<=\s*(\w+)\s*,\s*([\d.eE+-]+)\s*,\s*([\d.eE+-]+)\s*\)$",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"^[\d.]+([eE][+-]?\d+)?$")


def split_arguments(text: str) -> list[str]:
    """Split on top-level commas, respecting nesting."""
    parts, depth, current = [], 0, ""
    for character in text:
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        if character == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += character
    if current:
        parts.append(current)
    return [part.strip() for part in parts]


def parse(formula: str, totals_suffix: str = "_Total",
          constants: dict | None = None) -> dict | None:
    """
    Excel formula text -> structured expression.

    Handles the subset the workbook actually uses in these three columns.
    Returns None for anything outside it, so the caller can flag the row
    rather than silently mistranslating it.
    """
    text = formula.lstrip("=").replace("$", "").strip()
    constants = constants or {}

    match = _AGGREGATE_CALL.match(text)
    if match:
        aggregate = match.group(1).lower()
        arguments = split_arguments(match.group(2))
    else:
        aggregate, arguments = None, [text]

    terms = []
    for argument in arguments:
        term = _parse_term(argument, totals_suffix, constants)
        if term is None:
            return None
        terms.append(term)

    expression = {"terms": terms}
    if aggregate:
        expression["aggregate"] = aggregate
    return expression


def _parse_term(text: str, totals_suffix: str,
                constants: dict) -> dict | None:
    """A term is a chain of names, numbers, * and /."""
    if re.search(r"[+\-()]", text):
        return None

    factors = []
    for index, piece in enumerate(re.split(r"([*/])", text)):
        piece = piece.strip()
        if piece in ("*", "/"):
            continue
        invert = index >= 2 and text.split(piece)[0].rstrip().endswith("/")
        factor = _parse_factor(piece, totals_suffix, constants)
        if factor is None:
            return None
        if invert:
            factor["invert"] = True
        factors.append(factor)
    return {"factors": factors} if factors else None


def _parse_factor(name: str, totals_suffix: str,
                  constants: dict) -> dict | None:
    if not name:
        return None
    if _NUMBER.match(name):
        return {"constant": float(name)}
    if name in constants:
        return {"constant": float(constants[name])}
    if name.endswith(totals_suffix):
        return {"total": name[: -len(totals_suffix)]}
    if re.fullmatch(r"\w+", name):
        return {"parameter": name}
    return None


def parse_conditional(formula: str, nutrient: str) -> dict | None:
    """
    Excel IF(observed <= threshold, satisfied, violated) -> a weight rule.

    The observed operand tells us which aggregation the sheet checks: a name
    ending _Min_L means the low-water total, otherwise the average.
    """
    text = formula.lstrip("=").replace("$", "").strip()
    match = _CONDITIONAL.match(text)
    if not match:
        return None
    observed, threshold, satisfied, violated = match.groups()
    return {
        "nutrient": nutrient,
        "observed_from": "low" if observed.endswith("_Min_L") else "total",
        "observed_name": observed,
        "threshold": threshold,
        "satisfied": float(satisfied),
        "violated": float(violated),
    }
