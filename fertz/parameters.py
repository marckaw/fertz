"""
Parameters: one set of defaults, plus overrides that chain.

The workbook stored every saved recipe as a full copy of all 295 parameters,
which made it impossible to see at a glance what actually distinguished one
from another. Here a recipe is only its differences.

    defaults.json           every parameter, with the baseline value
    overrides/LEAFY.json    only what LEAFY changes
    overrides/ACIDZ.json    only what ACIDZ changes

Chains apply left to right, each layer overwriting the last:

    parameters = ParameterSet.load()
    parameters.apply("LEAFY", "ACIDZ", "LOW_FE")

so LEAFY-ACIDZ-LOW_FE is spelled out rather than saved as a 295-line
snapshot. A layer that touches nothing another layer touches is order
independent; where two layers set the same parameter the later one wins,
which is what makes a narrow layer like LOW_FE composable with anything.

Three kinds of entry can appear in a layer:

    value        a plain number or boolean
    expression   a structured expression (see expressions.py), for the
                 parameters the workbook derived from other parameters
    weight_rule  a switching weight, likewise

The last two exist because the workbook stored live formulas in some of its
saved cells. Rather than carry Excel text around, those become computed
parameters: the software knows how to derive them, and a layer supplies the
numbers and flags they need.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import chelation, expressions, paths
from .errors import NOMINAL_FLOOR


# Predicted-EC settings (#169): name -> (lower bound, upper bound). EC_Min and
# EC_Max may also be None (no floor, no ceiling).
EC_SETTING_BOUNDS = {
    "EC_Min": (0.0, 5.0),
    "EC_Max": (0.0, 5.0),
    "EC_W": (0.0, 100.0),
}
EC_NULLABLE = ("EC_Min", "EC_Max")


def validate_ec_setting(name: str, value, current: dict | None = None):
    """The setting's value, or ValueError when outside its bounds, or when
    EC_Min would not stay below EC_Max. ``current`` holds the other bound
    (``EC_Min``/``EC_Max`` keys) the pair rule compares against."""
    low, high = EC_SETTING_BOUNDS[name]
    if value is None and name in EC_NULLABLE:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise ValueError(f"{name} must be between {low:g} and {high:g}"
                         + (" or empty" if name in EC_NULLABLE else ""))
    other = {"EC_Min": "EC_Max", "EC_Max": "EC_Min"}.get(name)
    if other is not None and current:
        peer = current.get(other)
        if peer is not None:
            floor, ceiling = (value, peer) if name == "EC_Min" else (peer, value)
            if floor >= ceiling:
                raise ValueError("EC_Min must be below EC_Max")
    return value


class ParameterSet:
    """Named scalars, resolved through a chain of override layers."""

    def __init__(self, defaults: dict, layers: dict[str, dict] | None = None):
        self.defaults = defaults
        self.available = layers or {}
        self.applied: list[str] = []
        self._values: dict[str, float | bool] = {}
        self._expressions: dict[str, dict] = {}
        self._weight_rules: dict[str, dict] = {}
        self._install(defaults)

    # -- construction ------------------------------------------------------

    @classmethod
    def load(cls, directory: str | Path | None = None) -> "ParameterSet":
        directory = paths.data_dir(directory)
        defaults = json.loads((directory / "defaults.json").read_text())

        layers = {}
        override_directory = directory / "overrides"
        if override_directory.is_dir():
            for path in sorted(override_directory.glob("*.json")):
                layers[path.stem] = json.loads(path.read_text())

        return cls(defaults, layers)

    def _install(self, layer: dict) -> None:
        """Merge one layer over the current state."""
        # EC_Min < EC_Max is judged on the state after the whole layer.
        ec_after = dict(self._values)
        for name in EC_NULLABLE:
            entry = layer.get(name)
            if isinstance(entry, dict) and "value" in entry:
                ec_after[name] = entry["value"]
            elif entry is not None and not isinstance(entry, dict):
                ec_after[name] = entry
        for name, entry in layer.items():
            if name == "TRACE_FLOOR":
                value = entry.get("value") if isinstance(entry, dict) else entry
                if not isinstance(entry, dict) or "value" in entry:
                    self.validate_trace_floor(value)
            if name in chelation.SETTING_BOUNDS:
                value = entry.get("value") if isinstance(entry, dict) else entry
                if not isinstance(entry, dict) or "value" in entry:
                    chelation.validate_setting(name, value)
            if name in EC_SETTING_BOUNDS:
                value = entry.get("value") if isinstance(entry, dict) else entry
                if not isinstance(entry, dict) or "value" in entry:
                    validate_ec_setting(name, value, ec_after)
            if not isinstance(entry, dict):
                self._values[name] = entry
                continue
            if "expression" in entry:
                self._expressions[name] = entry["expression"]
                self._values.pop(name, None)
            elif "weight_rule" in entry:
                self._weight_rules[name] = entry["weight_rule"]
                self._values.pop(name, None)
            elif "value" in entry:
                self._values[name] = entry["value"]
                # A layer setting a plain value overrides any derivation an
                # earlier layer installed -- pinning a parameter is exactly
                # how you take it out of the ratio chain.
                self._expressions.pop(name, None)
                self._weight_rules.pop(name, None)

    # -- chaining ----------------------------------------------------------

    def apply(self, *names: str) -> "ParameterSet":
        """
        Apply override layers in sequence. Accepts either a layer name or a
        compound name joined by hyphens, so apply("LEAFY-ACIDZ") and
        apply("LEAFY", "ACIDZ") mean the same thing.
        """
        for name in names:
            for part in self._split(name):
                if part not in self.available:
                    raise KeyError(
                        f"no override layer {part!r}; available: "
                        + ", ".join(sorted(self.available))
                    )
                self._install(self.available[part])
                self.applied.append(part)
        return self

    def _split(self, name: str) -> list[str]:
        """
        Resolve a compound name to its layers.

        A whole name always wins over its parts, so an override actually
        called LEAFY-100-ACID is used as-is rather than being taken apart.
        """
        if name in self.available:
            return [name]
        parts = name.split("-")
        if all(part in self.available for part in parts):
            return parts
        return [name]

    def pin(self, name: str, value) -> None:
        """
        Set a parameter directly, outside the layer chain.

        Used by the solver to drive weights during a run. Pinning also clears
        any derivation on that name, which is what lets a weight that is
        normally computed be taken over for the duration of a phase.
        """
        if name == "TRACE_FLOOR":
            self.validate_trace_floor(value)
        if name in chelation.SETTING_BOUNDS:
            chelation.validate_setting(name, value)
        if name in EC_SETTING_BOUNDS:
            validate_ec_setting(name, value, self._values)
        self._values[name] = value
        self._expressions.pop(name, None)
        self._weight_rules.pop(name, None)

    # -- access ------------------------------------------------------------

    @staticmethod
    def validate_trace_floor(value) -> None:
        if (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value) and value > 0):
            return
        if (isinstance(value, np.ndarray) and value.dtype.kind in "fiu"
                and np.all(np.isfinite(value) & (value > 0))):
            return
        raise ValueError("TRACE_FLOOR must be positive and finite")

    def resolve(self, totals: dict, aggregates: dict | None = None,
                base: dict | None = None) -> dict:
        """
        Produce the flat name -> number mapping the model evaluates against.

        Derived parameters are resolved against the running totals and the
        supplied base, so this is called once per evaluation pass rather than
        once at load.
        Derivations are resolved in dependency order by repeated passes: the
        minimum chain is shallow (iron feeds manganese feeds copper and
        zinc) and settles in a few rounds.
        """
        aggregates = aggregates or {}
        # `base` carries values computed live rather than stored as data.
        # Derived parameters reference them freely (HCO3_Max is
        # 40/HCO3_Capacity, and HCO3_Capacity is one of these live values),
        # so they have to be visible before any derivation runs.
        resolved = dict(base or {})
        resolved.update(self._values)

        for _ in range(len(self._expressions) + 1):
            before = dict(resolved)
            for name, expression in self._expressions.items():
                resolved[name] = expressions.evaluate(
                    expression, resolved, totals
                )
            if resolved == before:
                break

        self.validate_trace_floor(resolved.get("TRACE_FLOOR", NOMINAL_FLOOR))
        self.resolve_weight_rules(resolved, totals, aggregates)
        return resolved

    def resolve_weight_rules(self, resolved: dict, totals: dict,
                             aggregates: dict | None = None) -> None:
        """
        (Re)evaluate every switching weight against `resolved`, in place.

        resolve() runs this once at its end, but Formulation.parameters()
        overwrites each `<Nutrient>_Min_Norm` with its live value only
        afterwards -- and those are exactly the thresholds the min-weight
        rules switch on. Without a second call after that overwrite every
        rule compared against data/scalars.json's extraction-time snapshot
        (taken at 60 ppm N), so e.g. LEAFY-100-ACID's Si_Min_W read 10 at
        19.4 ppm Si against a live floor of 25 (issue #179).
        """
        for name, rule in self._weight_rules.items():
            resolved[name] = expressions.conditional_weight(
                rule, resolved, totals, aggregates or {}
            )

    def resolve_batch(self, totals: dict, aggregates: dict | None = None,
                      base: dict | None = None) -> dict:
        """
        Batched sibling of resolve() (issue #21). Same fixed-point structure
        over the same `self._expressions`/`self._weight_rules` (the graph is
        identical for every individual in the population, so this walks it
        exactly once per call, not once per individual) -- `totals` and the
        values in `resolved` are now (N,) arrays instead of scalars.

        The one structural change from resolve(): `resolved == before`
        (plain dict equality) is invalid once values can be numpy arrays
        (`==` on two arrays returns an array, not a bool, so `dict.__eq__`
        either raises or does the wrong thing) -- replaced by
        `_dict_equal_batch`, an elementwise-array-aware version of the same
        "did anything actually change this pass" check.
        """
        aggregates = aggregates or {}
        resolved = dict(base or {})
        resolved.update(self._values)

        for _ in range(len(self._expressions) + 1):
            before = dict(resolved)
            for name, expression in self._expressions.items():
                resolved[name] = expressions.evaluate_batch(
                    expression, resolved, totals
                )
            if _dict_equal_batch(resolved, before):
                break

        self.validate_trace_floor(resolved.get("TRACE_FLOOR", NOMINAL_FLOOR))
        self.resolve_weight_rules_batch(resolved, totals, aggregates)
        return resolved

    def resolve_weight_rules_batch(self, resolved: dict, totals: dict,
                                   aggregates: dict | None = None) -> None:
        """Batched sibling of resolve_weight_rules()."""
        for name, rule in self._weight_rules.items():
            resolved[name] = expressions.conditional_weight_batch(
                rule, resolved, totals, aggregates or {}
            )

    def describe(self) -> str:
        """One line per applied layer and what it changed -- for logs."""
        if not self.applied:
            return "defaults"
        return " + ".join(["defaults"] + self.applied)

    def differences(self, name: str) -> dict:
        """What a single layer changes, for inspection."""
        return self.available.get(name, {})

    def __contains__(self, name: str) -> bool:
        return (name in self._values or name in self._expressions
                or name in self._weight_rules)


def _dict_equal_batch(a: dict, b: dict) -> bool:
    """Array-aware `a == b` for resolve_batch's convergence check -- a
    plain `dict ==` breaks once a value can be an (N,) numpy array."""
    if a.keys() != b.keys():
        return False
    for key, value in a.items():
        other = b[key]
        if isinstance(value, np.ndarray) or isinstance(other, np.ndarray):
            if not np.array_equal(np.asarray(value), np.asarray(other)):
                return False
        elif value != other:
            return False
    return True


def _signature(entry):
    if not isinstance(entry, dict):
        return ("value", entry)
    if "expression" in entry:
        return ("expression", json.dumps(entry["expression"], sort_keys=True))
    if "weight_rule" in entry:
        return ("weight_rule", json.dumps(entry["weight_rule"], sort_keys=True))
    return ("value", entry.get("value"))
