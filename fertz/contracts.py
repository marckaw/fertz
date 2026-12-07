"""Source-of-truth contract checks for recipe-editable base variables.

Water-record nitrate basis (issue #187): a water product's `composition`
stays on the lab-report ion basis -- `NO3` is the nitrate *ion* in ppm, `N` is
total nitrogen -- and `Formulation._add_water` converts NO3 to nitrate-N
(`chemistry.NITRATE_N_PER_NITRATE_ION`) as it enters the shared totals, where
every product's NO3 already is nitrate-N. The invariant that catches a record
entered on the wrong basis is `NO3 * 14.007/62.004 <= N` (nitrate-N cannot
exceed total N); `test_paths.py` asserts it for every water record.
"""
from __future__ import annotations

class BaseVariableContractError(ValueError):
    pass


# (value key, name key). A None value key means only the parameter name is
# required: the on/proportion values live in the parameter table, not the
# product record (issue #192). `static`, `minimize`, `push` and `bounce` stay
# as the live fallbacks for a name absent from the table.
PRODUCT_FIELDS = (
    (None, "on_name"), (None, "p_name"), ("static", "static_name"),
    ("minimize", "min_name"), ("push", "push_name"), ("bounce", "bounce_name"),
)
TARGET_FIELDS = ("min", "v_max", "weight", "min_weight", "toxic", "toxic_weight")
APPLICABLE_TARGETS = {
    "N", "P", "K", "Ca", "Mg", "S", "B", "Cu", "Fe", "Mn", "Mo",
    "Zn", "Si", "Na", "HCO3", "Cl",
}


def _require_default(defaults: dict, name: str, where: str) -> None:
    if name not in defaults:
        raise BaseVariableContractError(f"{where}: named parameter {name!r} has no default")


def _walk_expression(expression: dict, known: set[str], where: str) -> None:
    """Every `parameter` factor must name something that resolves: a typo
    would otherwise evaluate silently to 0 (expressions._factor)."""
    for term in expression.get("terms", ()):
        for factor in term.get("factors", ()):
            name = factor.get("parameter")
            if name is not None and name not in known:
                raise BaseVariableContractError(
                    f"{where}: expression references unknown parameter {name!r}")


def _validate_expressions(spec: dict, defaults: dict) -> None:
    # Lazy: fertz.model imports fertz.store, which imports this module.
    from .model import MODEL_CONSTANTS, UNIT_CONSTANTS
    known = (set(defaults) | set(spec.get("scalars", ()))
             | set(UNIT_CONSTANTS) | set(MODEL_CONSTANTS))
    for product in spec["products"]:
        if product.get("rate_expression"):
            _walk_expression(product["rate_expression"], known,
                             f"{product['name']}.rate_expression")
        for case in (product.get("anchor") or {}).get("cases", ()):
            if case.get("when"):
                _walk_expression(case["when"], known,
                                 f"{product['name']}.anchor.cases.when")
    for name, entry in defaults.items():
        if entry.get("expression"):
            _walk_expression(entry["expression"], known, f"defaults.{name}")


def validate_base_variable_contract(spec: dict, defaults: dict) -> None:
    """Reject silent gaps before a split-tree formulation is constructed."""
    _validate_expressions(spec, defaults)
    names: set[str] = set()
    for product in spec["products"]:
        if product.get("helper"):
            continue
        supplemental = product.get("kind") == "water" and product.get("supplemental_water") and not product.get("base_water")
        for value_key, name_key in PRODUCT_FIELDS:
            value = product.get(value_key) if value_key else None
            name = product.get(name_key)
            if supplemental and value_key in {"static", "minimize", "push", "bounce"}:
                if name is not None:
                    raise BaseVariableContractError(f"{product['name']}: supplemental water cannot name {value_key}")
                continue
            if not name or (value_key and value is None):
                raise BaseVariableContractError(f"{product['name']}: missing {value_key or name_key}/{name_key}")
            _require_default(defaults, name, product["name"])
            if name in names:
                raise BaseVariableContractError(f"duplicate product parameter name {name!r}")
            names.add(name)
        # Optional per-recipe stock/powder switch (issue #198).
        if product.get("stock_name") is not None:
            _require_default(defaults, product["stock_name"], product["name"])
            if product["stock_name"] in names:
                raise BaseVariableContractError(
                    f"duplicate product parameter name {product['stock_name']!r}")
            names.add(product["stock_name"])
    for nutrient, target in spec["nutrient_targets"].items():
        applicable = nutrient in APPLICABLE_TARGETS
        for field in TARGET_FIELDS:
            entry = target.get(field)
            if not isinstance(entry, dict) or entry.get("applicable") is not applicable:
                raise BaseVariableContractError(f"{nutrient}.{field}: explicit applicability required")
            if applicable:
                if "value" not in entry or not entry.get("name"):
                    raise BaseVariableContractError(f"{nutrient}.{field}: missing value/name")
                _require_default(defaults, entry["name"], f"{nutrient}.{field}")
                # The inline value is only the fallback for a name absent from
                # the parameter table, but it must not drift from the named
                # default (Na/Cl v_max had: 5/10 vs 50/100). Derived defaults
                # carry no plain value and are exempt.
                default_value = defaults[entry["name"]].get("value")
                if (isinstance(default_value, (int, float))
                        and not isinstance(default_value, bool)
                        and entry.get("value") != default_value):
                    raise BaseVariableContractError(
                        f"{nutrient}.{field}: inline value {entry.get('value')!r} "
                        f"drifted from default {entry['name']} = {default_value!r}")
            elif entry.get("value") is not None or entry.get("name") is not None:
                raise BaseVariableContractError(f"{nutrient}.{field}: inapplicable fields are null and unnamed")
    labels: set[str] = set()
    known = set(spec["nutrients"])
    for block in spec["ratio_blocks"]:
        label = block.get("label")
        if not label or label in labels:
            raise BaseVariableContractError(f"duplicate or missing ratio label {label!r}")
        labels.add(label)
        if block.get("kind") == "ratio":
            for field in ("numerator", "denominator"):
                operands = block.get(field)
                if not isinstance(operands, list) or not operands or any(x not in known for x in operands):
                    raise BaseVariableContractError(f"{label}.{field}: non-empty nutrient list required")
        elif block.get("kind") == "nutrient":
            if block.get("nutrient") not in known:
                raise BaseVariableContractError(f"{label}.nutrient is dangling")
        else:
            raise BaseVariableContractError(f"{label}: invalid ratio kind")
        if block.get("ideal_mode") not in {"banded", "target", None}:
            raise BaseVariableContractError(f"{label}: invalid ideal mode")
        for field in ("min", "max", "ideal", "range_weight", "ideal_weight"):
            name = block.get(f"{field}_name")
            if block.get(field) is None:
                if name is not None:
                    raise BaseVariableContractError(f"{label}.{field}: null values cannot be named")
            elif name:
                _require_default(defaults, name, f"{label}.{field}")
            elif not ((field == "ideal_weight" and block.get("ideal") is None)
                      or (field == "range_weight" and block.get("range_weight") == 0)):
                raise BaseVariableContractError(f"{label}.{field}: missing name")
