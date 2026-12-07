"""
Shared core for adding or editing a data/ratio_blocks.json entry --
M17.5's tooling gap (adding one short of hand-editing JSON) plus issue
#100's follow-up (changing an existing one's own numerator/denominator/
nutrient definition in place). add_ratio_block.py/edit_ratio_block.py
(CLIs) and fertz_gui's "New ratio.../Edit ratio..." dialogs call
add_ratio_block()/edit_ratio_block() directly rather than each
re-deriving validation -- the same relationship save_override.py has with
fertz.recipes.write_override_layer.

A new block needs no data/scalars.json entry: add_ratio_block registers
its `*_name` parameters (bounds and weights) as plain data/defaults.json
entries, and Formulation._ratio_block_errors/_block_bound resolve them by
name from the live parameter table (issue #68 -- the block's own numeric
`range_weight`/`ideal_weight`/`min`/`max`/`ideal` literals are only the
cached fallback for a block with no `_name`). Weights default to zero --
inert until turned up, matching every other weighted term's "zero means
not scored" convention.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import store

AGGREGATIONS = ("low", "avg", "high")


class RatioBlockError(ValueError):
    """A new ratio_blocks entry failed validation -- bad nutrient name,
    duplicate label, or a malformed numerator/denominator/nutrient
    combination. Raised before anything is written."""


def cross_product_variants() -> list[dict]:
    """Identical shape to extract.py's _cross_product_variants -- every
    ratio_blocks entry carries this same 9-item list, whether hand-added
    here or extracted from the workbook. Don't invent a different one."""
    return [
        {
            "label": f"{numerator[0].upper()}:{denominator[0].upper()}",
            "numerator_aggregation": numerator,
            "denominator_aggregation": denominator,
            "carries_ideal": numerator == "avg" and denominator == "avg",
        }
        for numerator in AGGREGATIONS
        for denominator in AGGREGATIONS
    ]


def _operand_list(value: str | list[str] | tuple[str, ...] | None,
                  field: str) -> list[str] | None:
    """Accept the legacy scalar spelling but store ratio operands as lists."""
    if value is None:
        return None
    values = [value] if isinstance(value, str) else list(value)
    if not values or any(not isinstance(item, str) or not item for item in values):
        raise RatioBlockError(f"{field} must be a non-empty nutrient list")
    return values


def _validate_definition(nutrients: dict, *, nutrient: str | None,
                         numerator: str | list[str] | tuple[str, ...] | None,
                         denominator: str | list[str] | tuple[str, ...] | None) -> tuple[list[str] | None, list[str] | None]:
    """Shared by add_ratio_block and edit_ratio_block: exactly one of
    `nutrient` or the (`numerator`, `denominator`) pair, each checked
    against data/nutrients.json. Raises RatioBlockError; returns nothing."""
    numerator = _operand_list(numerator, "numerator")
    denominator = _operand_list(denominator, "denominator")
    if nutrient and (numerator or denominator):
        raise RatioBlockError(
            "nutrient is mutually exclusive with numerator/denominator")
    if bool(numerator) != bool(denominator):
        raise RatioBlockError(
            "numerator and denominator must be given together")
    if not nutrient and not numerator:
        raise RatioBlockError(
            "give either nutrient, or numerator/denominator together")

    if nutrient and nutrient not in nutrients:
        raise RatioBlockError(f"nutrient {nutrient!r} is not a known nutrient "
                              "(see data/nutrients.json)")
    for field, values in (("numerator", numerator), ("denominator", denominator)):
        for value in values or ():
            if value not in nutrients:
                raise RatioBlockError(
                    f"{field} {value!r} is not a known nutrient "
                    "(see data/nutrients.json)")
    return numerator, denominator


def add_ratio_block(data_dir: str | Path, *, label: str,
                    numerator: str | list[str] | tuple[str, ...] | None = None,
                    denominator: str | list[str] | tuple[str, ...] | None = None,
                    nutrient: str | None = None,
                    minimum: float | None = None,
                    maximum: float | None = None,
                    ideal: float | None = None,
                    range_weight: float = 0.0,
                    ideal_weight: float = 0.0,
                    min_name: str | None = None,
                    max_name: str | None = None,
                    ideal_name: str | None = None) -> dict:
    """
    Validate and append one new entry to data/ratio_blocks.json, atomically
    (fertz.store.save_ratio_blocks' own mtime-guarded write -- one file,
    one call). Raises RatioBlockError on any validation failure (unknown
    nutrient, duplicate label, malformed numerator/denominator/nutrient
    combination) before writing anything. Returns the new block dict.

    Exactly one of `nutrient` or the (`numerator`, `denominator`) pair must
    be given -- a bare concentration band (kind="nutrient", matching HCO3's
    existing entry) or a numerator:denominator ratio (kind="ratio").

    `min_name`/`max_name`/`ideal_name` are optional: give one when the bound
    is not a fixed constant but a parameter that has to be resolved live, and
    `minimum`/`maximum`/`ideal` become the cached fallback rather than the
    real source (Formulation._block_bound). HCO3 is the case this exists for
    -- its three bounds are `30/60/90 divided by HCO3_Capacity`, so they move
    with the batch pH, and a cached-only bound goes stale exactly the way
    issue #68's weights did. A named bound with no matching parameter is
    rejected here rather than silently falling back forever.
    """
    data_dir = Path(data_dir)

    nutrients = json.loads((data_dir / "nutrients.json").read_text())
    numerator, denominator = _validate_definition(
        nutrients, nutrient=nutrient, numerator=numerator, denominator=denominator)

    path = data_dir / "ratio_blocks.json"
    blocks = json.loads(path.read_text())
    mtime = path.stat().st_mtime
    if any(b["label"] == label for b in blocks):
        raise RatioBlockError(
            f"a ratio_blocks entry labeled {label!r} already exists")

    if nutrient:
        block = {"kind": "nutrient", "label": label, "nutrient": nutrient}
    else:
        block = {"kind": "ratio", "label": label,
                 "numerator": numerator, "denominator": denominator}
    stem = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
    names = {
        "min_name": min_name or (f"Ratio_{stem}_Min" if minimum is not None else None),
        "max_name": max_name or (f"Ratio_{stem}_Max" if maximum is not None else None),
        "ideal_name": ideal_name or (f"Ratio_{stem}_Ideal" if ideal is not None else None),
        "range_weight_name": f"Ratio_{stem}_W",
        "ideal_weight_name": f"Ratio_{stem}_Ideal_W",
    }
    block.update({
        "min": minimum, "max": maximum, "ideal": ideal,
        "range_weight": range_weight, "ideal_weight": ideal_weight,
        "ideal_mode": "banded" if ideal is not None else None,
        "variants": cross_product_variants(),
    })
    known, defaults_mtime = store.load_defaults(data_dir)
    scalars = json.loads((data_dir / "scalars.json").read_text())
    for field, name in names.items():
        if not name:
            continue
        value = block[field.removesuffix("_name")]
        if name not in known and name not in scalars:
            known[name] = {"value": value}
        elif name in scalars and name not in known:
            known[name] = dict(scalars[name])
        if name not in known:
            raise RatioBlockError(
                f"{field} {name!r} is not a known parameter "
                f"(see data/defaults.json and data/scalars.json)")
        block[field] = name

    store.save_defaults(data_dir, known, expected_mtime=defaults_mtime)
    blocks.append(block)
    store.save_ratio_blocks(data_dir, blocks, expected_mtime=mtime)
    return block


def edit_ratio_block(data_dir: str | Path, *, label: str,
                     numerator: str | list[str] | tuple[str, ...] | None = None,
                     denominator: str | list[str] | tuple[str, ...] | None = None,
                     nutrient: str | None = None) -> dict:
    """
    Change an existing ratio_blocks entry's own numerator/denominator (or
    bare-nutrient) definition in place -- issue #100. Only `kind` and
    numerator/denominator/nutrient move; every other field (label, min/
    max/ideal, range_weight/ideal_weight, their *_name links, variants,
    row) is left exactly as it was -- band/weight edits already live on
    the Parameters tab for every block that carries a *_name.

    Exactly one of `nutrient` or the (`numerator`, `denominator`) pair
    must be given, validated the same way add_ratio_block validates a new
    one. Raises RatioBlockError if `label` doesn't exist or the new
    definition fails validation (unknown nutrient, malformed
    combination) -- nothing is written in that case.
    """
    data_dir = Path(data_dir)

    nutrients = json.loads((data_dir / "nutrients.json").read_text())
    numerator, denominator = _validate_definition(
        nutrients, nutrient=nutrient, numerator=numerator, denominator=denominator)

    path = data_dir / "ratio_blocks.json"
    blocks = json.loads(path.read_text())
    mtime = path.stat().st_mtime
    block = next((b for b in blocks if b["label"] == label), None)
    if block is None:
        raise RatioBlockError(
            f"no ratio_blocks entry labeled {label!r} exists")

    if nutrient:
        block["kind"] = "nutrient"
        block["nutrient"] = nutrient
        block.pop("numerator", None)
        block.pop("denominator", None)
    else:
        block["kind"] = "ratio"
        block["numerator"] = numerator
        block["denominator"] = denominator
        block.pop("nutrient", None)

    store.save_ratio_blocks(data_dir, blocks, expected_mtime=mtime)
    return block
