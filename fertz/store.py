"""
Reads and writes the data/ source-of-truth tree.

Historically all of it lived in one file, data/spec.json. As of the M1 data
migration, it is a split, hand-editable tree instead:

    data/nutrients.json           the nutrient list
    data/scalars.json             named scalars, each {"value", ...}
    data/nutrient_targets.json    per-nutrient min/norm/max/weight/toxic block
    data/ratio_blocks.json        the ratio blocks (ratio + nutrient-band kinds)
    data/warnings.json            extraction warnings
    data/products/_order.json     ordered list of product file stems --
                                   THE authority on product order. Formulation
                                   iterates products in this order (see
                                   Formulation.bitmask's reversed(self.products)).
                                   Ingredient data carries no worksheet-row
                                   metadata.
    data/products/<slug>.json     one file per product

This module is the only thing in the codebase that should open those files
directly. Every caller -- fertz/model.py, test_paths.py, save_override.py,
propagate_to_excel.py -- goes through load_spec() instead of reading
data/spec.json itself, so the split stays an implementation detail.

load_spec() falls back to a flat data/spec.json when the split tree isn't
there, so an unmigrated checkout (or a scratch directory built by something
like extract.py, which still emits the flat shape) keeps working unchanged.

Write side (save_product/save_scalars/...): atomic (temp file + os.replace),
stable key order, indent=2, so a git diff after a hand-edit stays surgical.
Every write also carries a timestamped backup of the file it's replacing and
an mtime guard against clobbering a change made since the caller last loaded
it -- see save_json's docstring for exactly what that guards against.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import paths

# spec.json never recorded workbook provenance anywhere but this one string,
# which nothing downstream mutates -- not worth a whole file of its own in
# the split tree.
SOURCE_WORKBOOK = "FERTZ-CUR.xlsm"

COMPOSITION_PRIORS_FILE = "composition_priors.json"
TRACE_CAPS_FILE = "trace_caps.json"
CONCENTRATE_FILE = "concentrate.json"

_SPLIT_FILES = {
    "nutrients": "nutrients.json",
    "scalars": "scalars.json",
    "nutrient_targets": "nutrient_targets.json",
    "ratio_blocks": "ratio_blocks.json",
    "warnings": "warnings.json",
}


class StaleWriteError(RuntimeError):
    """Raised when a save_* call's expected_mtime doesn't match the file on
    disk -- something else (another session, a hand edit) wrote it since the
    caller last loaded it. Not a lock: a caller that races a write against
    this check without ever having loaded the file can still lose, and two
    writers racing within the same instant can both pass the check before
    either replaces the file. It only catches the ordinary case this data
    tree actually faces -- a human editing the same file in another
    session/terminal minutes apart -- not a tight concurrent-writer race."""


def _products_dir(directory: Path) -> Path:
    return directory / "products"


def _order_path(directory: Path) -> Path:
    return _products_dir(directory) / "_order.json"


def _product_path(directory: Path, slug: str) -> Path:
    return _products_dir(directory) / f"{slug}.json"


def slugify(name: str) -> str:
    """Lowercase, non-alphanumerics collapsed to '-', leading/trailing '-'
    stripped. Asserted unique on every write of _order.json."""
    import re
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def load_spec(directory: str | Path | None = None) -> dict:
    """
    Assemble the same dict shape Formulation.__init__ has always consumed:
    {"source", "nutrients", "scalars", "products", "nutrient_targets",
    "ratio_blocks", "warnings"}.

    Reads the split tree if data/products/ exists, else falls back to a
    flat data/spec.json (an unmigrated checkout, or a scratch directory
    such as one extract.py just wrote). Raises FileNotFoundError, naming
    both paths it looked for, if neither exists.
    """
    directory = paths.data_dir(directory)
    if _products_dir(directory).exists():
        return _load_split(directory)

    flat = directory / "spec.json"
    if flat.exists():
        return json.loads(flat.read_text())

    raise FileNotFoundError(
        f"no source-of-truth data found: looked for a split tree at "
        f"{_products_dir(directory)} and a flat file at {flat}")


def _load_split(directory: Path) -> dict:
    order = json.loads(_order_path(directory).read_text())
    products = [json.loads(_product_path(directory, slug).read_text())
                for slug in order]
    spec = {"source": SOURCE_WORKBOOK, "products": products}
    for key, filename in _SPLIT_FILES.items():
        spec[key] = json.loads((directory / filename).read_text())
    # Issue #198: generated by analyze_composition_priors.py; only its
    # `priors` block is consumed (evidence.derive). Read-only, so not a
    # _SPLIT_FILES member with a saver.
    priors = directory / COMPOSITION_PRIORS_FILE
    if priors.exists():
        spec["composition_priors"] = json.loads(priors.read_text())["priors"]
    # Issue #218: sourced display caps for the Trace contaminants rows.
    # Read-only reference data, no saver and no Settings entry.
    caps = directory / TRACE_CAPS_FILE
    if caps.exists():
        spec["trace_caps"] = json.loads(caps.read_text())
    # Issue #226: concentrate factors and dilution targets. Read-only
    # settings with no saver; a tree without the file gets the code defaults.
    concentrate = directory / CONCENTRATE_FILE
    if concentrate.exists():
        spec["concentrate"] = json.loads(concentrate.read_text())
    # Keep malformed source records from reaching the solver as silent
    # raw-value fallbacks.  Flat legacy extracts deliberately remain loadable.
    from .contracts import validate_base_variable_contract
    defaults = json.loads((directory / "defaults.json").read_text())
    validate_base_variable_contract(spec, defaults)
    return spec


def load_product(directory: str | Path, slug: str) -> tuple[dict, float]:
    """One product's dict plus the file's current mtime, for a caller that
    will later pass that mtime back into save_product's expected_mtime."""
    path = _product_path(Path(directory), slug)
    return json.loads(path.read_text()), path.stat().st_mtime


def _backup(path: Path) -> None:
    if not path.exists():
        return
    backups = path.parent / ".backups"
    backups.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
    (backups / f"{path.stem}.{stamp}{path.suffix}").write_bytes(path.read_bytes())


def save_json(path: Path, data, *, expected_mtime: float | None = None,
              sort_keys: bool = True) -> None:
    """
    Write `data` to `path` as indent=2 JSON, atomically (temp file +
    os.replace), after backing up whatever was there.

    expected_mtime, when given, must match path's current mtime or the
    write is refused with StaleWriteError instead of clobbering a change
    made since the caller last read this file -- pass the mtime load_spec/
    load_product handed back alongside the content it loaded. Pass None
    (the default) only for a fresh file with nothing to protect, or for the
    one-shot migration write that has no prior loaded state to guard.
    """
    if expected_mtime is not None and path.exists():
        actual = path.stat().st_mtime
        if actual != expected_mtime:
            raise StaleWriteError(
                f"{path} changed on disk (mtime {actual!r} != expected "
                f"{expected_mtime!r}) since it was loaded -- reload and "
                f"retry rather than overwrite")
    _backup(path)
    text = json.dumps(data, indent=2, sort_keys=sort_keys)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_product(directory: str | Path, product: dict, *,
                  expected_mtime: float | None = None) -> None:
    """Write one product's dict to data/products/<slug>.json, where the slug
    is derived from product["name"]. Does not touch _order.json -- use
    save_product_order to add a brand-new product to the ordering."""
    directory = Path(directory)
    slug = slugify(product["name"])
    _products_dir(directory).mkdir(parents=True, exist_ok=True)
    save_json(_product_path(directory, slug), product,
              expected_mtime=expected_mtime)


def save_product_order(directory: str | Path, order: list[str], *,
                        expected_mtime: float | None = None) -> None:
    assert len(set(order)) == len(order), \
        f"duplicate slug(s) in product order: {order}"
    directory = Path(directory)
    _products_dir(directory).mkdir(parents=True, exist_ok=True)
    # Order is the one split-tree file whose own sequence is load-bearing;
    # never sort it.
    save_json(_order_path(directory), order, expected_mtime=expected_mtime,
              sort_keys=False)


def load_product_order(directory: str | Path) -> tuple[list[str], float]:
    """The ordered list of product slugs plus the file's current mtime, for
    a caller (fertz_gui's new-ingredient flow) that will append to it and
    pass the mtime back into save_product_order's expected_mtime."""
    path = _order_path(Path(directory))
    return json.loads(path.read_text()), path.stat().st_mtime


def _make_saver(key: str):
    filename = _SPLIT_FILES[key]

    def save(directory: str | Path, data, *,
              expected_mtime: float | None = None) -> None:
        save_json(Path(directory) / filename, data,
                  expected_mtime=expected_mtime)

    save.__name__ = f"save_{key}"
    save.__doc__ = f"Write data/{filename} (the {key!r} split-tree file)."
    return save


save_nutrients = _make_saver("nutrients")
save_scalars = _make_saver("scalars")
save_targets = _make_saver("nutrient_targets")
save_ratio_blocks = _make_saver("ratio_blocks")
save_warnings = _make_saver("warnings")


def _defaults_path(directory: Path) -> Path:
    return directory / "defaults.json"


def load_defaults(directory: str | Path) -> tuple[dict, float]:
    """defaults.json plus its mtime. Not part of _SPLIT_FILES/load_spec --
    defaults.json is ParameterSet's file, not Formulation's -- but it gets
    the same mtime-guarded save treatment via save_defaults below, for
    fertz_gui's new-ingredient flow (which needs to add On_<key>/P_<key>
    entries) and any future caller that edits a default in place."""
    path = _defaults_path(Path(directory))
    return json.loads(path.read_text()), path.stat().st_mtime


def save_defaults(directory: str | Path, data, *,
                   expected_mtime: float | None = None) -> None:
    """Write data/defaults.json. Top-level keys are written in ASCII order
    (a newly added key lands at its alphabetical position); nested key order
    is preserved -- never `sort_keys=True`, which would reorder every
    entry's fields and churn the whole file (see CLAUDE.md)."""
    save_json(_defaults_path(Path(directory)), dict(sorted(data.items())),
              expected_mtime=expected_mtime, sort_keys=False)
