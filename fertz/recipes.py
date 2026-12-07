"""
Turning a saved recipe's name into the override chain that actually loads it.

Lives in `fertz/` rather than beside the Excel propagation scripts because
every consumer needs it -- the CLI, the GUI, the batch solver -- and only
some of them want openpyxl in the room (moved here 2026-09-05, the GUI
expansion plan's B1, when issue #47 made this required rather than merely
tidy: a bare token chain no longer reproduces any saved recipe).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import store

if TYPE_CHECKING:
    from .model import Formulation, Result

SAVED_RECIPES = (
    "SUCCZ-60",
    "SUCCZ-60-ACID",
    "SUCCZ-60-ACID-XTRAZ",
    "LEAFY-100",
    "LEAFY-100-ACID",
    "LEAFY-100-HYDRO",
)
"""The saved recipes. The first five are the ones archived on the workbook's
DATA sheet, in its own column order (`propagate_solved_recipes.RECIPE_COL`
maps those five to their columns); LEAFY-100-HYDRO was added 2026-11-20
(plantz #192, the user's call) and has no workbook column. The names themselves
are domain facts, so anything that just needs "the
saved recipes" (a test matrix, a batch solve) takes them from here rather
than importing the Excel-side module for them."""


def chains(data_dir: str | Path) -> dict[str, tuple[str, ...]]:
    """{recipe name: its real override chain} for every saved recipe.

    Derived, never spelled out: hand-maintained copies of this mapping in
    three separate test modules all silently went stale the moment issue
    #47 gave two recipes a residual layer they hadn't had before.
    """
    return {name: resolve_chain(data_dir, name) for name in SAVED_RECIPES}


def resolve_chain(data_dir: str | Path, name: str) -> tuple[str, ...]:
    """
    The real override chain for a saved recipe: the recipe name's own
    hyphen-separated tokens in order, then that recipe's own residual layer
    if one exists (<name>-SOLVED.json -- the proportions no shared token
    layer is allowed to carry, see issue #47).

    No "DEFAULT" layer to prepend: `data/defaults.json` is loaded
    automatically at `ParameterSet` construction (`_install(defaults)` in
    `__init__`), so re-applying it as a chained layer was always a pure
    no-op once `data/overrides/DEFAULT.json` became a byte-identical copy
    of it -- removed outright rather than carried as a redundant first
    link.

    `overrides=(name,)` alone is NOT this -- ParameterSet._split() falls
    back to splitting a compound name into its bare tokens when the whole
    name isn't itself a layer, which reconstructs the tokens but silently
    skips the residual layer entirely (nothing connects "SUCCZ-60" to
    "SUCCZ-60-SOLVED").

    Since issue #47 that omission is no longer a subtle one-parameter
    difference: the token layers carry no proportions at all now, so a
    chain missing its residual loads a formulation with every product's
    dose at zero. Anything building a chain from bare tokens -- a CLI
    default, a GUI checkbox list -- has to come through here.
    """
    chain = list(name.split("-"))
    solved_layer = f"{name}-SOLVED"
    if (Path(data_dir) / "overrides" / f"{solved_layer}.json").exists():
        chain.append(solved_layer)
    return tuple(chain)


def chain_for_layers(data_dir: str | Path, layers: list[str]) -> tuple[str, ...]:
    """
    resolve_chain for callers holding a list of already-split tokens (a GUI
    checkbox list, a CLI's `--recipe A B C`) rather than one compound name.
    A stray "DEFAULT" is tolerated and dropped (some callers may still pass
    it from before the DEFAULT layer was removed) rather than raising, since
    it names nothing anymore. An explicitly-named residual already in the
    list is left as the answer, since the caller has picked one
    deliberately.
    """
    tokens = [name for name in layers if name != "DEFAULT"]
    if any(name.endswith("-SOLVED") for name in tokens):
        return tuple(tokens)
    if not tokens:
        return ()
    return resolve_chain(data_dir, "-".join(tokens))


# -- writing an override layer (M4.4) ---------------------------------------
#
# save_override.py (repo root, the CLI) and the GUI's Save-as-layer both
# need "turn a {name: value} dict of edits into a written
# data/overrides/<name>.json," including issue #47's guardrail against a
# proportion leaking into a shared layer. One implementation, here, rather
# than the GUI growing its own copy of a check that already exists as
# CLI-only argparse code -- save_override.py now calls this too.


SOLVED_BENCHMARK_NAMES = (
    "Quality_Ideal",
    "Model_Ideal",
    "Quality_Ideal_Limits",
    "Model_Ideal_Limits",
)
"""Recipe-specific references established by Driver._finish()."""


def solved_result_overrides(formulation: "Formulation",
                            result: "Result") -> dict[str, Any]:
    """Complete parameter payload for a solved-result residual.

    Includes every product's raw (un-normalized) proportion, the buffer
    group's solved total, and each numeric quality/model benchmark the run
    made available. Static group members matter here too: a full replacement
    that writes only free products silently changes the saved mix. Missing
    benchmarks are omitted: a partial phase selection that never established
    one must not turn absence into an invented value.

    Factored out of fertz_gui/session.py's apply_result_as_edits (M7.2) so
    the GUI's batch auto-save (M7.6) can reuse the same walk -- "which
    products and benchmarks get written, keyed by which name" is domain
    logic, not something a second caller should re-derive by hand.
    apply_result_as_edits layers its own baseline-diff filtering on top of
    this; a residual save wants the complete set with no diffing, since it
    represents one solve's whole answer, not "only what changed."
    """
    overrides: dict[str, Any] = {}
    for product in formulation.products:
        key = product.parameter
        if not key:
            continue
        value = result.raw_proportions.get(product.name)
        if value is None:
            continue
        overrides[key] = value

    buffer_total = result.parameters.get("P_Buffer_Total")
    if isinstance(buffer_total, (int, float)) and not isinstance(
            buffer_total, bool):
        overrides["P_Buffer_Total"] = buffer_total

    for name in SOLVED_BENCHMARK_NAMES:
        value = result.parameters.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            overrides[name] = value
    return overrides


def solved_snapshot_path(data_dir: str | Path, name: str) -> Path:
    """
    Where a solved recipe's full-parameter-table snapshot lives (issue #88).

    Deliberately a sibling of data/overrides/, not a file inside it:
    ParameterSet.load() only globs data/overrides/*.json into its applied-
    layer address space, so a file here can never be picked up by
    resolve_chain()/ParameterSet.apply() and re-installed as a live
    override -- which would silently re-freeze a value at solve time
    instead of at extraction time, the same failure shape issue #67 fixes,
    just worse (never refreshed again without a full re-solve). This is a
    read-only diagnostic record of one past solve, nothing more.
    """
    return Path(data_dir) / "solved_snapshots" / f"{name}-SOLVED.json"


def solved_snapshot_payload(
        data_dir: str | Path, chain: tuple[str, ...],
        product_patch: dict[str, dict] | None = None) -> dict[str, Any]:
    """
    The full resolved parameter table of `chain`, freshly loaded, for issue
    #88's load-time drift diff -- deliberately separate from
    solved_result_overrides()'s ~29-key payload above, which stays the
    applied -SOLVED.json layer's own contract (proportions + benchmarks
    only; write_override_layer()'s ProportionLeakError guard and
    resolve_chain() both depend on that layer never carrying anything
    else).

    Never taken from the solve's own Result (issue #196): that table is the
    one resolved *before* the solve, so its P_* proportions and everything
    derived from them are the old layer's, not the saved ones. The only
    table that can't drift from what Session._compute_snapshot_drift
    compares against is the same fresh load-and-evaluate of the chain
    *after* its -SOLVED layer is on disk, with the same `product_patch` the
    session builds its formulation with. `Result.parameters` is plain
    floats/ints/bools (and the occasional None), json.dumps-safe on the
    scalar evaluate() path.
    """
    from .model import Formulation  # model imports this module's package

    formulation = Formulation.load(
        data_dir, overrides=tuple(chain), product_patch=product_patch or None)
    return dict(formulation.evaluate(formulation.initial_vector()).parameters)


def load_proportion_names(data_dir: str | Path) -> set[str]:
    """Every P_* product dose name, plus P_Buffer_Total -- the set of names
    issue #47's guardrail refuses outside a <recipe>-SOLVED residual.

    Includes `extra_p_name` alongside `p_name`: a water eligible for both
    base and supplemental roles (issue #85) carries a second proportion
    name for its supplemental slot (e.g. RO H2O's P_Extra_RO_H2O), which
    needs the same guard as every other dose."""
    spec = store.load_spec(data_dir)
    names = {p["p_name"] for p in spec["products"] if p.get("p_name")}
    names |= {p["extra_p_name"] for p in spec["products"]
             if p.get("extra_p_name")}
    names.add("P_Buffer_Total")
    return names


class ProportionLeakError(ValueError):
    """A recipe-specific solved value was about to land outside SOLVED.

    This covers proportions (the class's original issue #47 purpose) and
    the four quality/model benchmarks saved with a result. `layer_name` is
    `leaked` the offending name(s)."""

    def __init__(self, layer_name: str, leaked: list[str]) -> None:
        self.layer_name = layer_name
        self.leaked = leaked
        super().__init__(
            f"refusing: {leaked} would land in {layer_name!r}, which isn't "
            "a <recipe>-SOLVED residual.\n"
            "Solved proportions and quality/model benchmarks are "
            "recipe-specific and belong only in that recipe's own "
            "residual layer -- see issues #47/#70. Pass force_proportion=True "
            "(--force-proportion on the CLI) if this is genuinely "
            "intentional.")


def write_override_layer(data_dir: str | Path, name: str,
                         edits: dict[str, Any], *, merge: bool = True,
                         force_proportion: bool = False) -> dict[str, dict]:
    """
    Write `edits` (name -> raw value) into data/overrides/<name>.json as
    plain {"value": ...} entries -- the same shape extract.py/ParameterSet
    use everywhere else, so a layer this writes is indistinguishable from
    one extraction produced.

    Raises ProportionLeakError, without writing anything, if `edits`
    contains a recipe-specific solved value and `name` isn't a
    "<recipe>-SOLVED" residual (unless force_proportion=True).

    merge=True (default) folds onto whatever the layer already has on disk
    (new keys added, matching keys overwritten, everything else kept);
    False writes exactly `edits`, dropping anything the layer used to have.
    Writes through store.save_json (atomic, backed up, mtime-guarded against
    a concurrent change to this same file) rather than a bespoke write, so a
    GUI-originated save gets the same safety every other data/ write gets.

    Returns the full merged dict actually written.
    """
    data_dir = Path(data_dir)
    overrides_dir = data_dir / "overrides"
    overrides_dir.mkdir(parents=True, exist_ok=True)
    path = overrides_dir / f"{name}.json"

    is_residual = name.endswith("-SOLVED")
    if not is_residual and not force_proportion:
        recipe_specific = (load_proportion_names(data_dir)
                           | set(SOLVED_BENCHMARK_NAMES))
        leaked = sorted(recipe_specific & set(edits))
        if leaked:
            raise ProportionLeakError(name, leaked)

    entries = {key: {"value": value} for key, value in edits.items()}
    existed_before = path.exists()
    expected_mtime = path.stat().st_mtime if existed_before else None
    existing = json.loads(path.read_text()) if existed_before and merge else {}
    merged = {**existing, **entries}
    store.save_json(path, merged, expected_mtime=expected_mtime)
    return merged


def write_solved_snapshot(data_dir: str | Path, name: str, *,
                          chain: tuple[str, ...] | None = None,
                          product_patch: dict[str, dict] | None = None) -> None:
    """
    Write `name`'s full-parameter-table snapshot (issue #88) to
    solved_snapshot_path(). Always overwrites whole -- unlike
    write_override_layer, there is no partial-edit/merge concept here: a
    snapshot represents one complete solve's parameter table, not an
    accumulating set of hand edits.

    Call *after* write_override_layer(f"{name}-SOLVED", ...) at every site
    that saves a solved recipe: the payload is a fresh load of the chain
    with that layer applied (see solved_snapshot_payload, issue #196), so
    the layer must already be on disk. `chain` defaults to
    resolve_chain(data_dir, name); a caller saving under a tracking suffix
    (BatchWorker) passes the chain that ends in its suffixed layer. This is
    a diagnostic sibling record, not a replacement for the applied
    residual layer.
    """
    if chain is None:
        chain = resolve_chain(data_dir, name)
    path = solved_snapshot_path(data_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    store.save_json(path, solved_snapshot_payload(data_dir, chain, product_patch))
