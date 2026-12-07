"""Persistent, scoped cell annotations for the GUI's data grids.

Annotations are presentation metadata, never formulation input. Version 2
keeps a logical cell's annotation scopes together: ``everywhere``, exact
recipe chains, and one or more layer groups. A one-member layer group is an
independent layer flag; a multi-member group is intentionally linked.

Old M10 files are normalized in memory on read. They are only written in
the v2 shape after the first annotation mutation, preserving the old
no-write-on-load behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fertz import store

FILENAME = "annotations.json"
VERSION = 2

PALETTE: dict[str, str] = {
    "yellow": "#FFFF00", "orange": "#ED7D31", "red": "#FF0000",
    "purple": "#7030A0", "green": "#00B050", "blue": "#0070C0",
    "gray": "#A6A6A6", "dark_amber": "#BF8F00",
    "dark_red": "#C00000",
}

# ``nutrients`` deliberately remains shared by Nutrients and Toxic Levels:
# their Cap/Weight columns describe the same underlying nutrient setting.
#
# ``notes`` backs the Notes tab's single whole-recipe note (issue #87) --
# not a grid cell, but the same CellKey/FlagTarget scoping machinery fits a
# singleton CellKey("notes", "recipe") just as well as a real cell.
_BUCKETS = {
    "products", "contributions", "parameters", "ratios", "nutrients",
    "doses", "score", "ph_model", "notes",
}


@dataclass(frozen=True)
class CellKey:
    """Stable identity of an annotatable grid cell.

    ``key2`` is omitted only for the legacy row-wide Parameters identity.
    """
    bucket: str
    key1: str
    key2: str | None = None


@dataclass(frozen=True)
class FlagTarget:
    """One exact annotation scope, rather than an effective fallback."""
    kind: Literal["everywhere", "recipe", "layers"]
    recipe: str | None = None
    layers: tuple[str, ...] = ()
    linked: bool = True

    @classmethod
    def everywhere(cls) -> "FlagTarget":
        return cls("everywhere")

    @classmethod
    def recipe_chain(cls, chain_key: str) -> "FlagTarget":
        return cls("recipe", recipe=chain_key)

    @classmethod
    def layer_group(cls, layers: list[str] | tuple[str, ...], *,
                    linked: bool = True) -> "FlagTarget":
        unique = tuple(dict.fromkeys(layers))
        if not unique:
            raise ValueError("a layer-scoped annotation needs at least one layer")
        return cls("layers", layers=unique, linked=linked)


@dataclass(frozen=True)
class ResolvedFlag:
    """The annotation currently visible for a cell and where it came from."""
    flag: dict[str, Any]
    target: FlagTarget


def _path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FILENAME


def _empty() -> dict:
    return {"version": VERSION, **{bucket: {} for bucket in _BUCKETS}}


def _check_bucket(bucket: str) -> None:
    if bucket not in _BUCKETS:
        raise ValueError(f"unknown annotation bucket {bucket!r}, expected "
                         f"one of {sorted(_BUCKETS)}")


def _scope_node(flag: dict | None = None) -> dict:
    node = {"recipes": {}, "layers": []}
    if flag:
        node["everywhere"] = dict(flag)
    return node


def _normalise(data: dict) -> dict:
    """Return a v2 document without writing it.

    v1 used one top-level ``recipes`` bucket exclusively for Parameters;
    v2 makes recipe scope an axis every bucket can use.
    """
    if data.get("version") == VERSION:
        normal = dict(data)
        for bucket in _BUCKETS:
            normal.setdefault(bucket, {})
        return normal

    normal = _empty()
    for bucket in _BUCKETS - {"parameters"}:
        for key1, columns in data.get(bucket, {}).items():
            if not isinstance(columns, dict):
                continue
            normal[bucket][key1] = {
                key2: _scope_node(flag if isinstance(flag, dict) else None)
                for key2, flag in columns.items()
            }
    for name, flag in data.get("parameters", {}).items():
        if isinstance(flag, dict):
            normal["parameters"][name] = _scope_node(flag)
    for chain, entries in data.get("recipes", {}).items():
        if not isinstance(entries, dict):
            continue
        for name, flag in entries.items():
            if not isinstance(flag, dict):
                continue
            node = normal["parameters"].setdefault(name, _scope_node())
            node["recipes"][chain] = dict(flag)
    return normal


def load_annotations(data_dir: str | Path) -> dict:
    """Load annotations, normalizing v1 files in memory only."""
    path = _path(data_dir)
    if not path.exists():
        return _empty()
    import json
    return _normalise(json.loads(path.read_text()))


def _save(data_dir: str | Path, data: dict) -> None:
    path = _path(data_dir)
    expected_mtime = path.stat().st_mtime if path.exists() else None
    store.save_json(path, data, expected_mtime=expected_mtime)


def save_annotations(data_dir: str | Path, data: dict,
                     *, expected_mtime: float | None = None) -> None:
    """Atomically persist a prepared v2 annotation document once.

    Bulk importers use this rather than repeatedly calling ``set_scoped_flag``
    (and producing one backup per cell).  Callers that loaded an existing file
    should pass its mtime so a concurrent GUI edit cannot be overwritten.
    """
    store.save_json(_path(data_dir), _normalise(data),
                    expected_mtime=expected_mtime)


def _cell_node(data: dict, cell: CellKey, *, create: bool = False) -> dict | None:
    _check_bucket(cell.bucket)
    bucket = data[cell.bucket]
    if cell.key2 is None:
        node = bucket.get(cell.key1)
        if node is None and create:
            node = bucket[cell.key1] = _scope_node()
        return node
    parent = bucket.get(cell.key1)
    if parent is None:
        if not create:
            return None
        parent = bucket[cell.key1] = {}
    node = parent.get(cell.key2)
    if node is None and create:
        node = parent[cell.key2] = _scope_node()
    return node


def _prune(data: dict, cell: CellKey) -> None:
    node = _cell_node(data, cell)
    if node is None or node.get("everywhere") or node.get("recipes") or node.get("layers"):
        return
    bucket = data[cell.bucket]
    if cell.key2 is None:
        bucket.pop(cell.key1, None)
    else:
        parent = bucket.get(cell.key1, {})
        parent.pop(cell.key2, None)
        if not parent:
            bucket.pop(cell.key1, None)


def _matching_group(node: dict, layer: str) -> dict | None:
    for group in node.get("layers", []):
        if layer in group.get("layers", ()):
            return group
    return None


def resolve_cell(data: dict, cell: CellKey, chain: tuple[str, ...] | list[str]
                 ) -> ResolvedFlag | None:
    """Resolve one cell: exact chain, latest matching layer, everywhere."""
    node = _cell_node(data, cell)
    if not node:
        return None
    chain_key = "+".join(chain)
    recipe = node.get("recipes", {}).get(chain_key) if chain_key else None
    if recipe:
        return ResolvedFlag(dict(recipe), FlagTarget.recipe_chain(chain_key))
    for layer in reversed(chain):
        group = _matching_group(node, layer)
        if group and group.get("flag"):
            return ResolvedFlag(
                dict(group["flag"]),
                FlagTarget.layer_group(group.get("layers", ()), linked=len(group.get("layers", ())) > 1),
            )
    everywhere = node.get("everywhere")
    if everywhere:
        return ResolvedFlag(dict(everywhere), FlagTarget.everywhere())
    return None


def exact_flag(data: dict, cell: CellKey, target: FlagTarget) -> dict[str, Any] | None:
    """Return only the requested scope's annotation, never a fallback."""
    node = _cell_node(data, cell)
    if not node:
        return None
    if target.kind == "everywhere":
        return node.get("everywhere") or None
    if target.kind == "recipe":
        return node.get("recipes", {}).get(target.recipe or "") or None
    wanted = set(target.layers)
    for group in node.get("layers", []):
        if set(group.get("layers", ())) == wanted:
            return group.get("flag") or None
    return None


def scope_records(data: dict, cell: CellKey, chain: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Exact records useful to the dialog, keyed by scope kind."""
    chain_key = "+".join(chain)
    node = _cell_node(data, cell) or {}
    return {
        "everywhere": exact_flag(data, cell, FlagTarget.everywhere()),
        "recipe": exact_flag(data, cell, FlagTarget.recipe_chain(chain_key)) if chain_key else None,
        "layers": [dict(group) for group in node.get("layers", [])],
        "resolved": resolve_cell(data, cell, chain),
    }


class _Unset:
    """Sentinel type for "leave this field as it is" (see UNSET)."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()
"""Pass as `color=`/`comment=` to leave that field unchanged. `None` now
means "clear it" -- the two used to be conflated, so editing a flag could
never remove its colour or comment."""


def _merge(existing: dict | None, *, color: str | None | _Unset,
           comment: str | None | _Unset) -> dict:
    entry = dict(existing or {})
    for field, value in (("color", color), ("comment", comment)):
        if value is UNSET:
            continue
        if value is None:
            entry.pop(field, None)
        else:
            entry[field] = value
    return entry


def merge_scoped_flags(data: dict,
                       updates: list[tuple[CellKey, FlagTarget, dict[str, Any]]]
                       ) -> tuple[dict, list[tuple[CellKey, FlagTarget, str, Any, Any]]]:
    """Merge import updates without replacing an existing colour/comment.

    Returns the normalized document and field-level conflicts as
    ``(cell, target, field, existing, proposed)``.  This deliberately only
    accepts everywhere/recipe targets: a bulk migration must never reshape a
    user's linked layer groups.
    """
    data = _normalise(data)
    conflicts = []
    for cell, target, proposed in updates:
        if target.kind == "layers":
            raise ValueError("bulk annotation updates cannot target layers")
        node = _cell_node(data, cell, create=True)
        if target.kind == "everywhere":
            existing = node.get("everywhere", {})
            destination = node
            key = "everywhere"
        else:
            if not target.recipe:
                raise ValueError("recipe annotation update needs a chain key")
            existing = node["recipes"].get(target.recipe, {})
            destination = node["recipes"]
            key = target.recipe
        merged = dict(existing)
        for field in ("color", "comment"):
            value = proposed.get(field)
            if value is None:
                continue
            if field in existing and existing[field] != value:
                conflicts.append((cell, target, field, existing[field], value))
            else:
                merged[field] = value
        destination[key] = merged
    return data, conflicts


def set_scoped_flag(data_dir: str | Path, cell: CellKey, target: FlagTarget, *,
                    color: str | None | _Unset = UNSET,
                    comment: str | None | _Unset = UNSET) -> None:
    """Set one exact scope, preserving all broader/narrower scopes.

    `color`/`comment`: a value sets the field, `None` clears it, `UNSET`
    (the default) leaves it as it was. A scope left with neither field is
    removed outright rather than stored as an empty flag.

    Selecting a layer moves that layer out of any previous group for this
    cell. This keeps layer membership unambiguous while leaving unselected
    members and every other scope intact.
    """
    data = load_annotations(data_dir)
    node = _cell_node(data, cell, create=True)
    if target.kind == "everywhere":
        merged = _merge(node.get("everywhere"), color=color, comment=comment)
        if merged:
            node["everywhere"] = merged
        else:
            node.pop("everywhere", None)
    elif target.kind == "recipe":
        if not target.recipe:
            raise ValueError("recipe scope needs a chain key")
        merged = _merge(node["recipes"].get(target.recipe), color=color, comment=comment)
        if merged:
            node["recipes"][target.recipe] = merged
        else:
            node["recipes"].pop(target.recipe, None)
    else:
        selected = set(target.layers)
        old_groups = node["layers"]
        node["layers"] = []
        for group in old_groups:
            remainder = [name for name in group.get("layers", ()) if name not in selected]
            if remainder:
                node["layers"].append({"layers": remainder, "flag": dict(group.get("flag", {}))})
        def existing_flag(members: list[str]) -> dict | None:
            return next((group.get("flag") for group in old_groups
                         if set(group.get("layers", ())) == set(members)), None)

        if target.linked:
            flag = _merge(existing_flag(list(target.layers)),
                          color=color, comment=comment)
            if flag:
                node["layers"].append({"layers": list(target.layers), "flag": flag})
        else:
            for layer in target.layers:
                flag = _merge(existing_flag([layer]), color=color, comment=comment)
                if flag:
                    node["layers"].append({"layers": [layer], "flag": flag})
    _prune(data, cell)
    _save(data_dir, data)


def clear_scoped_flag(data_dir: str | Path, cell: CellKey, target: FlagTarget, *,
                      whole_group: bool = True) -> None:
    """Clear exactly one target; layers may clear a whole group or members."""
    data = load_annotations(data_dir)
    node = _cell_node(data, cell)
    if node is None:
        return
    if target.kind == "everywhere":
        node.pop("everywhere", None)
    elif target.kind == "recipe":
        node.get("recipes", {}).pop(target.recipe or "", None)
    else:
        selected = set(target.layers)
        groups = []
        for group in node.get("layers", []):
            members = set(group.get("layers", ()))
            if not selected.intersection(members):
                groups.append(group)
            elif not whole_group:
                remainder = [name for name in group.get("layers", ()) if name not in selected]
                if remainder:
                    groups.append({"layers": remainder, "flag": dict(group.get("flag", {}))})
        node["layers"] = groups
    _prune(data, cell)
    _save(data_dir, data)


# Legacy convenience API: callers outside the GUI still get an everywhere
# annotation and an effective lookup with no recipe/layer context.
def resolve_flag(data: dict, bucket: str, key1: str, key2: str | None = None) -> dict[str, Any] | None:
    resolved = resolve_cell(data, CellKey(bucket, key1, key2), ())
    return resolved.flag if resolved else None


def get_flag(data_dir: str | Path, bucket: str, key1: str, key2: str | None = None) -> dict[str, Any] | None:
    return resolve_flag(load_annotations(data_dir), bucket, key1, key2)


def set_flag(data_dir: str | Path, bucket: str, key1: str, key2: str | None = None, *, color: str | None = None, comment: str | None = None) -> None:
    # Legacy convenience: None means "leave unchanged" here, as it always did.
    set_scoped_flag(data_dir, CellKey(bucket, key1, key2), FlagTarget.everywhere(),
                    color=UNSET if color is None else color,
                    comment=UNSET if comment is None else comment)


def clear_flag(data_dir: str | Path, bucket: str, key1: str, key2: str | None = None) -> None:
    clear_scoped_flag(data_dir, CellKey(bucket, key1, key2), FlagTarget.everywhere())
