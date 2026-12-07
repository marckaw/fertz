"""
Shared per-nutrient column plumbing for the Contributions and Ingredients
grids (M18/task-3) -- both panels want one `ColumnSpec` per nutrient, in the
same 22-column set, differing only in what each cell reads and how it's
formatted/tinted. Lives at the package root rather than in either panel
module: `contributions.py` already imports `_is_furniture`/`_section_for`
from `.ingredients`, so `ingredients.py` importing back from
`contributions.py` would be circular.
"""

from __future__ import annotations

from typing import Any, Callable

from fertz import paths, store

from .columns import ColumnSpec

# The 22-nutrient list, like ratios.py's own VARIANT_LABELS, is treated as
# sheet-fixed rather than session-scoped: ColumnSpec registration is global
# (one registry for the whole process, not per-Session), and every recipe
# this project loads shares the one data/nutrients.json -- a new ingredient
# (M5.3) adds a product, never a nutrient. Read once at import time rather
# than the real Formulation.nutrients so this module doesn't need a
# Formulation just to know its own column set.
NUTRIENTS = store.load_spec(paths.data_dir())["nutrients"]

# Shared "ppm in solution" precision, one tier per nutrient -- used by both
# Ingredients' water-composition column (a source's raw analysis) and
# Contributions' per-nutrient column (a product's dosed contribution to the
# final mix). The two used to diverge (issue #91's close, 2026-09-13,
# accepted it as a deliberate non-unification; reversed here at the user's
# request, 2026-09-14): unified so a given nutrient reads the same decimal
# count as raw ppm everywhere it's shown as raw ppm. Not used by
# nutrient_fmt() (panels/nutrients.py), which stays a separate,
# independently-verified table for the Nutrients tab's target bands and
# Ingredients' own `rate` column.
PPM_DECIMALS = {
    **dict.fromkeys(("Ca", "Mg", "S", "Si", "Na", "HCO3", "Cl"), 0),
    **dict.fromkeys(("Urea", "K2O", "K"), 1),
    **dict.fromkeys(("NH4", "NO3", "N", "P2O5", "P"), 2),
    **dict.fromkeys(("B", "Fe", "Mn", "Zn"), 3),
    **dict.fromkeys(("Co", "Cu", "Mo"), 4),
}


def ppm_fmt(nutrient: str | None, default: int = 3) -> str:
    """Format string for one nutrient's raw-ppm precision (PPM_DECIMALS).
    All 22 real nutrients have an entry; `default` only matters for a
    future nutrient with none."""
    return "{:." + str(PPM_DECIMALS.get(nutrient, default)) + "f}"


def nutrient_column(
    nutrient: str, *, get: Callable[[Any], float],
    group: str, fmt: str | Callable[[Any], str],
    tone: str | Callable[[Any], str] = "output",
    tooltip: Callable[[Any], str] | None = None,
    live: bool = False, visible: bool = True, key_prefix: str = "n",
) -> ColumnSpec:
    """One nutrient's `ColumnSpec`, shared shape for every per-nutrient
    grid column in the app. `key_prefix` keeps Contributions' "n_<nutrient>"
    and Ingredients' composition columns from colliding if a panel ever
    registers both against the same underlying key namespace."""
    return ColumnSpec(
        key=f"{key_prefix}_{nutrient}", title=nutrient, group=group,
        fmt=fmt, tone=tone, live=live, visible=visible,
        get=get, tooltip=tooltip)
