"""Translate NPK parameter names at the unchanged workbook boundary.

Python's current N:P2O5 and K2O:N controls have chemical names.  The
legacy workbook keeps its historical defined names, including ``_New``;
only import/export code should need to know that vocabulary.  The old NPK
score section is retired outright rather than accepted as a Python alias.
"""
from __future__ import annotations


# Excel defined name -> canonical Python parameter.  These are deliberately
# limited to the active NPK block (TEST rows 121-127).
WORKBOOK_TO_PYTHON = {
    "N_Ratio_New": "NPK_Ratio_N",
    "P_Ideal_Ratio_New": "N_P2O5_Ideal_Ratio",
    "P_Ratio_W_New": "N_P2O5_Ratio_W",
    "K_Ideal_Ratio_New": "K2O_N_Ideal_Ratio",
    "K_Ideal_Ratio_W_New": "K2O_N_Ideal_Ratio_W",
    "K_Ratio_Min_New": "K2O_N_Ratio_Min",
    "K_Ratio_Max_New": "K2O_N_Ratio_Max",
    "K_Ratio_W_New": "K2O_N_Ratio_W",
}

# The former TEST rows 77-80 have no Python counterpart.  Keeping this set
# at the workbook boundary prevents a future guarded extraction from adding
# their dead controls back to defaults/overrides.
RETIRED_WORKBOOK_PARAMETERS = frozenset({
    "N_Ratio",
    "P_Ratio",
    "P_Ratio_W",
    "K_Ratio",
    "K_Ratio_Min",
    "K_Ratio_Max",
    "K_Ideal_Ratio_W",
    "K_Ratio_W",
})

PYTHON_TO_WORKBOOK = {python: workbook
                      for workbook, python in WORKBOOK_TO_PYTHON.items()}

# These inputs belong to a recipe/default layer, never the frozen computed
# scalar baseline.  `extract.py` still needs them while extracting DATA, but
# must skip them when rebuilding data/scalars.json.
DEFAULT_ONLY_PARAMETERS = frozenset(WORKBOOK_TO_PYTHON.values())


def python_parameter_name(workbook_name: str | None) -> str | None:
    """Return the canonical Python name, or None for a retired workbook key."""
    if not workbook_name or workbook_name in RETIRED_WORKBOOK_PARAMETERS:
        return None
    return WORKBOOK_TO_PYTHON.get(workbook_name, workbook_name)


def workbook_parameter_name(python_name: str) -> str:
    """Return the workbook defined name for a canonical Python parameter."""
    return PYTHON_TO_WORKBOOK.get(python_name, python_name)
