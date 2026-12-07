"""
Registers every panel by importing it.

Explicit and ordered, not a directory scan: import order has no effect on
display order (PanelSpec.order controls that), but an explicit list is
greppable and survives being frozen into a single-file build later. Adding a
panel is: write the module, add one line here.
"""

from __future__ import annotations

from . import (contributions, doses, ingredient_editor, ingredients,  # noqa: F401
              log, notes, nutrients, parameters, ph_model, ratios, score,
              toxic)
