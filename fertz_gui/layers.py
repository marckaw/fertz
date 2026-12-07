"""GUI presentation of override layers currently available on disk.

Recipe resolution and persistence are domain APIs owned by ``fertz.recipes``.
This module deliberately contains only the GUI-specific discovery and display
ordering that a layer picker needs.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["discover_layers"]

# Layer application order when more than one raw layer is checked. Anything
# found on disk but not named here is appended alphabetically, so a new
# override file shows up without a code change.
PREFERRED_ORDER = ["LEAFY", "SUCCZ", "60", "100", "ACID", "XTRAZ"]


def discover_layers(data_dir: str) -> tuple[list[str], list[str]]:
    """(regular layers in preferred order, *-SOLVED layers)."""
    override_dir = Path(data_dir) / "overrides"
    names = sorted(p.stem for p in override_dir.glob("*.json"))
    solved = [n for n in names if n.endswith("SOLVED")]
    regular = [n for n in names if n not in solved]
    ordered = [n for n in PREFERRED_ORDER if n in regular]
    ordered += [n for n in regular if n not in ordered]
    return ordered, sorted(solved)
