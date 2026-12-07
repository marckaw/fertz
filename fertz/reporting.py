"""
Result-level warnings and reservoir guidance shared by the GUI and the mixing
sheet (issue #182).

Two reports, both text-only (nothing here scores):

- `conflict_text`: a nutrient whose floor, scaled with N_Abs, exceeds its own
  maximum, so the maximum clips the floor. Replaced the score's conflict
  nudge (`nudge.conflict.*`, removed in #182): it read settings only, never
  steered a dose, and is better shown as a warning.
- `dump_point` / `dump_point_text`: for a recirculating reservoir topped off
  with RO or half-strength feed, how many reservoir volumes of top-off
  before the root-zone Na or Cl maximum is reached. Zero uptake is assumed
  (no uptake model; #182), which is the conservative case.
"""

from __future__ import annotations

from typing import Mapping

ION_LIMITS = ("Na", "Cl")
LIQUIDS = ("RO", "feed")
BASES = ("high", "avg")

RULE_TEXT = (
    "No EC meter: top off with RO for unrooted cuttings, half-strength feed "
    "once rooted. With a meter: RO if reservoir EC is above the start EC, "
    "feed if below. Keep reservoir pH 5.5-6.2.")

CONFLICT_TOOLTIP = (
    "A nutrient floor scales with N_Abs (floor = value at N_Min x "
    "N_Abs / N_Min) and its maximum caps it. Where the cap is lower than "
    "the scaled floor, the cap wins and the floor shown here is not "
    "reachable: raise the maximum or lower N_Abs. Reported only; the score "
    "does not include it (issue #182).")

DUMP_TOOLTIP = (
    "Reservoir volumes of top-off before the root-zone Na or Cl maximum "
    "(Na_Max, Cl_Max; not Drain-scaled) is reached. Zero plant uptake of "
    "Na and Cl is assumed, so this is the conservative figure. T = min over "
    "Na, Cl of (max - feed) / (ion in the top-off liquid). RO = the RO "
    "water product; half-strength feed = (feed + RO) / 2. Headline uses "
    "the high-water analysis, the bracket the average water. No uptake "
    "model for other nutrients (issue #182).")


def conflict_list(entries) -> list[dict]:
    """Normalize `Result.conflicts` entries (already dicts) to a list."""
    return [dict(entry) for entry in entries or ()]


def conflict_text(conflicts) -> str:
    """One line: 'Floor clipped by its max: Si (needs 30.0, max 20.0), ...'.
    Empty string when there is none."""
    entries = conflict_list(conflicts)
    if not entries:
        return ""
    parts = [
        f"{entry['nutrient']} (needs {entry['scaled_min']:.3g}, "
        f"max {entry['ceiling']:.3g})" for entry in entries]
    return "Floor clipped by its max: " + ", ".join(parts)


def _limit(maximum: float | None, feed: float, liquid_ppm: float | None):
    """Volumes of a liquid before one ion reaches its maximum, or None when
    this ion gives no limit (no maximum, or the liquid carries none)."""
    if maximum is None or liquid_ppm is None or liquid_ppm <= 0:
        return None
    if feed >= maximum:
        return 0.0
    return (maximum - feed) / liquid_ppm


def _binding(candidates: Mapping[str, float | None]):
    """(T, ion) with the smallest T over the ions that give a limit; (None,
    None) when no ion does. Ties keep the earlier ion (Na)."""
    best = None
    for ion in ION_LIMITS:
        value = candidates.get(ion)
        if value is None:
            continue
        if best is None or value < best[0]:
            best = (value, ion)
    return best if best else (None, None)


def dump_point(ppm: Mapping[str, float], ppm_high: Mapping[str, float],
               ro: Mapping[str, float], ro_high: Mapping[str, float],
               maxima: Mapping[str, float | None]) -> dict:
    """Reservoir volumes of top-off before Na or Cl reaches its maximum.

    `ppm` / `ppm_high`: the delivered feed (average / high water), `ro` /
    `ro_high`: the RO water product's composition (average / high),
    `maxima`: the root-zone `Na_Max` / `Cl_Max` as {"Na":.., "Cl":..} (not
    Drain-scaled). Returns {basis: {liquid: {"T": float | None, "ion":
    str | None}}} for basis in high/avg and liquid in RO/feed, where
    "feed" is half-strength feed, (feed + RO) / 2. T = 0 when the feed is
    already at the maximum; None when no ion gives a limit.
    """
    sources = {"high": (ppm_high, ro_high), "avg": (ppm, ro)}
    out: dict[str, dict[str, dict]] = {}
    for basis, (feed, water) in sources.items():
        per_liquid: dict[str, dict] = {}
        for liquid in LIQUIDS:
            candidates = {}
            for ion in ION_LIMITS:
                feed_ion = float(feed.get(ion, 0.0))
                ro_ion = float(water.get(ion, 0.0))
                liquid_ppm = (ro_ion if liquid == "RO"
                              else (feed_ion + ro_ion) / 2)
                candidates[ion] = _limit(maxima.get(ion), feed_ion, liquid_ppm)
            value, ion = _binding(candidates)
            per_liquid[liquid] = {"T": value, "ion": ion}
        out[basis] = per_liquid
    return out


def _volumes(value) -> str:
    return "no limit" if value is None else f"{value:.1f}"


def dump_point_text(point: Mapping | None) -> str:
    """Line for the Ratios panel and the mixing sheet, without the rule."""
    if not point:
        return ""
    high, avg = point["high"], point["avg"]
    ions = {high[liquid]["ion"] for liquid in LIQUIDS} - {None}
    if len(ions) <= 1:
        binds = f"{next(iter(ions))} binds" if ions else "no ion limit"
    else:
        binds = (f"RO: {high['RO']['ion']} binds, "
                 f"feed: {high['feed']['ion']} binds")
    return (
        f"Dump after {_volumes(high['RO']['T'])} reservoir volumes of RO "
        f"top-off or {_volumes(high['feed']['T'])} of half-strength feed "
        f"(high water; avg {_volumes(avg['RO']['T'])} / "
        f"{_volumes(avg['feed']['T'])}); {binds}")


def reservoir_lines(point: Mapping | None) -> list[str]:
    """The dump-point line and the top-off rule, or [] when not reported."""
    return [dump_point_text(point), RULE_TEXT] if point else []


__all__ = [
    "RULE_TEXT", "CONFLICT_TOOLTIP", "DUMP_TOOLTIP", "conflict_text",
    "conflict_list", "dump_point", "dump_point_text", "reservoir_lines",
]
