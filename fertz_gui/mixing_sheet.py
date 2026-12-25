"""
M7.5, reduced by #226: the data side of EXPORT. The physical-mixing sheet is
rendered by plantz from the posted snapshot (fertz no longer renders HTML or
writes a file; #223 closed with that).

Pure functions, no Qt: app.py's EXPORT handler gathers `rows`/session state
and calls these; testable without a display.

M14.2: mixing_category/mixing_sort_key give the physical mixing order the
user asked for -- buffers, then Silicon, then acid, then trace, then liquid,
then solid (Ca-bearing last), with base water first and supplementary/extra
water last. app.py's _mixing_rows computes the key per product (while it still
has the real Product, before stripping down to the name/qty/unit dict) and
sorts by it.
"""

from __future__ import annotations

from fertz import reporting
from fertz.model import Product


def mixing_category(product: Product) -> int:
    """Physical mixing-order bucket for the EXPORT mixing sheet -- lower
    sorts first. Every check is identity/composition-based, never a row
    number or index (rows drift as the sheet/data tree change): base vs.
    supplementary water reads Product.is_base_water/is_supplemental_water
    directly (issue #85's data-driven flags, replacing the old hardcoded
    BASE_WATER_PRODUCTS/EXTRA_WATER_PRODUCTS name-sets this docstring used
    to cite -- a water eligible for both roles, like RO H2O today, expands
    into two Products at Formulation build time, one tagged each way);
    Silicon is "carries an Si composition entry" rather than naming Agsil
    16H/Si Tech, so a future silicon product classifies correctly with no
    list to update."""
    if product.is_base_water:
        return 0
    if product.is_supplemental_water:
        return 7
    if product.kind == "buffer":
        return 1
    if product.composition.get("Si", 0) > 0:
        return 2
    if product.kind == "acid":
        return 3
    if product.is_trace:
        return 4
    if product.is_liquid:
        return 5
    return 6  # solid


def mixing_sort_key(product: Product, dose: float) -> tuple:
    """Sort key for one active row in the exported mixing sheet: category
    (mixing_category), then Ca-bearing pushed last within the Solid
    category only, then dose descending (the pre-M14.2 tiebreak)."""
    category = mixing_category(product)
    is_calcium_solid = category == 6 and product.composition.get("Ca", 0.0) > 0
    return (category, is_calcium_solid, -dose)


def result_notes(result) -> list[str]:
    """Issue #182: the note paragraphs a result adds under the EC line --
    the clipped-floor warning, then (HYDRO, `Reservoir_Report` 1) the
    reservoir dump point and the top-off rule. Empty when neither applies."""
    notes = []
    text = reporting.conflict_text(result.conflicts)
    if text:
        notes.append(text)
    notes.extend(reporting.reservoir_lines(result.dump_point))
    return notes


def render_snapshot_json(session) -> dict:
    """
    A full point-in-time record for the user's own reference -- distinct in
    purpose from a `-SOLVED` override layer (this is never read back by
    `fertz/`, and carries the resolved parameter table, not just
    proportions).

    `session` only needs `.chain`/`.formulation`/`.snapshot` -- a real
    Session satisfies this, and so does anything duck-typed the same way
    for a test.

    "gallons"/"pH" below read the resolved parameter table (M12.3 --
    session.gallons/pH, a separate stale float, no longer exists), so
    they're always the same value the Parameters panel itself shows.
    """
    formulation = session.formulation
    result = session.snapshot.result
    parameters = formulation.parameters()
    return {
        "chain": list(session.chain),
        "gallons": parameters.get("Gallons"),
        "pH": parameters.get("pH"),
        "parameters": dict(parameters),
        "result": {
            "doses": dict(result.doses),
            "proportions": dict(result.proportions),
            "quality": result.quality,
            "model": result.model,
            "score": result.score,
            # Issue #198: what data/batch_log.json entries are compared to.
            "demand_band": dict(result.demand_band),
            "acid_dose_band": {name: {k: v for k, v in band.items()
                                      if k != "shares"}
                               for name, band in result.acid_dose_band.items()},
            "acid_dose_stages": list(result.acid_dose_stages),
        },
    }
