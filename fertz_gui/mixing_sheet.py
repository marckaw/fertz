"""
M7.5: EXPORT -- the physical-mixing reference the user currently keeps in
Google Sheets, opened on his phone, during an actual mix.

Pure functions, no Qt: app.py's EXPORT handler gathers `rows`/session state
and calls these; testable without a display. Decided via AskUserQuestion
during M7's planning (see ~/.claude/plans/checkbox-ladder-tidepool.md's
M7.5 section for the full trail) -- rejected alternatives were a LAN web
server + QR code (more moving parts than the problem needs) and pushing to
Google Sheets via its API (keeps a cloud dependency the user didn't ask to
keep). What he asked for: "self-contained html file, and a full .json
snapshot of all recipe parameters at that time."

render_mixing_html produces one self-contained .html file -- no CDN, no
server, no network call of any kind, so it opens from a phone's browser
fully offline once it's been moved there by whatever means the user already
uses (a cloud-synced folder, email, AirDrop, ...).

M14.2: mixing_category/mixing_sort_key replace the old dose-descending-only
order with the physical mixing order the user asked for -- buffers, then
Silicon, then acid, then trace, then liquid, then solid (Ca-bearing last),
with base water first and supplementary/extra water last. app.py's
_mixing_rows computes the key per product (while it still has the real
Product, before stripping down to the name/qty/unit dict these functions'
caller-facing `rows` shape uses) and sorts by it.
"""

from __future__ import annotations

import html
import json
from typing import Any

from fertz import ions, reporting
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


STAGE_PH_COLUMNS = (("fresh", "predicted_pH_fresh"),
                    ("rested", "predicted_pH"),
                    ("air", "predicted_pH_air"))
"""Issue #203: one predicted pH per CO2-exchange state, in reading order."""


def _stage_rows_html(stages: list[dict[str, Any]], offset: int) -> str:
    """Issue #198's staged acid additions, one tickable row per stage."""
    out = []
    for i, stage in enumerate(stages):
        adds = "".join(
            f'<div class="stage-add" data-qty="{float(qty)}" '
            f'data-name="{html.escape(str(name))}"></div>'
            for name, qty in stage["add"].items())
        pH_cells = "".join(
            f'<td class="ph {name}">'
            f'{"?" if stage.get(key) is None else f"{stage[key]:.2f}"}</td>'
            for name, key in STAGE_PH_COLUMNS)
        out.append(
            f'<tr class="stage">'
            f'<td><input type="checkbox" class="tick" data-key="{offset + i}">'
            f'</td><td class="name">{html.escape(str(stage["label"]))}</td>'
            f'<td class="adds">{adds}</td>'
            f'{pH_cells}</tr>')
    return "\n".join(out)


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


def render_mixing_html(rows: list[dict[str, Any]], title: str = "Mixing sheet",
                       stages: list[dict[str, Any]] | None = None,
                       ec: dict[str, float] | None = None,
                       notes: list[str] | None = None) -> str:
    """
    `rows`: [{"name": str, "common_name": str, "qty": float,
    "unit": str}, ...], already in the order they should be mixed
    (mixing_sort_key's category order, dose descending within each category
    -- the caller's convention, via app.py's _mixing_rows, not enforced
    here). `common_name` is optional for compatibility and renders blank when
    absent or null. An acid row may carry `band` {worst_low, worst_high,
    rss_low, rss_high} (issue #198), shown under its name and rescaled with
    the multiplier.

    `stages` (issue #198, `Result.acid_dose_stages`): staged acid additions
    -- the worst-case-low dose, then up to central, then increments each
    predicted to move pH by less than one 0.25 strip bin. They render as a
    second tickable table; amounts rescale with the multiplier, predicted pH
    does not (it is a concentration). Each stage shows three predicted pH
    values (issue #203): right after adding (no CO2 lost), after resting
    (the stage's `exchange_fraction`) and at air equilibrium.

    `ec` (issue #169, `Result.ec`: keys low/avg/high, mS/cm): the predicted
    EC line under the title. A concentration, so it does not rescale with
    the multiplier.

    `notes` (issue #182, `result_notes`): extra paragraphs under the EC line,
    one `<p class="note">` each.

    One checkbox + a live-rescaled Qty per row; a single multiplier field
    (default 1) rescales every row's displayed Qty client-side -- no
    re-solve, just arithmetic, for premixing a different batch size or
    concentrate. Checkbox state persists in localStorage keyed to this
    file's own title, so reopening the same file mid-mix (a phone browser
    tab closed and reopened) doesn't lose which boxes were already ticked.
    """
    body_rows = []
    for i, row in enumerate(rows):
        name = html.escape(str(row["name"]))
        common_name = html.escape(str(row.get("common_name") or ""))
        unit = html.escape(str(row.get("unit") or ""))
        qty = float(row["qty"])
        band = row.get("band")
        band_html = ""
        if band:
            band_html = (
                '<div class="band">worst '
                f'<span data-qty="{float(band["worst_low"])}"></span>–'
                f'<span data-qty="{float(band["worst_high"])}"></span>, RSS '
                f'<span data-qty="{float(band["rss_low"])}"></span>–'
                f'<span data-qty="{float(band["rss_high"])}"></span></div>')
        body_rows.append(
            f'<tr data-qty="{qty}">'
            f'<td><input type="checkbox" class="tick" data-key="{i}"></td>'
            f'<td class="name">{name}{band_html}</td>'
            f'<td class="common-name">{common_name}</td>'
            f'<td class="qty"></td>'
            f'<td class="unit">{unit}</td>'
            f'</tr>')
    rows_html = "\n".join(body_rows)
    stages_html = ""
    if stages:
        fraction = stages[0].get("exchange_fraction")
        rested = ("the model's CO2 exchange" if fraction is None
                  else f"{float(fraction):.0%} of the CO2 exchange")
        stages_html = f"""<h2>Acid staging</h2>
<p class="note">Add each stage, mix, read the strip. Compare the reading with
the column for when it was taken: <b>pH now</b> right after adding (no CO2
lost yet), <b>pH rested</b> after {rested} with air, <b>pH air</b> at full
air equilibrium. The target is the rested pH: a reading taken right after
adding should sit near <b>pH now</b>, well below the target. Do not stop
because a fresh reading shows the target. The resting time is unmeasured
(issue #149). Predicted pH is the central model's buffer curve --
provisional (issues #198, #203).</p>
<table class="stages">
<thead><tr>
<th aria-label="Done"></th><th>Stage</th><th>Add (mL)</th>
<th>pH now</th><th>pH rested</th><th>pH air</th>
</tr></thead>
<tbody>
{_stage_rows_html(stages, len(rows))}
</tbody>
</table>"""
    safe_title = html.escape(title)
    ec_html = (f'<p class="note ec">{html.escape(ions.ec_text(ec))}</p>\n'
               if ec else "")
    ec_html += "".join(f'<p class="note">{html.escape(str(note))}</p>\n'
                       for note in notes or ())
    store_key = json.dumps(f"mixing-sheet:{title}")
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; margin: 0;
          padding: 12px 12px 40px; background: #fafafa; color: #111; }}
  h1 {{ font-size: 1.1rem; margin: 0 0 12px; }}
  .multiplier {{ margin-bottom: 14px; font-size: 1.05rem; }}
  .multiplier input {{ font-size: 1.2rem; width: 5em; padding: 4px;
                        margin-left: 6px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 10px 6px; border-bottom: 1px solid #ddd;
            font-size: 1.05rem; vertical-align: middle; }}
  th {{ text-align: left; font-size: 0.9rem; color: #555; }}
  th.qty {{ text-align: right; }}
  td.qty {{ font-variant-numeric: tabular-nums; text-align: right;
            font-weight: 600; white-space: nowrap; }}
  tr.done td {{ color: #999; text-decoration: line-through; }}
  input.tick {{ width: 1.4em; height: 1.4em; }}
  h2 {{ font-size: 1rem; margin: 20px 0 6px; }}
  .band, .note {{ font-size: 0.85rem; color: #555; font-weight: normal; }}
  td.adds, td.ph {{ font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<h1>{safe_title}</h1>
{ec_html}<div class="multiplier">
  Multiplier: <input type="number" id="mult" value="1" step="any" min="0">
</div>
<table>
<thead><tr>
<th aria-label="Done"></th><th>Product</th><th>Common name</th>
<th class="qty">Qty</th><th>Unit</th>
</tr></thead>
<tbody>
{rows_html}
</tbody>
</table>
{stages_html}
<script>
(function() {{
  var storeKey = {store_key};
  var checks;
  try {{ checks = JSON.parse(localStorage.getItem(storeKey) || "{{}}"); }}
  catch (e) {{ checks = {{}}; }}

  function save() {{
    try {{ localStorage.setItem(storeKey, JSON.stringify(checks)); }}
    catch (e) {{ /* private browsing / storage blocked -- just don't persist */ }}
  }}

  function render() {{
    var mult = parseFloat(document.getElementById("mult").value);
    if (!isFinite(mult) || mult < 0) mult = 1;
    document.querySelectorAll("tr[data-qty]").forEach(function(tr) {{
      var qty = parseFloat(tr.getAttribute("data-qty"));
      tr.querySelector("td.qty").textContent = (qty * mult).toFixed(3);
    }});
    document.querySelectorAll(".band span[data-qty]").forEach(function(el) {{
      el.textContent = (parseFloat(el.getAttribute("data-qty")) * mult).toFixed(3);
    }});
    document.querySelectorAll(".stage-add").forEach(function(el) {{
      var qty = parseFloat(el.getAttribute("data-qty")) * mult;
      el.textContent = el.getAttribute("data-name") + " " + qty.toFixed(3);
    }});
    document.querySelectorAll("input.tick").forEach(function(box) {{
      box.checked = !!checks[box.getAttribute("data-key")];
      box.closest("tr").classList.toggle("done", box.checked);
    }});
  }}

  document.getElementById("mult").addEventListener("input", render);
  document.querySelectorAll("input.tick").forEach(function(box) {{
    box.addEventListener("change", function() {{
      checks[box.getAttribute("data-key")] = box.checked;
      box.closest("tr").classList.toggle("done", box.checked);
      save();
    }});
  }});

  render();
}})();
</script>
</body>
</html>
"""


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
