"""Read-only view of a product's #198/#201 composition evidence (issue #202).

`evidence_blocks` turns one product's record (`composition_evidence`,
`acid_stock.strength_range`) and its derived `Product` fields into plain
blocks the Ingredient editor renders; it never writes anything and takes no
Qt types, so the panel and the tests call the same code. `judgment` marks the
layers that are the user's observations or estimates rather than sourced figures
-- the same layers `data/annotations.json` paints dark amber.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from typing import Any

# Matches the dark-amber flag colour used by the grids (formatting.py's
# FLAG tones); kept as plain CSS here because this view is rich text.
JUDGMENT_COLOR = "#a8610a"

NUTRIENT_ORDER = ("N", "NH4", "NO3", "Urea", "P2O5", "P", "K2O", "K", "Ca",
                  "Mg", "S", "Si", "Na", "Cl", "HCO3", "B", "Fe", "Mn",
                  "Zn", "Cu", "Mo", "Co")


@dataclass
class EvidenceBlock:
    title: str
    lines: list[str] = field(default_factory=list)
    table: list[list[str]] = field(default_factory=list)
    judgment: bool = False


def has_evidence(spec: dict | None) -> bool:
    """Whether the editor shows an Evidence section for this record."""
    spec = spec or {}
    return bool(spec.get("composition_evidence")
                or (spec.get("acid_stock") or {}).get("strength_range"))


def _pct(value: float | None, digits: int = 5) -> str:
    return "—" if value is None else f"{value * 100:.{digits}g} %"


def _pair(pair: dict | None, scale: float = 1.0, unit: str = " %") -> str:
    if not pair:
        return "—"
    return f"{pair['low'] * scale:.5g}{unit} to {pair['high'] * scale:.5g}{unit}"


def _nutrients(keys) -> list[str]:
    rank = {name: i for i, name in enumerate(NUTRIENT_ORDER)}
    return sorted(keys, key=lambda k: (rank.get(k, len(rank)), k))


def evidence_blocks(product: Any, spec: dict,
                    stock_state: bool | None = None) -> list[EvidenceBlock]:
    """The blocks for `product` (a `fertz.model.Product`) and its record
    `spec`. `stock_state` is the resolved stock/powder state for a product
    with a stock layer (`Formulation.is_stock`)."""
    evidence = spec.get("composition_evidence") or {}
    blocks: list[EvidenceBlock] = []

    record_purity = spec.get("purity")
    effective = getattr(product, "purity", None)
    if evidence and isinstance(record_purity, (int, float)) \
            and effective is not None:
        block = EvidenceBlock("Purity")
        block.lines.append(
            f"Record purity {record_purity:.6g}; effective purity "
            f"{effective:.6g}"
            + (" (the dose ruler divides by it; dose x effective purity is "
               "the titratable active mass)." if effective != record_purity
               else "."))
        blocks.append(block)

    content = evidence.get("content")
    if content:
        block = EvidenceBlock("Content")
        basis = content.get("basis")
        block.lines.append(f"Basis: {basis}.")
        if basis == "spec":
            spec_block = content.get("spec") or {}
            assay = spec_block.get("assay")
            if assay:
                block.lines.append(
                    f"Spec assay {_pair(assay, 100)} (central: midpoint, "
                    "capped at the pure compound).")
            if spec_block.get("source"):
                block.lines.append(f"Source: {spec_block['source']}")
        elif basis == "prior":
            population = (content.get("prior") or {}).get("population")
            block.lines.append(f"Inspection population: {population}.")
        for assay in content.get("assays") or []:
            values = ", ".join(
                f"{k} {_pct(v)}" for k, v in
                sorted((assay.get("values") or {}).items()))
            block.lines.append(
                f"Assay {assay.get('sample', '?')} "
                f"({assay.get('year', 'year n/a')}; {assay.get('source')}): "
                f"{values}")
        for key, label in (("stoichiometric_floor", "Floor"),
                           ("stoichiometric_ceiling", "Ceiling")):
            bound = content.get(key) or {}
            if bound:
                block.lines.append(
                    f"Stoichiometric {label.lower()}: " + ", ".join(
                        f"{k} {_pct(v)}" for k, v in sorted(bound.items())))
        blocks.append(block)

    label = getattr(product, "label_composition", None) or {}
    central = getattr(product, "composition", None) or {}
    low = getattr(product, "composition_low", None)
    high = getattr(product, "composition_high", None)
    provenance = getattr(product, "range_provenance", None) or {}
    if evidence and label and low is not None and high is not None:
        block = EvidenceBlock("Composition: label, low / central / high")
        block.table.append(["Nutrient", "Label", "Low", "Central", "High",
                            "Provenance"])
        for nutrient in _nutrients(label):
            block.table.append([
                nutrient, _pct(label.get(nutrient)),
                _pct(low.get(nutrient)), _pct(central.get(nutrient)),
                _pct(high.get(nutrient)), provenance.get(nutrient, "")])
        blocks.append(block)

    water = evidence.get("water")
    if water:
        block = EvidenceBlock("Water", judgment=True)
        for kind in ("uptake", "efflorescence"):
            if kind in water:
                block.lines.append(
                    f"{kind.title()} {_pair(water[kind], 100)} (one-sided; "
                    "central uses the midpoint).")
        if water.get("observed"):
            block.lines.append(f"Observed: {water['observed']}")
        blocks.append(block)

    stock = evidence.get("stock")
    if stock:
        block = EvidenceBlock("Stock preparation", judgment=True)
        evaporation = stock.get("evaporation")
        block.lines.append(
            f"Weighing ±{_pct(stock.get('weighing_rel', 0.0))}, volume "
            f"±{_pct(stock.get('volume_rel', 0.0))}, evaporation "
            f"{_pair(evaporation, 100)}.")
        switch = getattr(product, "stock_parameter", None)
        if stock_state is not None:
            word = "stock solution" if stock_state else "powder"
            block.lines.append(
                f"Resolved state: {word}"
                + (f" ({switch} = {str(stock_state).lower()}; changing it "
                   "re-derives the composition)." if switch else "."))
        blocks.append(block)

    titration = evidence.get("titration")
    band = (getattr(product, "proton_band", None) or {}).get("species") or {}
    if titration or band:
        block = EvidenceBlock("Titration endpoints", judgment=True)
        endpoints = (titration or {}).get("reference_bound_protons") or {}
        paired = set((titration or {}).get("paired") or [])
        for species, ends in sorted(endpoints.items()):
            row = band.get(species) or {}
            block.lines.append(
                f"{species}: bound protons {ends['low']:.6g} to "
                f"{ends['high']:.6g}"
                + (f"; inventory x {row['low']:.5g} to {row['high']:.5g} "
                   f"(anchor {row.get('anchor')})" if row else "")
                + ("; paired: content and bound protons move together as "
                   "one dimension." if species in paired else "."))
        basis_text = (titration or {}).get("basis")
        if basis_text:
            block.lines.append(f"Basis: {basis_text}")
        if block.lines:
            blocks.append(block)

    strength = (spec.get("acid_stock") or {}).get("strength_range")
    if strength:
        block = EvidenceBlock("Acid strength range", judgment=True)
        block.lines.append(
            f"Relative strength {strength.get('rel_low', 0.0) * 100:+.4g} % "
            f"to {strength.get('rel_high', 0.0) * 100:+.4g} % around the "
            "assay.")
        block.lines.append(f"Basis: {strength.get('basis', '')}")
        blocks.append(block)

    if evidence.get("note"):
        blocks.append(EvidenceBlock("Note", [evidence["note"]]))
    return blocks


def render_html(blocks: list[EvidenceBlock]) -> str:
    """Rich text for a QLabel/QTextBrowser; judgment blocks use the grids'
    dark-amber colour."""
    parts = []
    for block in blocks:
        style = f' style="color:{JUDGMENT_COLOR}"' if block.judgment else ""
        parts.append(f"<p{style}><b>{escape(block.title)}"
                     + (" (judgment)" if block.judgment else "")
                     + "</b></p>")
        for line in block.lines:
            parts.append(f"<p{style}>{escape(line)}</p>")
        if block.table:
            rows = []
            for index, row in enumerate(block.table):
                tag = "th" if index == 0 else "td"
                rows.append("<tr>" + "".join(
                    f"<{tag} align=left>{escape(cell)}</{tag}>"
                    for cell in row) + "</tr>")
            parts.append('<table cellspacing="4">' + "".join(rows)
                         + "</table>")
    return "".join(parts)


def purity_tooltip(product: Any, spec: dict) -> str:
    """Tooltip for the Purity spin: record versus effective purity."""
    record = spec.get("purity")
    effective = getattr(product, "purity", None)
    provenance = getattr(product, "range_provenance", None) or {}
    if not spec.get("composition_evidence") or effective is None \
            or not isinstance(record, (int, float)):
        return ""
    reason = next(iter(provenance.values()), "")
    return (f"Record purity {record:.6g} (the figure in "
            f"products/*.json in the data folder). Effective purity is {effective:.6g}"
            + (f" because {reason}" if reason else "")
            + ". Edit the record JSON to change the evidence.")
