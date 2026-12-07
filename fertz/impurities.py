"""Trace-contaminant (impurity metal) data per product (issue #216).

A product record may carry an `impurities` block: measured or analog mg/kg of
the product as dosed for the panel metals (WSDA registrant values from #213).
It is separate from `composition` (label / dry spec, #198) and from
`composition_evidence`. It has no solver or scoring effect except Zn and Mo
(`BAND_ELEMENTS`): an unlabelled Zn or Mo figure enters the nutrient band
*high* end only (`band_high`, folded in `Formulation._add_dosed`/`_add_acids`);
a labelled one with an exact-brand registrant value is a
`composition_evidence` assay instead (#198 stretch rule), and a labelled analog
is display data only.

Schema (mg/kg of the product as dosed; one block per record)::

    "impurities": {
      "analog": true, "analog_n": 6, "analog_term": "Potassium Nitrate",
      "gaps": ["Na4EDTA (Dow tetrasodium EDTA): no product record, no data"],
      "metals": {
        "As": {"high": 10.0, "low": 0.5},
        "Cd": {"high": 1.0, "limit": true, "low": 0.0},
        "Al": {"status": "no_data"}},
      "note": "...", "source": "docs/sources/..."}

Entry keys: `low`, `high` (numbers), `limit` (`high` is a reporting limit),
`source` (overrides the block's), `status` (`no_data`; `non_detect` = not
detected, limit unknown; `in_composition` = waters only, already modelled). An
entry has numbers or a status, not both. Every `PANEL` metal needs an entry.
`delivered` and `describe` are display only; the solver never calls them.

Display caps (#218): `data/trace_caps.json` carries a sourced reference cap per
panel metal (`parse_caps`); a Trace row's High end at or above
`amber_fraction` of its cap turns amber. Co is not a target: its Trace row
totals every source (labelled products and waters from the model's own
per-product ppm, plus unlabelled impurity Co).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

PANEL = ("As", "Cd", "Co", "Hg", "Mo", "Ni", "Pb", "Se", "Zn", "Al")
BAND_ELEMENTS = ("Mo", "Zn")
STATUSES = ("no_data", "non_detect", "in_composition")
_BLOCK_KEYS = {"analog", "analog_n", "analog_term", "gaps", "metals", "note",
               "source"}
_ENTRY_KEYS = {"low", "high", "limit", "source", "status"}
_MG_PER_KG_TO_FRACTION = 1.0e-6


@dataclass(frozen=True)
class Entry:
    """One metal's figure for one product (mg/kg as dosed)."""

    low: float | None = None
    high: float | None = None
    limit: bool = False
    source: str | None = None
    status: str | None = None

    @property
    def has_numbers(self) -> bool:
        return self.status is None


@dataclass(frozen=True)
class ImpurityRecord:
    metals: Mapping[str, Entry]
    analog: bool = False
    analog_n: int | None = None
    analog_term: str | None = None
    gaps: tuple[str, ...] = ()
    note: str = ""
    source: str = ""


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Cap:
    """One metal's display cap (ug/L). `ug_l` None = no cap shown."""

    ug_l: float | None = None
    basis: str | None = None
    source: str | None = None
    note: str = ""

    @property
    def drinking_water(self) -> bool:
        return bool(self.basis) and "drinking water" in self.basis


@dataclass(frozen=True)
class Caps:
    amber_fraction: float = 0.5
    metals: Mapping[str, Cap] = field(default_factory=dict)

    def get(self, metal: str) -> Cap:
        return self.metals.get(metal, Cap())


def parse_caps(raw: dict | None) -> Caps:
    """Validate `data/trace_caps.json`; empty Caps when `raw` is None."""
    if raw is None:
        return Caps()

    def fail(message: str):
        raise ValueError(f"trace_caps {message}")

    fraction = raw.get("amber_fraction")
    if not _number(fraction) or not 0 < fraction <= 1:
        fail("amber_fraction must be a number in (0, 1]")
    metals_raw = raw.get("metals")
    if not isinstance(metals_raw, dict) or set(metals_raw) != set(PANEL):
        fail(f"metals must name exactly the panel {PANEL}")
    metals: dict[str, Cap] = {}
    for metal, entry in metals_raw.items():
        if not isinstance(entry, dict):
            fail(f"{metal} must be an object")
        unknown = set(entry) - {"cap_ug_l", "basis", "source", "note"}
        if unknown:
            fail(f"{metal} has unknown key(s) {sorted(unknown)}")
        cap = entry.get("cap_ug_l")
        if cap is not None and (not _number(cap) or cap <= 0):
            fail(f"{metal} cap_ug_l must be a positive number or null")
        if cap is not None and not (entry.get("basis") and entry.get("source")):
            fail(f"{metal} has a cap without a basis and source")
        metals[metal] = Cap(ug_l=None if cap is None else float(cap),
                            basis=entry.get("basis"),
                            source=entry.get("source"),
                            note=str(entry.get("note") or ""))
    return Caps(amber_fraction=float(fraction), metals=metals)


def parse(name: str, record: dict) -> ImpurityRecord | None:
    """Validate one product record's `impurities` block; None when absent.

    `record` is the whole product dict: waters, labelled elements and
    `in_composition` are checked against its `kind` and `composition`."""
    raw = record.get("impurities")
    if raw is None:
        return None

    def fail(message: str):
        raise ValueError(f"{name}: impurities {message}")

    if not isinstance(raw, dict):
        fail("must be an object")
    unknown = set(raw) - _BLOCK_KEYS
    if unknown:
        fail(f"has unknown key(s) {sorted(unknown)}")
    metals_raw = raw.get("metals")
    if not isinstance(metals_raw, dict):
        fail("needs a metals object")
    outside = set(metals_raw) - set(PANEL)
    if outside:
        fail(f"names metal(s) outside the panel: {sorted(outside)}")
    missing = [metal for metal in PANEL if metal not in metals_raw]
    if missing:
        fail(f"misses panel metal(s) {missing}")
    is_water = record.get("kind") == "water"
    composition = record.get("composition") or {}
    metals: dict[str, Entry] = {}
    for metal in PANEL:
        entry = metals_raw[metal]
        if not isinstance(entry, dict):
            fail(f"{metal} must be an object")
        unknown = set(entry) - _ENTRY_KEYS
        if unknown:
            fail(f"{metal} has unknown key(s) {sorted(unknown)}")
        status = entry.get("status")
        numbers = [key for key in ("low", "high") if key in entry]
        if status is not None:
            if numbers or entry.get("limit"):
                fail(f"{metal} has numbers and a status")
            if status not in STATUSES:
                fail(f"{metal} status {status!r} is not one of {STATUSES}")
            if status == "in_composition":
                if not is_water:
                    fail(f"{metal} in_composition is for waters only")
                if not composition.get(metal):
                    fail(f"{metal} in_composition but the composition "
                         "lacks it")
            metals[metal] = Entry(status=status, source=entry.get("source"))
            continue
        if len(numbers) != 2 or not all(_number(entry[key])
                                        for key in numbers):
            fail(f"{metal} needs numeric low and high, or a status")
        low, high = float(entry["low"]), float(entry["high"])
        if low < 0 or high < 0:
            fail(f"{metal} has a negative value")
        if low > high:
            fail(f"{metal} has low > high")
        if is_water:
            fail(f"{metal} has numbers on a water (no mg/kg basis)")
        metals[metal] = Entry(low=low, high=high,
                              limit=bool(entry.get("limit")),
                              source=entry.get("source"))
    analog = bool(raw.get("analog"))
    if analog and not raw.get("analog_term"):
        fail("is analog with no analog_term")
    analog_n = raw.get("analog_n")
    if analog_n is not None and (not isinstance(analog_n, int)
                                 or isinstance(analog_n, bool)
                                 or analog_n < 1):
        fail("analog_n must be a positive integer")
    gaps = raw.get("gaps") or []
    if not isinstance(gaps, list) or not all(isinstance(g, str)
                                             for g in gaps):
        fail("gaps must be a list of strings")
    return ImpurityRecord(
        metals=metals, analog=analog, analog_n=analog_n,
        analog_term=raw.get("analog_term"), gaps=tuple(gaps),
        note=str(raw.get("note") or ""), source=str(raw.get("source") or ""))


def band_high(record: ImpurityRecord | None,
              label: Mapping[str, float]) -> dict[str, float]:
    """Mass fraction (mg/kg x 1e-6) of each Zn / Mo entry with numbers whose
    element the label lacks or holds at 0; empty otherwise. These enter the
    nutrient band's high end only."""
    if record is None:
        return {}
    out: dict[str, float] = {}
    for element in BAND_ELEMENTS:
        entry = record.metals.get(element)
        if entry is None or not entry.has_numbers or label.get(element):
            continue
        if entry.high:
            out[element] = float(f"{entry.high * _MG_PER_KG_TO_FRACTION:.12g}")
    return out


# --------------------------------------------------------------------------
# Display: delivered ug/L and per-product tooltip text
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Contribution:
    product: str
    low: float          # ug/L
    high: float         # ug/L
    analog: bool
    analog_n: int | None
    kind: str = "impurity"   # "impurity" | "label" | "water" (modelled Co)


@dataclass
class MetalReport:
    metal: str
    low: float = 0.0    # ug/L, products only
    high: float = 0.0
    contributions: list[Contribution] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    cap: Cap = field(default_factory=Cap)
    amber_fraction: float = 0.5

    @property
    def has_data(self) -> bool:
        return bool(self.contributions)

    @property
    def cap_fraction(self) -> float | None:
        """High end over the cap; None without a cap or data."""
        if self.cap.ug_l is None or not self.has_data:
            return None
        return self.high / self.cap.ug_l

    @property
    def amber(self) -> bool:
        fraction = self.cap_fraction
        return fraction is not None and fraction >= self.amber_fraction

    @property
    def any_analog(self) -> bool:
        return any(c.analog for c in self.contributions)


@dataclass
class TraceReport:
    """Delivered trace metals: products' impurity figures (mg/kg), plus, for
    Co only, the modelled labelled-product and water Co. Waters carry no
    mg/kg basis, so no other metal counts them. Display data; the solver never
    reads it."""

    metals: dict[str, MetalReport]


def dose_mass_mg(product, dose: float) -> float | None:
    """The dose's product mass in mg, or None for a unit with no mass basis."""
    if product.kind == "acid" and product.acid_stock:
        density = product.acid_stock["density"]["g_ml"]
        return dose * density * 1000.0
    if product.unit == "mg":
        return dose
    if product.unit == "mL":
        return dose * (product.density_g_ml or 1.0) * 1000.0
    return None


def delivered(products, doses: Mapping[str, float],
              final_litres: float, result=None,
              caps: Caps | None = None) -> TraceReport:
    """Per metal, per dosed product, low/high ug/L, plus totals and gaps.

    A metal the product's label carries (Zn, Mo, Co) is skipped for that
    product's impurity figure: Zn and Mo are in the nutrient table, Co is
    added from `result` instead (below). Dosed products with no block, the
    Na4EDTA share of chelate stocks and `no_data` entries are listed as gaps.

    With `result` (a breakdown evaluation), Co also totals the labelled Co of
    dosed products and of waters from the model's own per-product ppm
    (`contributions_low` / `contributions_high`: water at its share of the
    final volume, low from the low-water aggregate, high from the high-water
    one). A water entry `non_detect` with no limit is a gap on that metal.
    `caps` attaches each metal's display cap.
    """
    caps = caps or Caps()
    report = {metal: MetalReport(metal, cap=caps.get(metal),
                                 amber_fraction=caps.amber_fraction)
              for metal in PANEL}
    for product in products:
        dose = doses.get(product.name) or 0.0
        if dose <= 0 or product.kind == "water":
            continue
        mass_mg = dose_mass_mg(product, dose)
        if mass_mg is None:
            continue
        record = product.impurities
        if record is None:
            for metal in PANEL:
                report[metal].gaps.append(f"{product.name}: no impurity data")
            continue
        for gap in record.gaps:
            for metal in PANEL:
                report[metal].gaps.append(f"{product.name}: {gap}")
        for metal in PANEL:
            entry = record.metals[metal]
            # a labelled metal is counted elsewhere (nutrient table; Co from
            # `result`), so its impurity entry is neither added nor a gap
            if product.label_composition.get(metal):
                continue
            if not entry.has_numbers:
                if entry.status == "no_data":
                    report[metal].gaps.append(
                        f"{product.name}: no data")
                continue
            scale = mass_mg * 1.0e-3 / final_litres
            low, high = entry.low * scale, entry.high * scale
            item = report[metal]
            item.low += low
            item.high += high
            item.contributions.append(Contribution(
                product.name, low, high, record.analog, record.analog_n))
    if result is not None:
        _add_modelled_co(report, products, result)
    for item in report.values():
        item.contributions.sort(key=lambda c: c.high, reverse=True)
    return TraceReport(report)


MODELLED_CO_TOTAL = "labelled products and waters (no per-source split)"


def _add_modelled_co(report: dict, products, result) -> None:
    """Add Co from the model's own totals and list dosed waters' non-detects
    as gaps (#218). The total is `ppm_low/high["Co"]`, which every Result
    carries; the per-source list needs a breakdown evaluation (a live-solve
    tick has none, so it shows one lumped entry)."""
    item = report["Co"]
    low = (result.ppm_low.get("Co") or 0.0) * 1000.0
    high = (result.ppm_high.get("Co") or 0.0) * 1000.0
    item.low += low
    item.high += high
    low_by, high_by = result.contributions_low, result.contributions_high
    if low_by is None or high_by is None:
        if low or high:
            item.contributions.append(Contribution(
                MODELLED_CO_TOTAL, low, high, False, None, "label"))
    else:
        kinds = {p.name: p for p in products}
        for name in sorted(set(low_by) | set(high_by)):
            c_low = (low_by.get(name) or {}).get("Co", 0.0) * 1000.0
            c_high = (high_by.get(name) or {}).get("Co", 0.0) * 1000.0
            if not (c_low or c_high):
                continue
            product = kinds.get(name)
            kind = ("water" if product is not None and product.kind == "water"
                    else "label")
            item.contributions.append(
                Contribution(name, c_low, c_high, False, None, kind))
    for product in products:
        if product.kind != "water" or not (result.doses.get(product.name) or 0) > 0:
            continue
        record = product.impurities
        if record is None:
            continue
        for metal in PANEL:
            if record.metals[metal].status == "non_detect":
                report[metal].gaps.append(
                    f"{product.name}: non-detect, reporting limit unknown "
                    "(adds nothing)")


def _entry_text(entry: Entry) -> str:
    if entry.status == "no_data":
        return "no data"
    if entry.status == "non_detect":
        return "non-detect, limit unknown"
    if entry.status == "in_composition":
        return "in the nutrient table"
    if entry.limit:
        return (f"<{entry.high:g}" if not entry.low
                else f"{entry.low:g} to <{entry.high:g}")
    if entry.low == entry.high:
        return f"{entry.high:g}"
    return f"{entry.low:g}-{entry.high:g}"


def describe(product) -> str:
    """Tooltip text: one line per panel metal (mg/kg as dosed, `<` = reporting
    limit), then source, analog n and term, and gaps."""
    record = product.impurities
    if record is None:
        return ""
    lines = [f"Trace contaminants, mg/kg as dosed ({product.name})"]
    for metal in PANEL:
        entry = record.metals[metal]
        text = _entry_text(entry)
        if entry.source:
            text += f" [{entry.source}]"
        lines.append(f"  {metal}: {text}")
    if record.analog:
        lines.append(
            f"ANALOG ({record.analog_n} registrant(s), "
            f"{record.analog_term}): this brand is not measured")
    if record.source:
        lines.append(f"Source: {record.source}")
    if record.note:
        lines.append(record.note)
    for gap in record.gaps:
        lines.append(f"Gap: {gap}")
    return "\n".join(lines)
