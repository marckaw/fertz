"""Evidence-layered ingredient composition (issue #198).

A product's `composition` is its label / dry spec and is never rewritten.
Assays, inspection priors, moisture and stock-preparation uncertainty live in
an optional `composition_evidence` block of the product record and are
derived here, once, when `Formulation._build_product` builds the Product.
`derive(raw, priors)` returns the central composition, its low/high range,
the effective purity, the (scaled) chemistry record, per-nutrient provenance
and the proton-band factors; a record without evidence comes back unchanged,
so every product without the block evaluates bit-identically.

Schema (all keys optional unless noted; fractions are mass fractions):

    "composition_evidence": {
      "content": {
        "basis": "assay" | "prior" | "spec",              # required
        "prior": {"population": "ky_specialty" | "ky_commodity"},
        "assays": [{"source", "sample", "year", "values": {nutrient: frac}}],
        "spec": {"assay": {"low", "high"}, "source"},
        "stoichiometric_floor": {nutrient: frac},       # blends only
        "stoichiometric_ceiling": {nutrient: frac}      # blends only
      },
      "titration": {                                    # blends only
        "reference_bound_protons": {species: {"low", "high"}},
        "anchors": {species: nutrient},
        "paired": [species],    # endpoints are the bound protons at the
                                # species' content low / high (one dimension)
        "basis": str
      },
      "water": {"uptake" | "efflorescence": {"low", "high"}, "observed": str},
      "stock": {"weighing_rel": x, "volume_rel": y,
                "evaporation": {"low", "high"}},
      "note": str
    }

Product classes. A *formula* product (a resolved `chemistry.molar_mass`, no
`blend_titration`) keeps `composition` as its central value and takes its
evidence as an effective purity, `purity x spec_c x f_c`: the dose ruler then
weighs more damp product while `dose x purity`, the titratable active mass,
is unchanged (#197 rule). Its range is composition x (s x f) / (s_c x f_c)
at each end; s is capped at the pure compound, purity x fraction x s <= 1
(`chemistry.fraction`, default 1). A *blend* (every other product) gets central/low/high =
label x r x f per nutrient, where r is the prior ratio (median / p10 / p90),
stretched to include every assay but never moved by one. `blend_titration`
species scale with their anchor nutrient's central r x f_c.

Ratios are computed on the element and shared by its oxide (#97: P2O5 is
re-derived from P with P2O5_TO_P, K2O from K); N forms share total N's ratio,
so NH4 + NO3 + Urea still sums to N. The uniform factor f is water x stock:
uptake u -> 1 - u, efflorescence e -> 1 / (1 - e), stock
(1 +/- weighing)(1 +/- volume)(1 + evaporation); each central uses the
midpoint of its own one-sided range.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import NoReturn, TypeGuard

PRIOR_POPULATIONS = ("ky_specialty", "ky_commodity")
CONTENT_BASES = ("assay", "prior", "spec")
N_FORMS = ("NH4", "NO3", "Urea")

# Which nutrient a composition key takes its prior/assay ratio from. Every
# other key is its own source.
_RATIO_SOURCE = {"P": "P2O5", "K": "K2O", "NH4": "N", "NO3": "N", "Urea": "N"}
# The nutrient a blend_titration species scales with, unless the evidence
# names one in `titration.anchors`.
DEFAULT_SPECIES_ANCHORS = {"phosphate": "P", "ammonium": "NH4"}


def _source(key: str) -> str:
    return _RATIO_SOURCE.get(key) or key


@dataclass
class DerivedEvidence:
    composition: dict[str, float]
    composition_low: dict[str, float] | None
    composition_high: dict[str, float] | None
    purity: float
    chemistry: dict
    range_provenance: dict[str, str] = field(default_factory=dict)
    proton_band: dict = field(default_factory=dict)


def _fail(name, message: str) -> NoReturn:
    raise ValueError(f"{name!r}: composition_evidence {message}")


def _number(value) -> TypeGuard[float]:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _pair(name, where: str, pair, *, lower=0.0, upper=None) -> tuple[float, float]:
    """A {"low", "high"} object with lower <= low <= high (< upper)."""
    if not isinstance(pair, dict) or not _number(pair.get("low")) \
            or not _number(pair.get("high")):
        _fail(name, f"{where} must be an object with numeric low/high")
    low, high = float(pair["low"]), float(pair["high"])
    if not lower <= low <= high or (upper is not None and high >= upper):
        bound = f" and below {upper}" if upper is not None else ""
        _fail(name, f"{where} needs {lower} <= low <= high{bound}")
    return low, high


def _midpoint(pair: tuple[float, float]) -> float:
    return 0.5 * (pair[0] + pair[1])


def is_formula(raw: dict) -> bool:
    chemistry = raw.get("chemistry") or {}
    return (chemistry.get("molar_mass") is not None
            and not chemistry.get("blend_titration"))


def validate_strength_range(name, strength_range) -> tuple[float, float]:
    """`acid_stock.strength_range`: rel_low <= 0 <= rel_high, 1 + rel_low > 0."""
    if not isinstance(strength_range, dict):
        raise ValueError(f"{name!r}: acid_stock.strength_range must be an object")
    rel_low, rel_high = (strength_range.get("rel_low"),
                         strength_range.get("rel_high"))
    if not _number(rel_low) or not _number(rel_high):
        raise ValueError(f"{name!r}: acid_stock.strength_range needs numeric "
                         "rel_low/rel_high")
    rel_low, rel_high = float(rel_low), float(rel_high)
    if not -1.0 < rel_low <= 0.0 <= rel_high:
        raise ValueError(f"{name!r}: acid_stock.strength_range needs "
                         "-1 < rel_low <= 0 <= rel_high")
    if not isinstance(strength_range.get("basis"), str) \
            or not strength_range["basis"]:
        raise ValueError(f"{name!r}: acid_stock.strength_range needs a basis")
    return 1.0 + rel_low, 1.0 + rel_high


def uniform_factor(name, evidence: dict, *, stock: bool = True
                   ) -> tuple[float, float, float, list[str]]:
    """(f_low, f_central, f_high, provenance notes) for water x stock."""
    low = central = high = 1.0
    notes: list[str] = []
    water = evidence.get("water")
    if water is not None:
        if not isinstance(water, dict):
            _fail(name, "water must be an object")
        kinds = [k for k in ("uptake", "efflorescence") if k in water]
        if len(kinds) != 1:
            _fail(name, "water needs exactly one of uptake / efflorescence")
        if kinds[0] == "uptake":
            u = _pair(name, "water.uptake", water["uptake"], upper=1.0)
            low, central, high = 1.0 - u[1], 1.0 - _midpoint(u), 1.0 - u[0]
            notes.append(f"uptake {u[0]:g}-{u[1]:g}")
        else:
            e = _pair(name, "water.efflorescence", water["efflorescence"],
                      upper=1.0)
            low, central, high = (1.0 / (1.0 - e[0]),
                                  1.0 / (1.0 - _midpoint(e)),
                                  1.0 / (1.0 - e[1]))
            notes.append(f"efflorescence {e[0]:g}-{e[1]:g}")
    layer = evidence.get("stock")
    if layer is not None and stock:
        if not isinstance(layer, dict):
            _fail(name, "stock must be an object")
        weighing = layer.get("weighing_rel", 0.0)
        volume = layer.get("volume_rel", 0.0)
        if not _number(weighing) or not _number(volume) \
                or not 0.0 <= weighing < 1.0 or not 0.0 <= volume < 1.0:
            _fail(name, "stock weighing_rel/volume_rel must be in [0, 1)")
        evaporation = (_pair(name, "stock.evaporation", layer["evaporation"])
                       if "evaporation" in layer else (0.0, 0.0))
        low *= (1.0 - weighing) * (1.0 - volume) * (1.0 + evaporation[0])
        central *= 1.0 + _midpoint(evaporation)
        high *= (1.0 + weighing) * (1.0 + volume) * (1.0 + evaporation[1])
        notes.append(f"stock +/-{weighing:g} weighing, +/-{volume:g} volume, "
                     f"evaporation {evaporation[0]:g}-{evaporation[1]:g}")
    return low, central, high, notes


def _prior_rows(name, content: dict, priors: dict | None) -> tuple[str, dict]:
    population = (content.get("prior") or {}).get("population")
    if population not in PRIOR_POPULATIONS:
        _fail(name, f"content.prior.population must be one of {PRIOR_POPULATIONS}")
    if not priors or population not in priors:
        _fail(name, f"needs data/composition_priors.json priors.{population}")
    return population, priors[population].get("nutrients") or {}


def _clamps(name, content: dict, key: str, label: dict) -> dict[str, float]:
    clamps = content.get(key) or {}
    if not isinstance(clamps, dict):
        _fail(name, f"content.{key} must be an object")
    for nutrient, value in clamps.items():
        if nutrient not in label or not _number(value) or value <= 0:
            _fail(name, f"content.{key}.{nutrient} must be a positive fraction "
                  "of a labelled nutrient")
    return {k: float(v) for k, v in clamps.items()}


def _blend(name, raw: dict, content: dict, priors, factors, notes):
    """Per-nutrient central/low/high and the central ratio x f per source."""
    from .model import K2O_TO_K, P2O5_TO_P   # lazy: model imports this module
    label = {k: float(v) for k, v in raw["composition"].items()}
    basis = content["basis"]
    if basis == "spec":
        _fail(name, "basis 'spec' is for formula products, not blends")
    population, rows = _prior_rows(name, content, priors)
    assays = content.get("assays") or []
    if basis == "assay" and not assays:
        _fail(name, "basis 'assay' needs a non-empty assays list")
    if basis == "prior" and assays:
        _fail(name, "basis 'prior' cannot carry assays")
    for index, assay in enumerate(assays):
        values = assay.get("values") if isinstance(assay, dict) else None
        if not isinstance(values, dict) or not assay.get("source") or any(
                k not in label or not label[k] or not _number(v) or v < 0
                for k, v in values.items()):
            _fail(name, f"assays[{index}] needs a source and non-negative "
                  "values for labelled nutrients")
    floors = _clamps(name, content, "stoichiometric_floor", label)
    ceilings = _clamps(name, content, "stoichiometric_ceiling", label)
    f_low, f_c, f_high = factors

    # One ratio per source nutrient (N, P2O5, K2O, Ca, ...), then clamped on
    # whichever member a floor/ceiling names.
    sources = {_source(k) for k in label}
    ratio: dict[str, tuple[float, float, float]] = {}
    provenance: dict[str, str] = {}
    for source in sources:
        row = rows.get(source)
        if row is None:
            ratio[source] = (f_low, f_c, f_high)
            provenance[source] = f"label (no {population} prior)"
            continue
        r_low, r_c, r_high = row["low"], row["central"], row["high"]
        text = (f"label x {row['population']} median {r_c:g} "
                f"(p10/p90 {r_low:g}/{r_high:g}, n {row['n']})")
        found = [a["values"][source] / label[source] for a in assays
                 if source in a["values"]]
        if found:
            r_low, r_high = min([r_low, *found]), max([r_high, *found])
            text += (f"; range stretched to {len(found)} assay(s) "
                     f"{min(found):.4g}-{max(found):.4g}")
        ratio[source] = (r_low * f_low, r_c * f_c, r_high * f_high)
        provenance[source] = text
    for clamp, pick in ((floors, max), (ceilings, min)):
        for nutrient, value in clamp.items():
            source = _source(nutrient)
            limit = value / label[nutrient]
            r_low, r_c, r_high = ratio[source]
            ratio[source] = (pick(r_low, limit), pick(r_c, limit),
                             pick(r_high, limit))
            provenance[source] += (f"; {'floor' if pick is max else 'ceiling'}"
                                   f" {nutrient} {value:g}")
    if notes:
        for source in provenance:
            provenance[source] += " x " + ", ".join(notes)

    ends = []
    for index in range(3):
        values = {k: v * ratio[_source(k)][index]
                  for k, v in label.items()}
        for element, oxide, factor in (("P", "P2O5", P2O5_TO_P),
                                       ("K", "K2O", K2O_TO_K)):
            if element in values and oxide in values:
                values[oxide] = values[element] / factor
        ends.append(values)
    low, central, high = ends
    range_provenance = {k: provenance[_source(k)] for k in label}

    chemistry = deepcopy(raw.get("chemistry") or {})
    proton_band: dict = {}
    titration = chemistry.get("blend_titration")
    evidence_titration = (raw.get("composition_evidence") or {}).get("titration")
    if evidence_titration is not None and not titration:
        _fail(name, "titration needs a chemistry.blend_titration record")
    if titration:
        evidence_titration = evidence_titration or {}
        anchors = dict(DEFAULT_SPECIES_ANCHORS,
                       **(evidence_titration.get("anchors") or {}))
        endpoints = evidence_titration.get("reference_bound_protons") or {}
        species_band = {}
        for species in titration.get("species") or []:
            anchor = anchors.get(species.get("name"))
            if anchor is not None and anchor not in label:
                _fail(name, f"titration anchor {anchor!r} is not labelled")
            r = (ratio[_source(anchor)] if anchor
                 else (f_low, f_c, f_high))
            for key in ("moles_per_g", "moles_per_ml"):
                if key in species:
                    species[key] = species[key] * r[1]
            band = {"low": r[0] / r[1], "high": r[2] / r[1],
                    "anchor": anchor}
            if species.get("name") in endpoints:
                reference = species["proton_series"]["reference_bound_protons"]
                b_low, b_high = _pair(
                    name, f"titration.reference_bound_protons.{species['name']}",
                    endpoints[species["name"]])
                if not b_low <= reference <= b_high:
                    _fail(name, f"titration endpoints for {species['name']} "
                          "must bracket its reference_bound_protons")
                band["reference_bound_protons"] = {"low": b_low, "high": b_high}
            species_band[species.get("name")] = band
        unknown = set(endpoints) - set(species_band)
        if unknown:
            _fail(name, f"titration endpoints name unknown species {sorted(unknown)}")
        paired = evidence_titration.get("paired") or []
        if not isinstance(paired, list) or not set(paired) <= set(endpoints):
            _fail(name, "titration.paired must list species with "
                  "reference_bound_protons endpoints")
        for species in paired:
            species_band[species]["paired"] = True
        proton_band["species"] = species_band
    return central, low, high, chemistry, range_provenance, proton_band


def _formula(name, raw: dict, content: dict | None, priors, factors, notes,
             purity: float):
    f_low, f_c, f_high = factors
    s_low = s_c = s_high = 1.0
    text = "label"
    if content is not None:
        basis = content["basis"]
        if basis == "assay" or content.get("assays"):
            _fail(name, "assays are for blends; a formula product uses spec")
        if content.get("stoichiometric_floor") or content.get("stoichiometric_ceiling"):
            _fail(name, "stoichiometric bounds are for blends only")
        if basis == "spec":
            spec = content.get("spec") or {}
            s_low, s_high = _pair(name, "content.spec.assay", spec.get("assay"),
                                  upper=None)
            if s_low <= 0 or not spec.get("source"):
                _fail(name, "content.spec needs a positive assay range and source")
            s_c = _midpoint((s_low, s_high))
            text = f"spec assay {s_low:g}-{s_high:g}"
        else:
            population, rows = _prior_rows(name, content, priors)
            anchor = (raw.get("anchor") or {}).get("nutrient")
            row = rows.get(_source(anchor)) if anchor else None
            if row is None:
                _fail(name, f"{population} has no prior for anchor {anchor!r}")
            s_low, s_c, s_high = row["low"], row["central"], row["high"]
            text = (f"{row['population']} {anchor} median {s_c:g} "
                    f"(p10/p90 {s_low:g}/{s_high:g}, n {row['n']}) as purity")
        # No content factor can put more active compound in a gram than the
        # pure compound: purity x fraction x s <= 1 (#197 basis; a commodity
        # prior's ratios come from below-pure fertilizer grades).
        fraction = (raw.get("chemistry") or {}).get("fraction", 1.0)
        if not _number(fraction) or fraction <= 0:
            _fail(name, "content needs a numeric chemistry.fraction > 0")
        cap = 1.0 / (purity * fraction)
        if s_high > cap:
            s_low, s_c, s_high = min(s_low, cap), min(s_c, cap), cap
            text += f"; capped at pure compound {cap:.6g}"
    central = s_c * f_c
    low_scale, high_scale = s_low * f_low / central, s_high * f_high / central
    composition = {k: float(v) for k, v in raw["composition"].items()}
    if notes:
        text += " x " + ", ".join(notes)
    titratable = {"low": low_scale, "high": high_scale}
    return (composition,
            {k: v * low_scale for k, v in composition.items()},
            {k: v * high_scale for k, v in composition.items()},
            purity * central,
            deepcopy(raw.get("chemistry") or {}),
            {k: text for k in composition},
            {"titratable": titratable})


def derive(raw: dict, priors: dict | None, *, stock: bool = True,
           purity: float = 1.0) -> DerivedEvidence:
    """Derive one product's evidence layer. `priors` is the `priors` block of
    data/composition_priors.json; `stock=False` skips a stock layer (the
    per-recipe powder choice); `purity` is the record's resolved purity."""
    name = raw.get("name")
    composition = {k: float(v) for k, v in raw["composition"].items()}
    evidence = raw.get("composition_evidence")
    if evidence is None:
        derived = DerivedEvidence(
            composition=composition,
            composition_low=_explicit(raw, "composition_low"),
            composition_high=_explicit(raw, "composition_high"),
            purity=purity,
            chemistry=deepcopy(raw.get("chemistry") or {}),
        )
        check_ordered(name, derived.composition, derived.composition_low,
                      derived.composition_high)
        return derived
    if not isinstance(evidence, dict):
        _fail(name, "must be an object")
    allowed = {"content", "titration", "water", "stock", "note"}
    unknown = set(evidence) - allowed
    if unknown:
        _fail(name, f"has unknown keys {sorted(unknown)}")
    if raw.get("composition_low") is not None \
            or raw.get("composition_high") is not None:
        _fail(name, "cannot be combined with explicit composition_low/high")
    if raw.get("kind") in ("water", "acid") or raw.get("acid_stock"):
        _fail(name, "is not supported on waters (lab ranges) or acids "
              "(acid_stock.strength_range)")
    content = evidence.get("content")
    if content is not None and (not isinstance(content, dict)
                                or content.get("basis") not in CONTENT_BASES):
        _fail(name, f"content.basis must be one of {CONTENT_BASES}")
    f_low, f_c, f_high, notes = uniform_factor(name, evidence, stock=stock)
    factors = (f_low, f_c, f_high)
    if is_formula(raw):
        if evidence.get("titration") is not None:
            _fail(name, "titration is for blends only")
        parts = _formula(name, raw, content, priors, factors, notes, purity)
    elif content is None:
        if evidence.get("titration") is not None:
            _fail(name, "titration needs a content block")
        parts = _uniform_blend(raw, factors, notes, purity)
    else:
        central, low, high, chemistry, provenance, band = _blend(
            name, raw, content, priors, factors, notes)
        parts = (central, low, high, purity, chemistry, provenance, band)
    derived = DerivedEvidence(*parts)
    check_ordered(name, derived.composition, derived.composition_low,
                  derived.composition_high)
    return derived


def _uniform_blend(raw: dict, factors, notes, purity: float):
    """A blend with only a water/stock layer: label x f."""
    f_low, f_c, f_high = factors
    label = {k: float(v) for k, v in raw["composition"].items()}
    chemistry = deepcopy(raw.get("chemistry") or {})
    text = "label x " + ", ".join(notes) if notes else "label"
    band: dict = {}
    titration = chemistry.get("blend_titration")
    if titration:
        species_band = {}
        for species in titration.get("species") or []:
            for key in ("moles_per_g", "moles_per_ml"):
                if key in species:
                    species[key] = species[key] * f_c
            species_band[species.get("name")] = {
                "low": f_low / f_c, "high": f_high / f_c, "anchor": None}
        band["species"] = species_band
    return ({k: v * f_c for k, v in label.items()},
            {k: v * f_low for k, v in label.items()},
            {k: v * f_high for k, v in label.items()},
            purity, chemistry, {k: text for k in label}, band)


def _explicit(raw: dict, key: str) -> dict[str, float] | None:
    table = raw.get(key)
    return None if table is None else {k: float(v) for k, v in table.items()}


def check_ordered(name, central: dict, low: dict | None,
                  high: dict | None) -> None:
    """Reject any endpoint outside low <= central <= high (a nutrient a range
    omits sits at its central value, as `_add_dosed` treats it)."""
    for key, value in central.items():
        lo = (low or {}).get(key, value)
        hi = (high or {}).get(key, value)
        if not lo <= value <= hi:
            raise ValueError(f"{name!r}: composition range for {key} violates "
                             f"low <= central <= high ({lo!r}, {value!r}, {hi!r})")
    for table in (low, high):
        extra = set(table or ()) - set(central)
        if extra:
            raise ValueError(f"{name!r}: composition range names "
                             f"{sorted(extra)} absent from composition")
