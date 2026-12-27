"""
The pH model tab.

Every evaluation runs a full acid/base proton balance (`chemistry.PHBlock`)
and an ionic-strength/activity-coefficient calculation, then throws almost
all of it away: `Result` carried only `ionic_strength`, and that surfaced
nowhere except inside `activity_warning`'s string, and only when the Davies
model is out of range. A user never saw `proton_total`/`demand` (what
actually sizes every acid dose), never saw which ingredient's chemistry
drove that number, and had no surface at all for per-ingredient acid
chemistry (`acid_stock` molarity/assay, `proton_components` pKa values,
`proton_form`).

This panel is read-only, on purpose (the user's call, this session): the
chemistry records here are physical constants of each substance --
`resolve_chemistry`/`_acid_speciation`/`_proton_series`/`_build_product`
raise on most invalid edits, and a plain override would too easily produce
a wrong number with no visible cause. If per-ingredient acid-stock
assay/density editing is ever wanted, that is a new issue, not a tail on
this one.

Structurally this follows `panels/parameters.py`: one uniform column set
(`rows.PHRow`), heterogeneous rows banded under `SectionRow` headings. The
one difference is `GROUPS` there is a predicate table over a flat
parameter-name space; here the sections are just fixed, because the rows
come from several unrelated sources (Result fields, MixSettings, raw
product.chemistry records) with no shared name to predicate on.
"""

from __future__ import annotations

import math

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from fertz import chemistry
from fertz.model import (
    ACID_INCLUDE_SUPPLEMENTARY_WATER, BUFFER_INCLUDE_SUPPLEMENTARY_WATER,
    CO2_EXCHANGE_FRACTION, HCO3_CAPACITY, HCO3_PKA, derive_acid_stock,
)

from ..columns import ColumnSpec, columns_for, register_columns
from ..registry import panel
from ..rows import PHRow, SectionRow
from ..session import Session
from ..tab_refresh import bind_tab_refresh
from ..tablemodel import SpecTableModel
from ..views import install_flag_context_menu, make_grid

PANEL = "ph_model"

# A standing, always-visible caveat -- distinct from the warning label below
# (which appears for range, balance and stress diagnostics). A short summary
# of docs/ph-model-envelope.md; the ranges come from
# `chemistry.ENVELOPE_*`. The band is the sourced-range one; the
# pending measurements are the two titrations.
MODEL_NOTES = (
    "Notes: the acid dose is checked against PHREEQC for a target pH of "
    f"{chemistry.ENVELOPE_PH_MIN:g}-{chemistry.ENVELOPE_PH_MAX:g} at "
    f"{chemistry.ENVELOPE_TEMP_F_MIN:g}-{chemistry.ENVELOPE_TEMP_F_MAX:g} F "
    "(77 F basis, no temperature input); a target outside that range is "
    "flagged above. The dose is for a rested, open batch at the CO2-exchange "
    "fraction shown, a scenario value, not a time. The ionic strength shown "
    "is the final-state fixed point (Davies model, nominal I \u2264 0.5 "
    "mol/L). Uncharacterized blends are omitted from the proton balance and "
    "listed below. Not modeled: gas-exchange kinetics, metal complexation "
    "and hydrolysis, precipitation, storage drift (algae, urea hydrolysis). "
    "pH is a target input: the dose is the acid that reaches it, and the "
    "staged pH values come from the central model's own buffer curve. A "
    "negative proton balance requires base and is flagged. The acid band reruns the balance at each end of every "
    "sourced range. The check against PHREEQC is model against "
    "model; measured titrations are pending. Full statement: "
    "docs/ph-model-envelope.md."
)


def _num(value, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}g}"


def _bool(value) -> str:
    return "TRUE" if value else "FALSE"


def _pka_detail(chem: dict) -> str:
    """The pKa list a chemistry record's proton_series/proton_components
    carry, rendered as -log10(Ka) -- the record itself only ever stores the
    numeric Ka (resolve_chemistry resolves a proton_components pKa_name to
    one at load time; proton_series never carries a symbolic name at all,
    see chemistry._proton_series), so this is the one place that pKa value
    actually gets computed for display."""
    series = chem.get("proton_series")
    if series:
        kas = ", ".join(f"{-math.log10(k):.2f}" for k in series.get("Ka") or [])
        return (f"pKa=[{kas}], reference_bound_protons="
                f"{series.get('reference_bound_protons')}")
    components = chem.get("proton_components") or []
    if components:
        parts = []
        for component in components:
            ka = component.get("Ka")
            pka = f"{-math.log10(ka):.2f}" if ka else "?"
            parts.append(f"{pka} (×{component.get('count', 1)}, ref="
                         f"{component.get('reference_bound_protons')})")
        return "pKa=[" + "; ".join(parts) + "]"
    if not chem.get("proton_form"):
        return "ionic strength only -- no proton contribution"
    return ""


register_columns(PANEL, [
    ColumnSpec(key="item", title="Item", kind="text", tone="plain",
               width=260, get=lambda r: r.item,
               tooltip=lambda r: r.detail),
    ColumnSpec(key="value", title="Value", kind="text", fmt="{}",
               tone=lambda r: r.tone, get=lambda r: r.value),
    ColumnSpec(key="unit", title="Unit", kind="text", tone="plain",
               get=lambda r: r.unit),
    ColumnSpec(key="basis", title="Basis", kind="text", tone="plain",
               get=lambda r: r.basis,
               tooltip=lambda r: ("constant: a Python-only physical/unit "
                                  "constant\n"
                                  "computed: a formula output, never a "
                                  "stored input\n"
                                  "defaults: a literal defaults.json "
                                  "key\n"
                                  "data file: from a product's own "
                                  "products/*.json record")),
    ColumnSpec(key="detail", title="Detail", kind="text", tone="plain",
               stretch=True, get=lambda r: r.detail),
])


def _row(item, value, unit="", basis="", detail="", tone="output") -> PHRow:
    return PHRow(session=None, item=item, value=value, unit=unit,
                 basis=basis, detail=detail, tone=tone)


def _batch_condition_rows(session: Session) -> list:
    formulation = session.snapshot.formulation
    settings = formulation.settings
    result = session.snapshot.result
    return [
        _row("Target pH", _num(settings.pH, 3), basis=session.origin_of("pH")),
        _row("Final volume", _num(settings.final_litres, 5), unit="L",
             basis="computed",
             detail="total_gallons x GALLONS_TO_LITRES -- includes "
                    "supplementary water"),
        _row("Temperature", "25", unit="°C", basis="constant",
             tone="benchmark",
             detail="the Davies activity model is fixed at 25°C; "
                    "there is no temperature parameter anywhere in this "
                    "chain"),
        _row("Carbon boundary condition",
             f"{result.co2_exchange_fraction:.0%} toward open-air equilibrium",
             basis="model",
             detail="source water starts at its recorded/estimated pH; "
                    "exchange progress is not a mixing-time prediction"),
    ]


def _proton_balance_rows(session: Session) -> list:
    result = session.snapshot.result
    rows = [
        _row("Fresh proton total (signed)",
             _num(result.proton_total - result.co2_exchange_contribution),
             unit="mol",
             basis="computed",
             detail="positive consumes added acid, negative releases "
                    "protons -- CF80"),
        _row("Selected CO2 exchange", _num(result.co2_exchange_contribution),
             unit="mol", basis=session.origin_of(CO2_EXCHANGE_FRACTION),
             detail=f"{result.co2_exchange_fraction:.0%} progress toward "
                    "the finite atmospheric-CO2 endpoint"),
        _row("Proton total (signed)", _num(result.proton_total), unit="mol",
             basis="computed", detail="fresh total plus selected CO2 exchange"),
        _row("Acid demand", _num(result.demand), unit="mol",
             basis="computed", detail="max(proton_total, 0) -- CG80"),
    ]
    sources = sorted(result.proton_sources.items(),
                     key=lambda item: abs(item[1]), reverse=True)
    total = result.proton_total
    for label, contribution in sources:
        share = f"{contribution / total:.1%} of total" if total else ""
        rows.append(_row(label or "(unlabeled)", _num(contribution),
                         unit="mol", basis="computed", detail=share))
    return rows


def _meq_range(low: float, high: float) -> str:
    return f"{low * 1000.0:.5g} – {high * 1000.0:.5g}"


def _band_rows(session: Session) -> list:
    """Acid demand and dose bands from the proton-source reruns."""
    result = session.snapshot.result
    band = result.demand_band
    if not band:
        return []
    rows = [
        _row("Demand: central", _num(band["central"] * 1000.0), unit="meq",
             basis="computed", detail="production demand (the solver's)"),
        _row("Demand: worst-case low – high",
             _meq_range(band["worst_low"], band["worst_high"]), unit="meq",
             basis="computed",
             detail="one rerun per direction with every dimension at its "
                    "adverse end at once"),
        _row("Demand: RSS low – high",
             _meq_range(band["rss_low"], band["rss_high"]), unit="meq",
             basis="computed",
             detail=(f"central −{band['rss_negative'] * 1000.0:.4g} / "
                     f"+{band['rss_positive'] * 1000.0:.4g} meq: root-sum-"
                     "square of the one-at-a-time deltas per side, treating "
                     "dimensions as independent")),
    ]
    for name, dose in result.acid_dose_band.items():
        unit = dose["unit"]
        strength = ("no strength range (zero width)"
                    if dose["strength_low"] == dose["strength_high"] == 1.0
                    else f"strength ×{dose['strength_low']:g}–"
                         f"{dose['strength_high']:g}")
        rows += [
            _row(f"{name} dose: central", _num(dose["central"], 5), unit=unit,
                 basis="computed",
                 detail="raw dose before the dispensing minimum"),
            _row(f"{name} dose: worst-case low – high",
                 f"{dose['worst_low']:.5g} – {dose['worst_high']:.5g}",
                 unit=unit, basis="computed",
                 detail=f"worst demand / stock molarity band ({strength})"),
            _row(f"{name} dose: RSS low – high",
                 f"{dose['rss_low']:.5g} – {dose['rss_high']:.5g}",
                 unit=unit, basis="computed",
                 detail="RSS of every dimension's dose delta, the stock "
                        "strength included"),
        ]
    return rows


def _source_band_rows(session: Session) -> list:
    """One row per proton-source dimension, largest move first."""
    result = session.snapshot.result
    sources = result.proton_source_bands

    def size(item) -> float:
        info = item[1]
        return max([abs(info["delta_low"]), abs(info["delta_high"]),
                    *(abs(v) for v in info["dose_delta_low"].values()),
                    *(abs(v) for v in info["dose_delta_high"].values())])

    rows = []
    for key, info in sorted(sources.items(), key=size, reverse=True):
        ends = (f"ends {info['low']} / {info['high']}" if info["kind"] in
                ("water_carbon",) else f"ends {info['low']:.6g} / "
                                       f"{info['high']:.6g}")
        doses = "; ".join(
            f"{name} {info['dose_delta_low'][name]:+.4g} / "
            f"{info['dose_delta_high'].get(name, 0.0):+.4g} mL"
            for name in info["dose_delta_low"])
        detail = (f"{info['kind']}, {ends}; share of RSS −/+ "
                  f"{info['share_negative']:.1%} / {info['share_positive']:.1%}")
        if doses:
            detail += f"; dose Δ low/high: {doses}"
        if info["basis"]:
            detail += f"; {info['basis']}"
        rows.append(_row(
            key, f"{info['delta_low'] * 1000.0:+.4g} / "
                 f"{info['delta_high'] * 1000.0:+.4g}",
            unit="meq", basis="computed", detail=detail))
    return rows


def _stage_rows(session: Session) -> list:
    """Staged acid additions with the central buffer curve's predicted pH
    at three CO2-exchange states."""
    rows = []
    for stage in session.snapshot.result.acid_dose_stages:
        add = ", ".join(f"{name} {value:.4g}"
                        for name, value in stage["add"].items())
        total = ", ".join(f"{name} {value:.4g}"
                          for name, value in stage["cumulative"].items())
        fraction = stage.get("exchange_fraction")
        states = (("right after adding (no CO2 lost)", "predicted_pH_fresh"),
                  ("rested" if fraction is None else
                   f"rested ({float(fraction):.0%} CO2 exchange)",
                   "predicted_pH"),
                  ("air equilibrium", "predicted_pH_air"))
        detail = f"cumulative {total} mL; predicted pH " + ", ".join(
            f"{label} "
            f"{'unresolved' if stage.get(key) is None else f'{stage[key]:.3f}'}"
            for label, key in states)
        if stage.get("within_bin") is False:
            detail += ("; WARNING: steps could not be kept below one "
                       "0.25-pH strip bin")
        rows.append(_row(stage["label"], add, unit="mL", basis="computed",
                         detail=detail,
                         tone="warning" if stage.get("within_bin") is False
                         else "output"))
    return rows


def _activity_model_rows(session: Session) -> list:
    result = session.snapshot.result
    return [
        _row("Activity model", chemistry.ACTIVITY_MODEL, basis="constant",
             tone="benchmark"),
        _row("Davies A", _num(chemistry.DAVIES_A), basis="constant",
             tone="benchmark"),
        _row("Ionic strength (I)", _num(result.ionic_strength), unit="mol/L",
             basis="computed",
             # The acid ions' two passes; the coupled state.
             detail="analytical estimate with blend and acid ions, "
                    "not the coupled final state"),
        _row("Activity coefficient (γ)", _num(result.gamma),
             basis="computed"),
        _row("Nominal I ceiling", _num(chemistry.ACTIVITY_MODEL_MAX_IONIC_STRENGTH),
             unit="mol/L", basis="constant", tone="benchmark",
             detail=f"in range: {'yes' if result.activity_model_in_range else 'no'}"),
    ]


def _bicarbonate_rows(session: Session) -> list:
    result = session.snapshot.result
    parameters = session.snapshot.parameters
    rows = [
        _row("HCO3 pKa", _num(HCO3_PKA, 3), basis="constant", tone="benchmark",
             # A physical constant, not a parameter.
             detail="25°C thermodynamic pKa; deliberately not "
                    "a defaults.json-editable parameter"),
        _row("Legacy HCO3 dose reference fraction",
             _num(parameters.get(HCO3_CAPACITY)),
             basis=session.origin_of(HCO3_CAPACITY),
             detail="retained only to normalize KHCO3/NaHCO3 doses and keep "
                    "saved physical quantities stable; not used to calculate "
                    "or score residual HCO3"),
    ]
    for key, label in (("low", "low"), ("avg", "average"), ("high", "high")):
        rows.append(_row(f"HCO3 raw delivered ({label})",
                         _num(result.hco3_raw.get(key)), unit="ppm",
                         basis="computed",
                         detail="before target-pH carbonate speciation"))
        rows.append(_row(f"HCO3 residual ({label})",
                         _num(result.hco3_residual.get(key)), unit="ppm",
                         basis="computed",
                         detail="from the same conserved DIC and activity-"
                                "corrected speciation used for acid demand"))
    for diagnostic in result.carbonate_diagnostics:
        measured = diagnostic.get("alkalinity_mg_l_as_caco3")
        inferred = diagnostic.get("inferred_alkalinity_mg_l_as_caco3")
        detail = (f"initial pH={diagnostic.get('initial_pH')!r} "
                  f"({diagnostic.get('initial_pH_basis')}); "
                  f"measured alkalinity={measured!r}; inferred alkalinity="
                  f"{inferred!r} mg/L as CaCO3 "
                  f"({diagnostic.get('alkalinity_basis')}); "
                  f"acid switch={diagnostic.get('include_in_acid')}, "
                  f"buffer switch={diagnostic.get('include_in_buffer')}")
        disagreement = diagnostic.get("hco3_disagreement_ppm", 0.0)
        if (measured is not None or inferred is not None) and disagreement:
            detail += (f"; selected alkalinity predicts HCO3 differing by "
                       f"{disagreement:+.3g} ppm from the ion record")
        rows.append(_row(f"{diagnostic.get('label')} source carbon",
                         diagnostic.get("state_basis", ""),
                         basis="data file", detail=detail))
    for name, note in (
            (ACID_INCLUDE_SUPPLEMENTARY_WATER,
             "gates supplementary water into the acid-side proton balance"),
            # The buffer side's own switch.
            (BUFFER_INCLUDE_SUPPLEMENTARY_WATER,
             "gates supplementary water into the HCO3 band/toxicity side "
             "-- independent of the switch above")):
        rows.append(_row(name, _bool(parameters.get(name)),
                         basis=session.origin_of(name), detail=note))
    return rows


def _carbonate_sensitivity_rows(session: Session) -> list:
    result = session.snapshot.result
    rows = [
        _row("Fresh-mix demand", _num(result.fresh_demand * 1000.0), unit="meq",
             basis="computed", detail="conserved DIC before selected exchange"),
        _row("Production demand", _num(result.demand * 1000.0), unit="meq",
             basis=session.origin_of(CO2_EXCHANGE_FRACTION),
             detail=f"fresh mix plus {result.co2_exchange_fraction:.0%} "
                    "open-air progress"),
        _row("Open-air carbonate equilibrium",
            _num((result.fresh_demand
                   + result.co2_open_air_equilibrium_extra) * 1000.0),
             unit="meq", basis="equilibrium sensitivity",
             detail="25°C, atmospheric CO2; not a prediction of mixing time "
                    "and does not cover unknown liquid-fertilizer titration"),
    ]
    for fraction, demand in result.co2_exchange_sensitivity.items():
        if fraction in ("0%", "100%"):
            continue
        rows.append(_row(f"CO2 exchange progress: {fraction}",
                         _num(demand * 1000.0), unit="meq",
                         basis="parameter sensitivity",
                         detail="fraction of the approach from conserved DIC "
                                "to open-air equilibrium; not elapsed time"))
    for source, cases in result.carbonate_sensitivity.items():
        for case, demand in cases.items():
            rows.append(_row(f"{source}: {case}", _num(demand * 1000.0),
                             unit="meq", basis="parameter sensitivity",
                             detail="changes source-carbon assumptions only; "
                                    "not a complete alternative water analysis"))
            consequence = result.carbonate_stress.get(source, {}).get(case)
            if consequence is None:
                continue
            prefix = f"↳ {source}: {case}"
            for endpoint, residual in consequence.hco3_residual.items():
                rows.append(_row(f"{prefix} — HCO3 residual ({endpoint})",
                                 _num(residual), unit="ppm",
                                 basis="parameter sensitivity",
                                 detail="mixture-level residual at target pH; "
                                        "counterfactual source DIC with selected "
                                        "CO2 exchange and water switches"))
            for product_name, dose in consequence.doses.items():
                if math.isclose(dose, 0.0, abs_tol=1e-12):
                    continue
                product = session.snapshot.formulation.by_name[product_name]
                rows.append(_row(f"{prefix} — {product_name} dose",
                                 _num(dose), unit=product.unit,
                                 basis="parameter sensitivity",
                                 detail="counterfactual acid dose at this "
                                        "source-carbon demand"))
            for nutrient, total in consequence.totals.items():
                delta = consequence.deltas.get(nutrient, 0.0)
                if math.isclose(delta, 0.0, abs_tol=1e-12):
                    continue
                rows.append(_row(f"{prefix} — {nutrient} total", _num(total),
                                 unit="ppm", basis="parameter sensitivity",
                                 detail=f"Δ {delta:+.5g} ppm versus the "
                                        "production mix"))
            for breach in consequence.breaches:
                suffix = " ".join(part for part in (
                    breach.label, breach.kind, breach.variant) if part)
                rows.append(_row(f"{prefix} — {suffix}", breach.text,
                                 basis="provisional inference",
                                 tone="overridden"))
            if (not consequence.breaches
                    and (consequence.doses or consequence.demand == 0)):
                rows.append(_row(f"{prefix} — safety",
                                 "No modeled nutrient or ratio breaches",
                                 basis="provisional inference"))
            for note_number, note in enumerate(consequence.notes, start=1):
                rows.append(_row(f"{prefix} — note {note_number}", note,
                                 basis="provisional inference", tone="plain"))
    return rows


def _uncharacterized_rows(session: Session) -> list:
    result = session.snapshot.result
    return [
        _row(name, _num(info["dose"], 5), unit=info["unit"],
             basis="omitted unknown",
             detail=(info["reason"] or "active blend fertilizer; titratable "
             "acid/base contribution has not been measured and is excluded"))
        for name, info in result.uncharacterized_titration.items()
    ]


def _inferred_titration_rows(session: Session) -> list:
    return [
        _row(name, _num(info["meq_per_unit"]),
             unit=f"meq/{info['basis_unit']}",
             basis="provisional inference",
             detail=(f"dose={info['dose']:.5g} {info['unit']}; total="
                     f"{info['total_mol'] * 1000.0:.5g} meq; "
                     f"{info['basis']}; supported pH="
                     f"{info['valid_target_pH']}; in range={info['in_range']}"),
             tone="warning" if not info["in_range"] else "output")
        for name, info in session.snapshot.result.inferred_titration.items()
    ]


def _acid_stock_rows(session: Session) -> list:
    result = session.snapshot.result
    rows = []
    for product in session.snapshot.formulation.products:
        if product.kind != "acid":
            continue
        dose = result.doses.get(product.name, 0.0)
        stock = derive_acid_stock(product.acid_stock)
        protons = product.chemistry.get("protons")
        strong = (product.chemistry.get("acid_speciation") or {}).get(
            "strong_protons")
        assay = product.acid_stock["assay"]["fraction"]
        # An acid_stock's own density is normally a cited lab
        # figure (HCl/H2SO4/H3PO4's `preparation.provenance` each link a
        # source) -- `preparation.sourced: false` is the explicit,
        # structural opt-out flagging one that isn't, mirroring the
        # "estimated, flagged as such in the GUI" convention for the
        # unrelated top-level Product.density_g_ml rather than silently
        # reading the same as a real citation.
        sourced = product.acid_stock["preparation"].get("sourced", True)
        density_note = ("" if sourced else
                        f", density {product.acid_stock['density']['g_ml']:g} "
                        "g/mL is an ESTIMATE, not sourced")
        rows.append(_row(
            product.name, _num(stock.molarity, 4), unit="M",
            basis="data file",
            detail=f"formula_mass={stock.formula_mass:.3f} g/mol, "
                   f"assay={assay:.0%} w/w, protons={protons}, "
                   f"strong_protons={strong}, current dose="
                   f"{dose:.4f} mL{density_note}",
            tone="output" if sourced else "warning"))
    return rows


def _ingredient_chemistry_rows(session: Session) -> list:
    rows = []
    for product in session.snapshot.formulation.products:
        chem = product.chemistry
        if not chem:
            continue
        molar_mass = chem.get("molar_mass")
        pka = _pka_detail(chem)
        blend = product.blend_titration
        if blend.get("included"):
            blend_note = " -- provisional pH-dependent contribution included"
            if product.density_g_ml:
                blend_note += f" (density {product.density_g_ml:g} g/mL)"
        elif blend:
            blend_note = (" -- omitted titratable contribution: "
                         + blend.get("reason", "unknown"))
        else:
            blend_note = ""
        detail = (f"fraction={chem.get('fraction')!r}, "
                 f"proton_form={chem.get('proton_form')!r}")
        if pka:
            detail += f", {pka}"
        detail += blend_note
        rows.append(_row(
            product.name,
            _num(molar_mass, 5) if molar_mass else "—",
            unit="g/mol" if molar_mass else "", basis="data file",
            detail=detail))
    return rows


_SECTIONS = [
    ("batch_conditions", "Batch conditions", _batch_condition_rows),
    ("proton_balance", "Proton balance", _proton_balance_rows),
    ("acid_band", "Acid demand and dose band", _band_rows),
    ("proton_sources", "Proton-source band dimensions (Δ low / high)",
     _source_band_rows),
    ("acid_stages", "Staged acid dosing", _stage_rows),
    ("activity_model", "Activity model", _activity_model_rows),
    ("bicarbonate", "Bicarbonate", _bicarbonate_rows),
    ("carbonate_sensitivity", "Carbonate sensitivity", _carbonate_sensitivity_rows),
    ("inferred_blends", "Inferred blend contributions", _inferred_titration_rows),
    ("excluded_blends", "Excluded blend contributions", _uncharacterized_rows),
    ("acid_stocks", "Acid stocks", _acid_stock_rows),
    ("ingredient_chemistry", "Ingredient pH chemistry", _ingredient_chemistry_rows),
]


# What each band section means, shown on hover. The dose is
# raw, and amber rows are the judgment calls.
_SECTION_TIPS = {
    "acid_band": (
        "The acid demand and dose as a range. Worst case moves every "
        "proton-source dimension to its adverse end at once; RSS combines "
        "the dimensions as independent (root-sum-square), so it is the "
        "narrower, more likely band. Raw doses, before the dispensing "
        "minimum."),
    "proton_sources": (
        "One row per uncertainty that reaches this block: a product's "
        "content (and bound protons where paired), a source water's "
        "analysis, CO2-exchange progress or an acid's strength. Each shows "
        "the change in proton balance when that dimension alone moves to "
        "its low / high end (a rerun of the whole block, never a scaling). "
        "Amber rows are judgments, not measurements."),
    "acid_stages": (
        "Start at the worst-case-low dose, then the central dose, then "
        "step to the RSS-high dose in increments that each move the "
        "predicted pH by less than one strip bin."),
}


def build_rows(session: Session) -> list:
    if session.snapshot is None:
        return []

    rows: list = []
    for section_key, title, builder in _SECTIONS:
        section_rows = builder(session)
        if not section_rows:
            continue
        for row in section_rows:
            row.session = session
            # Product labels repeat legitimately between Acid stocks and
            # Ingredient pH chemistry. Keep this independent of global row
            # position, whose count varies with the loaded formulation.
            row.annotation_key = f"{section_key}:{row.item}"
        rows.append(SectionRow(f"{title}  ({len(section_rows)})",
                               tooltip=_SECTION_TIPS.get(section_key, "")))
        rows.extend(section_rows)
    return rows


@panel(key=PANEL, title="pH model", order=22)
def build(session: Session) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)

    model = SpecTableModel(
        lambda: build_rows(session), lambda: columns_for(PANEL), session,
        flag_scope=lambda row, spec: ("ph_model", row.annotation_key, spec.key))
    view = make_grid(model, panel_key=PANEL)
    install_flag_context_menu(view, model, session)
    layout.addWidget(view)

    # Only appears when the Davies model is actually out of nominal range --
    # unlike MODEL_NOTES below, which is always visible. Styled like
    # CompositionEditor.oxide_warning_label (ingredient_editor.py): same
    # "something here needs a look" red, same reason (a non-fatal diagnostic
    # that would otherwise be invisible outside a status-bar message).
    warning_label = QLabel()
    warning_label.setWordWrap(True)
    warning_label.setStyleSheet("color: #b03030;")
    warning_label.setVisible(False)
    layout.addWidget(warning_label)

    notes_label = QLabel(MODEL_NOTES)
    notes_label.setWordWrap(True)
    notes_label.setStyleSheet("color: #555555;")
    layout.addWidget(notes_label)

    def _refresh_warning() -> None:
        if session.snapshot is None:
            warning_label.setVisible(False)
            return
        result = session.snapshot.result
        warnings = [result.activity_warning] if result.activity_warning else []
        if result.target_pH_warning:
            warnings.append(result.target_pH_warning)
        if result.proton_balance_warning:
            warnings.append(result.proton_balance_warning)
        outside = [name for name, info in result.inferred_titration.items()
                   if not info["in_range"]]
        if outside:
            warnings.append("Provisional blend titration evaluated outside its "
                            "supported pH 4.5–8.0 range: "
                            + ", ".join(outside))
        warnings.extend(
            breach.text
            for cases in result.carbonate_stress.values()
            for consequence in cases.values()
            for breach in consequence.breaches)
        warning_label.setText("\n".join(warnings))
        warning_label.setVisible(bool(warnings))

    _refresh_warning()

    # Row count varies with proton_sources/the acid-stock and chemistry
    # sections' product sets, so every signal that can change the product
    # set or re-evaluate rebuilds rather than refreshes in place -- same
    # reasoning as parameters.py's own chain_changed/snapshot_changed
    # wiring.
    def _rebuild() -> None:
        model.rebuild()
        _refresh_warning()

    bind_tab_refresh(widget, session, rebuild=_rebuild, settled=_rebuild,
                     live=model.refresh_live, annotations=model.refresh_all)
    return widget
