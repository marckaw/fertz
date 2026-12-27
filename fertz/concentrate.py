"""Concentrate factor and dilution top-up. Display only: nothing
here is scored, and nothing reads it inside `evaluate_batch` or a solver loop.

A concentrate at factor k is the recipe's products at k times their dose in
the recipe's own base water (volume Q, unchanged), with the acid sized for
the concentrate itself: less than k times the 1x central acid, because the
water's alkalinity does not scale, so k times that acid would over-acidify. A
feed at strength s holds s times the products per base water; its top-up is the
feed's own acid less the (s / k) share of the concentrate's central dose, which
assumes the concentrate got that dose.
Both are one operation on the production pH block: every non-water, non-acid
input at strength x, the waters unchanged, the volume unchanged, the acid
sized or given (`strength_block`). The production path (`Formulation.evaluate`,
the batch path, the solver) is untouched.

How a state is built. The production block (`Result.proton_band_inputs`)
records every `add_*` call. Two things keep it from being replayed at another
strength as it stands:

* `_dose` adds the pair ions (Ca, Mg, S, P) of everything but the acids as one
  unlabelled call, waters and products summed. The replay drops that call and
  adds one call per source, computed from the breakdown evaluation's
  contributions, so the products' share scales and the waters' stays.
* The acids' ions are production's pass-1 ions (production sizes the acids in
  two passes). A state gets its own: pass 1 sizes each acid on the state
  with the acid ions at factor 0, then pass 2 scales the recorded acid-ion calls
  by that dose over production's pass-1 dose.

Doses here are raw (before any dispensing minimum), as in the pH band.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

from . import chelation, chemistry, proton_band
from .chemistry import PHBlock
from .model import derive_acid_stock
from .proton_band import STAGE_PH_STATES, BandInputs

SCHEMA = 1
DEFAULT_FACTORS = (1, 2, 3)
# Built-in fallback for a data tree without concentrate.json (an install
# seeded before that file was added; the seed never overwrites an
# existing file).
DEFAULT_TARGETS = {
    "100": [{"label": "100", "strength": 1.0},
            {"label": "33", "strength": 1.0 / 3.0}],
    "60": [{"label": "60", "strength": 1.0},
           {"label": "30", "strength": 0.5}]}


def settings(formulation) -> tuple[tuple[float, ...], list[dict]]:
    """(factors, targets) for the recipe. Targets come from the first token
    of the recipe's override chain that has an entry (LEAFY-100-HYDRO has the
    token "100"); a recipe with none exports factors only. Raises ValueError
    on a malformed file; EXPORT still sends, with the message as the report's
    `unsupported_reason` (`plantz_post.concentrate_block`)."""
    raw = getattr(formulation, "concentrate_settings", None) or {}
    factors = tuple(raw.get("factors", DEFAULT_FACTORS))
    if (not factors or any(isinstance(f, bool)
                           or not isinstance(f, (int, float))
                           or not math.isfinite(f) or f < 1 for f in factors)
            or len(set(factors)) != len(factors) or factors[0] != 1):
        # The receiving server reads the first factor as production (1x) and
        # cannot use a report that breaks this.
        raise ValueError(f"concentrate factors must be distinct numbers "
                         f">= 1, the first 1, got {factors!r}")
    table = raw.get("targets", DEFAULT_TARGETS)
    chain = getattr(getattr(formulation, "parameter_set", None),
                    "applied", None) or []
    targets: list[dict] = []
    for token in chain:
        if token in table:
            targets = [dict(t) for t in table[token]]
            break
    labels = [t.get("label") for t in targets]
    for target in targets:
        strength = target.get("strength")
        if (not isinstance(target.get("label"), str) or isinstance(
                strength, bool) or not isinstance(strength, (int, float))
                or not 0 < strength <= 1):
            raise ValueError(f"bad concentrate target {target!r}: needs a "
                             f"label and a strength in (0, 1]")
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate concentrate target labels {labels!r}")
    return factors, targets


@dataclass
class Replay:
    """The production block re-split by source, plus what a state needs."""

    template: PHBlock                 # production block, pair ions by source
    inputs: BandInputs                # production's band inputs
    contributions: dict[str, dict[str, float]]
    contributions_low: dict[str, dict[str, float]]
    contributions_high: dict[str, dict[str, float]]
    product_labels: frozenset[str]    # scaled with the strength
    water_labels: frozenset[str]      # never scaled
    acid_labels: tuple[str, ...]
    molarity: dict[str, float]
    proportion: dict[str, float]
    pass1_production: dict[str, float] = field(default_factory=dict)
    base_quarts: float = 0.0
    base_waters: tuple = ()           # the base-water products dosed

    @property
    def pH(self) -> float:
        return self.inputs.pH


class Unsupported(Exception):
    """The recipe cannot get a concentrate block; the message says why."""


def _pair_moles(ppm_by_nutrient: dict[str, float], volume_l: float) -> dict:
    return {argument: ppm_by_nutrient.get(nutrient, 0.0) / 1000.0
            / molar_mass * volume_l
            for argument, (nutrient, molar_mass)
            in chemistry.PAIR_ION_NUTRIENTS.items()}


def prepare(formulation, result) -> Replay:
    """Build the replay template from a scalar `evaluate(..., breakdown=True)`
    result. Raises `Unsupported` when supplementary water is dosed."""
    inputs = result.proton_band_inputs
    if inputs is None or result.contributions is None:
        raise Unsupported("the result carries no pH block or contributions "
                          "(evaluate with breakdown=True)")
    parameters = result.parameters
    for product in formulation.products:
        if (product.is_supplemental_water
                and formulation.is_enabled(product, parameters)
                and result.proportions.get(product.name, 0.0)):
            raise Unsupported(
                f"{product.name} is dosed: a concentrate factor assumes the "
                "base water only")
    block = inputs.pH_block
    acid_names = tuple(product.name for product, _ in inputs.acids)
    calls = block.recorded_calls()
    water_labels = frozenset(
        kwargs["label"] for method, kwargs in calls
        if method == "add_water_carbon")
    # Pair ions by source: non-acid contributions, ppm x volume.
    pair_calls: list[tuple[str, dict]] = []
    for name, nutrients in result.contributions.items():
        if name in acid_names:
            continue
        moles = _pair_moles(nutrients, block.volume_l)
        if any(moles.values()):
            pair_calls.append(("add_pair_ions", {**moles, "label": name}))
    kept = [call for call in calls
            if not (call[0] == "add_pair_ions" and call[1].get("label") is None)]
    unlabelled = [m for m, kw in kept if kw.get("label") is None]
    if unlabelled:
        raise Unsupported(f"unlabelled pH-block calls: {sorted(set(unlabelled))}")
    template = block.replay_calls(kept + pair_calls)
    labels = frozenset(label for label in template.labels() if label)
    labels |= {kw["label"] for m, kw in pair_calls}
    product_labels = frozenset(
        label for label in labels
        if label not in water_labels and label not in acid_names)
    base_waters = tuple(product for product in formulation.products
                        if product.is_base_water
                        and result.proportions.get(product.name, 0.0))
    replay = Replay(
        template=template, inputs=inputs, contributions=result.contributions,
        contributions_low=result.contributions_low,
        contributions_high=result.contributions_high,
        product_labels=product_labels, water_labels=water_labels,
        acid_labels=acid_names,
        molarity={product.name: derive_acid_stock(product.acid_stock).molarity
                  for product, _ in inputs.acids},
        proportion={product.name: proportion
                    for product, proportion in inputs.acids},
        base_quarts=formulation.settings.quarts, base_waters=base_waters)
    replay.pass1_production = pass1_doses(replay, 1.0)
    return replay


def strength_block(replay: Replay, x: float,
                   acid_factor: dict[str, float]) -> PHBlock:
    """The production mix with every non-water, non-acid product at strength
    `x`, each acid's ions at `acid_factor[name]`, waters and volume unchanged."""
    scale = {label: x for label in replay.product_labels}
    scale.update({name: acid_factor.get(name, 0.0)
                  for name in replay.acid_labels})
    return replay.template.rerun(scale_labels=scale)


def _raw_doses(replay: Replay, block: PHBlock) -> dict[str, float]:
    run = block.band_run()
    return {product.name: proton_band._raw_dose(
        run, product, replay.proportion[product.name],
        replay.molarity[product.name], replay.pH)
        for product, _ in replay.inputs.acids}


def pass1_doses(replay: Replay, x: float) -> dict[str, float]:
    """Raw dose (mL) of each acid sized on the state at strength `x` with no
    acid ions in it."""
    return _raw_doses(replay, strength_block(replay, x, {}))


def sized_state(replay: Replay, x: float) -> tuple[PHBlock, dict[str, float]]:
    """(block, acid factors) for strength `x` with the acid ions of its own
    pass-1 dose; the block's own central doses are `_raw_doses(...)`."""
    first = pass1_doses(replay, x)
    factors = {name: (first[name] / replay.pass1_production[name]
                      if replay.pass1_production[name] else 0.0)
               for name in replay.acid_labels}
    return strength_block(replay, x, factors), factors


def band_inputs(replay: Replay, block: PHBlock) -> BandInputs:
    return dataclasses.replace(replay.inputs, pH_block=block)


# -- EDTA check --------------------------------------------------------------


def _scaled_tables(replay: Replay, k: float) -> dict[str, dict]:
    def scale(table):
        return {name: {nutrient: value * (1.0 if name in replay.water_labels
                                          else k)
                       for nutrient, value in nutrients.items()}
                for name, nutrients in table.items()}
    return {"contributions": scale(replay.contributions),
            "contributions_low": scale(replay.contributions_low),
            "contributions_high": scale(replay.contributions_high)}


def edta_check(formulation, result, replay: Replay, k: float, pH: float,
               ionic_strength: float,
               baseline: dict[str, float]) -> dict[str, Any]:
    """Every EDTA-held metal of the concentrate at factor `k`, speciated at the
    concentrate's pH and ionic strength: k x the products' metals, Ca, Mg and
    EDTA, 1x water. FeNa-EDDHA and other non-EDTA chelates are excluded as
    `chelation.analyze` does. A metal fails when its share is more than
    `EDTA_DROP_WARN` below `baseline` (its chelated share at the 1x recipe)."""
    tables = _scaled_tables(replay, k)
    ca_mg = {metal: sum(nutrients.get(metal, 0.0)
                        for nutrients in tables["contributions"].values())
             for metal in chelation.COMPETITORS}
    scaled = dataclasses.replace(
        result, ppm={**result.ppm, **ca_mg}, ionic_strength=ionic_strength,
        **tables)
    report = chelation.analyze(scaled, formulation.products)
    eq = chelation.equilibrium(report.totals, report.edta_total, pH,
                               ionic_strength)
    chelated = {metal: float(share) for metal, share in eq.chelated.items()}
    failing = sorted(metal for metal, share in chelated.items()
                     if share < baseline.get(metal, 0.0) - EDTA_DROP_WARN)
    return {"pH": float(pH), "ionic_strength": float(ionic_strength),
            "chelated": chelated,
            "baseline": {metal: float(baseline[metal]) for metal in chelated
                         if metal in baseline},
            "precipitated": {m: float(v) for m, v in eq.precipitated.items()},
            "failing": failing, "ok": not failing,
            "edta_mol_l": float(report.edta_total)}


# -- the report --------------------------------------------------------------


EDTA_DROP_WARN = 0.05
"""A concentrate's EDTA-held metal fails when its chelated share is more than
this (absolute) below its own share at the 1x recipe. The comparison is with
1x, not a fixed share, because a metal can sit below a fixed target at 1x
already."""

_BAND_KEYS = ("central", "worst_low", "worst_high", "rss_low", "rss_high")


def _state_pH(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def _number(value):
    return None if value is None else float(value)


def state_band(replay: Replay, x: float, result=None):
    """(block, BandReport) of the mix at strength `x` with its acid sized.
    Strength 1 is production itself (`result`'s own block and report)."""
    if x == 1.0 and result is not None:
        return replay.inputs.pH_block, result.proton_band_report
    block, _ = sized_state(replay, x)
    return block, proton_band.compute(band_inputs(replay, block))


def _stage_out(stage: dict) -> dict:
    out = {"label": stage["label"],
           "add": {n: float(v) for n, v in stage["add"].items()},
           "cumulative": {n: float(v) for n, v in stage["cumulative"].items()},
           "exchange_fraction": float(stage["exchange_fraction"])}
    if "within_bin" in stage:
        out["within_bin"] = bool(stage["within_bin"])
    out.update({key: _state_pH(stage[key]) for key, _ in STAGE_PH_STATES})
    return out


def _band_out(acid_band: dict) -> dict:
    return {name: {"unit": info["unit"], "molarity": float(info["molarity"]),
                   **{key: float(info[key]) for key in _BAND_KEYS}}
            for name, info in acid_band.items()}


def concentrate_state(formulation, result, replay: Replay, k: float,
                      baseline: dict[str, float]) -> dict[str, Any]:
    """One concentrate factor: the strength-k state's own acid band and stages,
    the concentrate's pH at its central dose and the EDTA check against the
    1x shares in `baseline`."""
    block, band = state_band(replay, float(k), result)
    stages = [_stage_out(stage) for stage in band.acid_dose_stages]
    central = next((stage for stage in stages
                    if stage["label"].startswith("Expected")), None)
    rested = central["predicted_pH"] if central else None
    edta = None
    if rested is not None:
        strength = block.rerun(pH=rested).ionic_strength
        edta = edta_check(formulation, result, replay, k, rested, strength,
                          baseline)
    return {"factor": k, "acid_dose_band": _band_out(band.acid_dose_band),
            "stages": stages,
            "concentrate_pH": ({key: central[key] for key, _ in STAGE_PH_STATES}
                               if central else None),
            "edta": edta}


def provisional_basis(replay: Replay) -> tuple[bool, str]:
    """(provisional, one line naming the water and its alkalinity)."""
    parts, inferred = [], False
    for water in replay.base_waters:
        carbonate = water.carbonate or {}
        measured = carbonate.get("alkalinity_mg_l_as_caco3")
        guess = carbonate.get("inferred_alkalinity_mg_l_as_caco3")
        if measured is None and guess is not None:
            inferred = True
            parts.append(f"{water.name}: inferred alkalinity {guess:.1f} "
                         "mg/L as CaCO3")
        elif measured is not None:
            parts.append(f"{water.name}: measured alkalinity {measured:g} "
                         "mg/L as CaCO3")
        else:
            parts.append(f"{water.name}: alkalinity from its HCO3 analysis")
    return inferred, "; ".join(parts)


def strength_state(replay: Replay, result, strength: float,
                   central_by_k: dict[float, dict[str, float]],
                   ) -> dict[str, Any]:
    """One dilution target: the feed state's band, and per concentrate factor
    k >= strength the staged top-up per qt of end volume. The concentrate
    supplies (strength / k) x its own central dose, assuming it got that
    dose."""
    _, band = state_band(replay, strength, result)
    quarts = replay.base_quarts
    per_k = {}
    for k, central in central_by_k.items():
        if strength > k:
            continue
        supplied = {name: strength / k * value
                    for name, value in central.items()}

        def top(name: str, value: float) -> float:
            return max(float(value) - supplied[name], 0.0) / quarts

        topup = {name: {key: top(name, info[key]) for key in _BAND_KEYS}
                 for name, info in band.acid_dose_band.items()}
        stages, previous = [], dict.fromkeys(central, 0.0)
        for stage in band.acid_dose_stages:
            entry = _stage_out(stage)
            cumulative = {name: top(name, value)
                          for name, value in stage["cumulative"].items()}
            entry["cumulative"] = cumulative
            entry["add"] = {name: cumulative[name] - previous.get(name, 0.0)
                            for name in cumulative}
            stages.append(entry)
            previous = cumulative
        per_k[str(int(k)) if float(k).is_integer() else str(k)] = {
            "topup_per_qt": topup, "topup_stages": stages}
    return {"strength": strength, "feed_band": _band_out(band.acid_dose_band),
            "by_factor": per_k}


def concentrate_report(formulation, result, factors=DEFAULT_FACTORS,
                       strengths: list[dict] | None = None) -> dict:
    """The block EXPORT carries as `snapshot["concentrate"]`. A recipe that
    gets none (supplementary water is dosed) returns
    `{"schema": 1, "unsupported_reason": ...}`."""
    try:
        replay = prepare(formulation, result)
    except Unsupported as exc:
        return {"schema": SCHEMA, "unsupported_reason": str(exc)}
    baseline = chelation.analyze(result, formulation.products
                                 ).at_feed_ph.chelated
    provisional, basis = provisional_basis(replay)
    states = [concentrate_state(formulation, result, replay, k, baseline)
              for k in factors]
    central_by_k = {state["factor"]: {name: info["central"] for name, info
                                      in state["acid_dose_band"].items()}
                    for state in states}
    out: dict[str, Any] = {
        "schema": SCHEMA, "base_quarts": replay.base_quarts,
        "acid": list(replay.acid_labels), "factors": states,
        "strengths": [], "provisional": provisional, "basis": basis,
        "edta_drop_warn": EDTA_DROP_WARN}
    for target in strengths or []:
        entry = strength_state(replay, result, float(target["strength"]),
                               central_by_k)
        entry["label"] = target["label"]
        out["strengths"].append(entry)
    return out
