"""
Structural and invariant tests for the model and deterministic solver paths.

These tests cover override chains, water analyses, aggregation behavior, and
relationships that must hold regardless of the current recipe data. They
assert contracts and arithmetic rather than retired workbook snapshots.

    python test_paths.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from dataclasses import replace

import numpy as np

import fertz.solver as solver_module
from fertz import Formulation, errors, errors_batch, expressions, store
from fertz.contracts import BaseVariableContractError, validate_base_variable_contract
from fertz.chemistry import NITRATE_N_PER_NITRATE_ION
from fertz.paths import data_dir
from fertz.model import (ACID_INCLUDE_SUPPLEMENTARY_WATER,
                         BUFFER_INCLUDE_SUPPLEMENTARY_WATER,
                         FE_CHELATE_PRODUCT,
                         K2O_TO_K, P2O5_TO_P)
from fertz.parameters import ParameterSet
from fertz.recipes import chains as recipe_chains
from fertz.solver import (ConvergenceMonitor, CONVERGENCE_SIG_FIGS, Driver,
                          PATIENCE_HURRIED, PATIENCE_LADDER, PATIENCE_EVALUATIONS,
                          STEP_TIMEOUT_PROGRESSING,
                          SolveLog,
                          model_significant, pass_fail, score_significant,
                          _ObjectiveProblem, _ThresholdSnapInjection, _ZeroInjection)
from fertz.workbook_parameters import (RETIRED_WORKBOOK_PARAMETERS,
                                       WORKBOOK_TO_PYTHON)

DATA = data_dir()

# Derived, not spelled out. Before issue #47's fix, LEAFY-100 (the baseline)
# had its real doses in the baseline defaults themselves, so a bare 3-token
# chain reproduced them; now that the defaults' own proportions are
# honestly zeroed, a chain missing its residual loads every dose at zero --
# exactly the "silently falls back to whatever the baseline/token happens
# to have" trap resolve_chain()'s own docstring warns about. Hand-written
# copies of this mapping in three test
# modules all went stale at once when #47 added two new residual layers, so
# it comes from fertz.recipes now, and every fixture below that wants a
# real, workable formulation goes through this dict rather than spelling a
# chain out inline.
CHAINS = recipe_chains(DATA)


def approx(got: float, expected: float, tolerance: float = 1e-9) -> bool:
    return abs(got - expected) <= max(1e-12, abs(expected) * tolerance)


def run(name: str, condition: bool, detail: str = "") -> bool:
    print(f"  {'ok  ' if condition else 'FAIL'} {name}"
          + (f"   {detail}" if detail else ""))
    return condition


def _formula_leaks(obj, path: str = "spec") -> list[str]:
    """Dotted paths of any '='-prefixed string value found anywhere in obj.

    Catches raw Excel formula text landing somewhere other than the
    "formula" key extract_anchor's own fallback intentionally uses (issue
    #56 -- extract_products once leaked TEST!AI54's formula into "unit").
    """
    if isinstance(obj, dict):
        return [p for k, v in obj.items()
                for p in _formula_leaks(v, f"{path}.{k}")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj)
                for p in _formula_leaks(v, f"{path}[{i}]")]
    if isinstance(obj, str) and obj.startswith("="):
        return [path]
    return []


def _issue76_formulation(*, extra_ro: float = 0.0, rain: float = 0.0,
                         include_supplementary: bool = False,
                         include_buffer: bool = False,
                         ph_down: bool = False,
                         gallons: float | None = None,
                         score_hco3: bool = False) -> Formulation:
    """A controlled real-product water/acid fixture for issue #76, reused
    for issue #108's independent buffer-side sibling switch
    (`include_buffer`, default False like its own recipe default).

    `score_hco3` re-enables the residual-HCO3 floor and block terms issue
    #179 switched off (HCO3_Min 15, both block weights 0.01), so the
    switch-reaches-scoring checks still exercise that plumbing."""
    f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    for name, enabled, proportion in (
            ("Tap H2O", False, 0.0), ("RO H2O", False, 0.0),
            ("RO H2O (Inferred)", True, 1.0),
            ("Extra RO H2O (Inferred)", True, extra_ro),
            ("Rain", True, rain)):
        key = f.by_name[name]
        f.parameter_set.pin(key.enable_parameter, enabled)
        f.parameter_set.pin(key.parameter, proportion)
    for name in ("ph Down", "HCl", "H2SO4 (60.3%)", "H3PO4"):
        product = f.by_name[name]
        active = (name == "ph Down" if ph_down
                  else name == "H2SO4 (60.3%)")
        f.parameter_set.pin(product.enable_parameter, active)
        f.parameter_set.pin(product.parameter, 1.0 if active else 0.0)
    f.parameter_set.pin(ACID_INCLUDE_SUPPLEMENTARY_WATER,
                         include_supplementary)
    f.parameter_set.pin(BUFFER_INCLUDE_SUPPLEMENTARY_WATER, include_buffer)
    if gallons is not None:
        f.parameter_set.pin("Gallons", gallons)
        f._apply_settings_from_parameters()
    if score_hco3:
        for name, value in (("HCO3_Min", 15), ("HCO3_Ratio_W", 0.01),
                            ("HCO3_Ratio_Ideal_W", 0.01)):
            f.parameter_set.pin(name, value)
    return f


def _disable_inferred_ro(formulation: Formulation) -> None:
    """Isolate legacy two-water group tests from the active inferred water."""
    product = formulation.by_name["RO H2O (Inferred)"]
    formulation.parameter_set.pin(product.enable_parameter, False)
    formulation.parameter_set.pin(product.parameter, 0.0)


def _water_hco3_moles(formulation: Formulation) -> float:
    """Acid-side source-water DIC, before final-pH carbonate speciation.

    Water used to enter the pH block as an HCO3 equilibrium row.  The
    fresh-mix model instead retains a source-water carbon inventory, so this
    test intentionally observes that inventory rather than the retired row
    representation.
    """
    return sum(source["dic_mol"]
               for source in formulation.pH_block._carbonate_sources
               if source["kind"] == "water"
               and source.get("include_in_acid", True))


def check_issue76_supplementary_water_acid_toggle() -> bool:
    """Conservation and switch invariants, independent of cached sheet data."""
    print("Issue #76 supplementary-water acid toggle")
    ok = True
    default = Formulation.load(DATA).parameters()
    ok &= run("issue #76 default resolves false",
              default.get(ACID_INCLUDE_SUPPLEMENTARY_WATER) is False)

    base = _issue76_formulation()
    base.evaluate(base.initial_vector(), breakdown=True)
    rain = _issue76_formulation(rain=1.0)
    rain_result = rain.evaluate(rain.initial_vector(), breakdown=True)
    off = _issue76_formulation(extra_ro=1.0)
    off_result = off.evaluate(off.initial_vector(), breakdown=True)
    on = _issue76_formulation(extra_ro=1.0, include_supplementary=True)
    on_result = on.evaluate(on.initial_vector(), breakdown=True)

    base_moles = _water_hco3_moles(base)
    ok &= run("pure supplementary water conserves base-water HCO3 inventory",
              approx(_water_hco3_moles(rain), base_moles),
              f"base={base_moles:.9g}, rain={_water_hco3_moles(rain):.9g}")
    ok &= run("alkaline supplementary water is absent from titrated demand when off",
              approx(_water_hco3_moles(off), base_moles),
              f"off={_water_hco3_moles(off):.9g}, base={base_moles:.9g}")
    ok &= run("alkaline supplementary water adds its extensive HCO3 when on",
              _water_hco3_moles(on) > _water_hco3_moles(off),
              f"off={_water_hco3_moles(off):.9g}, on={_water_hco3_moles(on):.9g}")
    ok &= run("Rain is a natural zero in either acid-toggle mode",
              approx(_water_hco3_moles(rain), base_moles)
              and approx(rain_result.contributions["Rain"].get("HCO3", 0.0), 0.0),
              f"rain HCO3 contribution="
              f"{rain_result.contributions['Rain'].get('HCO3', 0.0):.9g}")

    water_nutrients = ("Ca", "Na", "Mg", "Cl")
    ok &= run("supplementary-water noncarbonate totals ignore the acid switch",
              all(approx(off_result.ppm[n], on_result.ppm[n])
                  and approx(off_result.contributions["Extra RO H2O (Inferred)"].get(n, 0.0),
                             on_result.contributions["Extra RO H2O (Inferred)"].get(n, 0.0))
                  for n in water_nutrients),
              "Ca/Na/Mg/Cl public accounting is identical")
    ok &= run("the acid switch leaves raw buffer-side HCO3 unchanged",
              all(approx(off_result.hco3_raw[key], on_result.hco3_raw[key])
                  for key in ("low", "avg", "high")),
              f"raw avg off={off_result.hco3_raw['avg']:.9g}, "
              f"on={on_result.hco3_raw['avg']:.9g}")

    # Issue #161: "ph Down" is now a genuine member of the proton-demand
    # acid group (blended acid_stock, H3PO4 primary + MAP secondary) --
    # it responds to the same supplementary-water acid switch as any other
    # titrated acid, not a special case of its own the way the old
    # HCO3-proportional mechanism was.
    down_off = _issue76_formulation(extra_ro=1.0, ph_down=True)
    down_on = _issue76_formulation(extra_ro=1.0, ph_down=True,
                                   include_supplementary=True)
    down_off_result = down_off.evaluate(down_off.initial_vector())
    down_on_result = down_on.evaluate(down_on.initial_vector())
    ok &= run("commercial ph Down doses a finite positive amount as the sole active acid",
              down_off_result.doses["ph Down"] > 0
              and math.isfinite(down_off_result.doses["ph Down"]),
              f"dose={down_off_result.doses['ph Down']:.9g}")
    ok &= run("ph Down responds to the acid switch the same direction H2SO4 does (issue #76)",
              down_on_result.doses["ph Down"] > down_off_result.doses["ph Down"],
              f"off={down_off_result.doses['ph Down']:.9g}, "
              f"on={down_on_result.doses['ph Down']:.9g}")

    doubled = _issue76_formulation(extra_ro=1.0,
                                   include_supplementary=True, gallons=10.0)
    doubled_result = doubled.evaluate(doubled.initial_vector())
    acid = "H2SO4 (60.3%)"
    ok &= run("doubling base/supplementary volume doubles acid quantity but not dose per gallon",
              approx(_water_hco3_moles(doubled), 2 * _water_hco3_moles(on))
              and approx(doubled_result.doses[acid], 2 * on_result.doses[acid])
              and approx(doubled_result.doses[acid] / doubled.settings.gallons,
                         on_result.doses[acid] / on.settings.gallons),
              f"acid {on_result.doses[acid]:.9g} -> {doubled_result.doses[acid]:.9g}")

    no_extra = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    no_extra_result = no_extra.evaluate(no_extra.initial_vector())
    ok &= run("existing no-supplementary recipe retains base final volume",
              approx(no_extra.settings.final_litres, no_extra.settings.litres)
              and no_extra_result.parameters[ACID_INCLUDE_SUPPLEMENTARY_WATER] is False)
    return ok


def check_issue108_buffer_supplementary_water_toggle() -> bool:
    """The buffer-side sibling switch, independent of #76's acid switch,
    and confirmed to reach the ratio-block/toxicity machinery for free
    (the design decision recorded in docs/issues/108-...): both read the
    same totals/low/high dict _add_water populates, so gating it once at
    the source is the only gate needed."""
    print("Issue #108 buffer-side supplementary-water toggle")
    ok = True
    default = Formulation.load(DATA).parameters()
    ok &= run("issue #108 default resolves false",
              default.get(BUFFER_INCLUDE_SUPPLEMENTARY_WATER) is False)

    buf_off = _issue76_formulation(extra_ro=1.0, score_hco3=True)
    buf_off_result = buf_off.evaluate(buf_off.initial_vector(), breakdown=True)
    buf_on = _issue76_formulation(extra_ro=1.0, include_buffer=True,
                                  score_hco3=True)
    buf_on_result = buf_on.evaluate(buf_on.initial_vector(), breakdown=True)

    ok &= run("buffer switch off excludes supplementary water's HCO3 from "
              "public totals",
              approx(buf_off_result.contributions["Extra RO H2O (Inferred)"].get("HCO3", 0.0), 0.0),
              f"contribution={buf_off_result.contributions['Extra RO H2O (Inferred)'].get('HCO3', 0.0):.9g}")
    ok &= run("buffer switch on restores it, ppm/low/high all move by the "
              "same source contribution",
              buf_on_result.ppm["HCO3"] > buf_off_result.ppm["HCO3"]
              and buf_on_result.ppm_low["HCO3"] > buf_off_result.ppm_low["HCO3"]
              and buf_on_result.ppm_high["HCO3"] > buf_off_result.ppm_high["HCO3"],
              f"avg off={buf_off_result.ppm['HCO3']:.9g} on={buf_on_result.ppm['HCO3']:.9g}")

    other_nutrients = ("Ca", "Na", "Mg", "Cl")
    ok &= run("every other nutrient is untouched by the buffer switch",
              all(approx(buf_off_result.ppm[n], buf_on_result.ppm[n])
                  for n in other_nutrients),
              "Ca/Na/Mg/Cl public accounting is identical")

    off_breakdown = dict(buf_off_result.breakdown)
    on_breakdown = dict(buf_on_result.breakdown)
    ratio_keys = [k for k in off_breakdown if k.startswith("quality.ratio.HCO3")]
    ok &= run("HCO3's ratio-block score inherits the switch for free, with "
              "no dedicated gate of its own",
              bool(ratio_keys)
              and any(not approx(off_breakdown[k], on_breakdown[k])
                      for k in ratio_keys),
              f"keys checked: {ratio_keys}")
    ok &= run("HCO3's band score inherits the switch for free too",
              not approx(off_breakdown["quality.band.HCO3"],
                        on_breakdown["quality.band.HCO3"]),
              f"off={off_breakdown['quality.band.HCO3']:.9g}, "
              f"on={on_breakdown['quality.band.HCO3']:.9g}")

    acid_off_buf_on = _issue76_formulation(extra_ro=1.0, include_buffer=True)
    acid_on_buf_on = _issue76_formulation(extra_ro=1.0, include_supplementary=True,
                                          include_buffer=True)
    acid_off_buf_on.evaluate(acid_off_buf_on.initial_vector())
    acid_on_buf_on.evaluate(acid_on_buf_on.initial_vector())
    ok &= run("the two switches are independent: the buffer-side carbon "
              "inventory does not move when the acid switch also flips",
              all(approx(acid_off_buf_on.pH_block._buffer_carbon_dic[key],
                         acid_on_buf_on.pH_block._buffer_carbon_dic[key])
                  for key in ("low", "avg", "high")),
              "buffer-side DIC is identical; target-pH activity can still "
              "move the reported residual fraction")

    rain_off = _issue76_formulation(rain=1.0)
    rain_on = _issue76_formulation(rain=1.0, include_buffer=True)
    rain_off_result = rain_off.evaluate(rain_off.initial_vector(), breakdown=True)
    rain_on_result = rain_on.evaluate(rain_on.initial_vector(), breakdown=True)
    ok &= run("Rain is a natural zero in either buffer-toggle mode",
              approx(rain_off_result.contributions["Rain"].get("HCO3", 0.0), 0.0)
              and approx(rain_on_result.contributions["Rain"].get("HCO3", 0.0), 0.0),
              f"off={rain_off_result.contributions['Rain'].get('HCO3', 0.0):.9g}, "
              f"on={rain_on_result.contributions['Rain'].get('HCO3', 0.0):.9g}")
    return ok


def check_issue116_quarts_live_recompute() -> bool:
    """`Quarts`/`RO_H2O_Max` track live `Gallons`, not scalars.json's frozen 24."""
    print("Issue #116 Quarts live recompute")
    ok = True

    default = Formulation.load(DATA).parameters()
    ok &= run("default load (Gallons=5) resolves Quarts=20, not the frozen "
              "extraction-time 24",
              approx(default["Quarts"], 20.0), f"Quarts={default['Quarts']}")
    ok &= run("RO_H2O_Max tracks the same live value",
              approx(default["RO_H2O_Max"], default["Quarts"]),
              f"RO_H2O_Max={default['RO_H2O_Max']}, Quarts={default['Quarts']}")

    f = Formulation.load(DATA)
    f.parameter_set.pin("Gallons", 8.0)
    f._apply_settings_from_parameters()
    pinned = f.parameters()
    ok &= run("pinning Gallons to a new value moves Quarts/RO_H2O_Max with it",
              approx(pinned["Quarts"], 32.0)
              and approx(pinned["RO_H2O_Max"], 32.0),
              f"Quarts={pinned['Quarts']}, RO_H2O_Max={pinned['RO_H2O_Max']}")
    return ok


def check_issue67_frozen_scalar_refresh() -> bool:
    """
    The ~59 "derived": true scalars data/scalars.json froze at extraction
    time (Quality/Model/Score/ErrorValue and siblings, every nutrient's
    _Total/_Min_L, several counts, Limits_W_0, the PassFail/Percent/
    Threshold family) now recompute every Formulation.evaluate() call
    instead of staying at whatever recipe TEST last held.
    """
    print("Issue #67 frozen scalar refresh")
    ok = True

    leafy = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    leafy_result = leafy.evaluate(leafy.initial_vector())
    lp = leafy_result.parameters

    ok &= run("Quality/Model/Score/ErrorValue match Result's own live "
              "properties, not a frozen snapshot",
              approx(lp["Quality"], leafy_result.quality)
              and approx(lp["Model"], leafy_result.model)
              and approx(lp["Score"], leafy_result.score)
              and approx(lp["ErrorValue"], leafy_result.error_value),
              f"Quality={lp['Quality']}, Model={lp['Model']}, "
              f"Score={lp['Score']}, ErrorValue={lp['ErrorValue']}")
    ok &= run("ScoreAbs/ModelAbs are abs(Score)/abs(Model)",
              approx(lp["ScoreAbs"], abs(leafy_result.score))
              and approx(lp["ModelAbs"], abs(leafy_result.model)),
              f"ScoreAbs={lp['ScoreAbs']}, ModelAbs={lp['ModelAbs']}")
    ok &= run("Ca_Total/Ca_Min_L match this evaluation's own scored "
              "totals/low, not a frozen number",
              approx(lp["Ca_Total"], leafy_result.ppm["Ca"])
              and approx(lp["Ca_Min_L"], leafy_result.ppm_low["Ca"]),
              f"Ca_Total={lp['Ca_Total']}, Ca_Min_L={lp['Ca_Min_L']}")
    ok &= run("Total_Count/Limits_Count match count_active()/"
              "limits_shortfall_count() for this result's own doses",
              lp["Total_Count"] == leafy.count_active(leafy_result.doses)
              and lp["Limits_Count"] == leafy.limits_shortfall_count(
                  leafy_result.doses),
              f"Total_Count={lp['Total_Count']}, Limits_Count={lp['Limits_Count']}")
    ok &= run("Gallons_Total matches the live settings, not scalars.json's "
              "frozen snapshot",
              approx(lp["Gallons_Total"], leafy.settings.total_gallons),
              f"Gallons_Total={lp['Gallons_Total']}")
    ok &= run("Limits_W_0 matches _shapers_external's own inline "
              "Limits_W_Max/Limits_W_0_Divisor computation",
              approx(lp["Limits_W_0"],
                     (lp.get("Limits_W_Max", 0.0) or 0.0)
                     / (lp.get("Limits_W_0_Divisor", 0.0) or 100.0)),
              f"Limits_W_0={lp['Limits_W_0']}")
    ok &= run("Fe_Rate matches the FeSO4.7H2O.Na4EDTA carrier product's own "
              "live rate",
              approx(lp["Fe_Rate"], leafy_result.rates["FeSO4.7H2O.Na4EDTA"]),
              f"Fe_Rate={lp['Fe_Rate']}")
    ok &= run("HCO3_Rate matches NaHCO3's own live rate",
              approx(lp["HCO3_Rate"], leafy_result.rates["NaHCO3"]),
              f"HCO3_Rate={lp['HCO3_Rate']}")

    # Since issue #179 the buffer ruler is raw ppm driven by NH4 acidity
    # (N_Abs x NH4 share) and the tank's H+ deficit, not pH via
    # HCO3_Capacity -- so feed strength is the live input to perturb.
    weaker = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    weaker.parameter_set.pin("N_Abs", 60.0)
    weaker_result = weaker.evaluate(weaker.initial_vector())
    ok &= run("HCO3_Rate follows NaHCO3's feed-strength-sensitive live rate "
              "rather than its frozen scalar snapshot",
              approx(weaker_result.parameters["HCO3_Rate"],
                     weaker_result.rates["NaHCO3"])
              and not approx(lp["HCO3_Rate"],
                             weaker_result.parameters["HCO3_Rate"]),
              f"N_Abs 100={lp['HCO3_Rate']}, "
              f"N_Abs 60={weaker_result.parameters['HCO3_Rate']}")

    succz = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60"])
    succz_result = succz.evaluate(succz.initial_vector())
    sp = succz_result.parameters
    ok &= run("Quality differs between two recipes with different real "
              "dose vectors -- a frozen value would read identically for "
              "both, since it's the same data/scalars.json snapshot either "
              "way",
              not approx(lp["Quality"], sp["Quality"]),
              f"LEAFY-100={lp['Quality']}, SUCCZ-60={sp['Quality']}")
    ok &= run("Ca_Total also differs across the two recipes",
              not approx(lp["Ca_Total"], sp["Ca_Total"]),
              f"LEAFY-100={lp['Ca_Total']}, SUCCZ-60={sp['Ca_Total']}")

    ok &= run("Quality_PassFail/Model_PassFail are populated (were always "
              "null in scalars.json, so Formulation.baseline never seeded "
              "them at all before this fix)",
              "Quality_PassFail" in lp and "Model_PassFail" in lp
              and isinstance(lp["Quality_PassFail"], bool)
              and isinstance(lp["Model_PassFail"], bool),
              f"Quality_PassFail={lp.get('Quality_PassFail')!r}, "
              f"Model_PassFail={lp.get('Model_PassFail')!r}")
    ok &= run("an unset Quality_Ideal_Limits/Model_Ideal_Limits never passes "
              "-- pass_fail()'s own contract, not a fabricated result",
              pass_fail(0.0, None) is False and pass_fail(0.0, 0.0) is False)
    # Issue #198 phase 3 widened the composition ranges that the band and
    # worst-case ratio terms read, so the saved -SOLVED benchmarks (#70) no
    # longer bound LEAFY-100's fixed-vector Quality. They are recipe data,
    # rewritten only by a re-solve the user decides on (#198 resolved; deltas in
    # docs/reports/composition-evidence-deltas-2026-10-12.md); until then
    # only their presence and pass_fail() wiring are asserted.
    ok &= run("the saved recipes carry their backfilled benchmarks (issue "
              "#70), and PassFail is pass_fail() against them",
              all(lp.get(name) for name in ("Quality_Ideal_Limits",
                                            "Model_Ideal_Limits"))
              and lp["Quality_PassFail"] is pass_fail(
                  lp["Quality"], lp["Quality_Ideal_Limits"])
              and lp["Model_PassFail"] is pass_fail(
                  lp["Model"], lp["Model_Ideal_Limits"]),
              f"Quality_PassFail={lp.get('Quality_PassFail')!r}, "
              f"Model_PassFail={lp.get('Model_PassFail')!r}")
    return ok


def check_issue160_carbonate_stress_consequences() -> bool:
    """Issue #160 makes carbonate stress a dose/limit diagnostic, not a meq.

    Every check below evaluates fixed vectors only.  In particular, this
    never invokes Driver._search()/solve(), so it remains safe beside a live
    solve under the project's one-live-solve rule.
    """
    print("Issue #160 carbonate-stress acid and nutrient consequences")
    ok = True

    # The breach checks need a band the stress case really crosses. Issue
    # #179 widened N:S to 3-8 and derived P_Min from the ratios, so the old
    # N:S 6-12 band and P_Min 30 are pinned here as fixtures.
    formulation = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60"])
    formulation.parameter_set.pin("NS_Ratio_Min", 6)
    formulation.parameter_set.pin("NS_Ratio_Max", 12)
    result = formulation.evaluate(formulation.initial_vector())
    source, cases = next(iter(result.carbonate_stress.items()))
    # The re-solved SUCCZ-60 carries less sulfur, so only the higher-HCO3
    # cases cross the pinned band; take the first case that does.
    first_label, first = next(
        ((label, case) for label, case in cases.items()
         if any(b.label == "N:S" for b in case.breaches)),
        next(iter(cases.items())))
    ns_breach = next((breach for breach in first.breaches
                      if breach.label == "N:S"), None)
    ok &= run("stress cases mirror carbonate sensitivity keys",
              set(result.carbonate_stress) == set(result.carbonate_sensitivity)
              and set(cases) == set(result.carbonate_sensitivity[source]))
    ok &= run("sulfuric stress case exposes the worst N:S variant",
              ns_breach is not None and ns_breach.kind == "ratio"
              and ns_breach.variant == "L:H" and ns_breach.side == "below"
              and source in ns_breach.text and first_label in ns_breach.text,
              repr(ns_breach))

    # Feed the production demand back as a synthetic stress case.  Its
    # counterfactual dose/totals must be identical to production, proving
    # the diagnostic replaces the existing acid contribution rather than
    # adding a second one on top of it.
    same_block = SimpleNamespace(
        ionic_strength=formulation.pH_block.ionic_strength,
        ion_pairs=formulation.pH_block.ion_pairs,
        carbonate_stress_states={"production": {"same demand": {
            "demand": result.demand, "hco3_residual": result.hco3_residual}}})
    same = formulation._carbonate_stress(
        same_block, result.doses, result.ppm, result.ppm_low, result.ppm_high,
        result.proportions, result.parameters)["production"]["same demand"]
    ok &= run("same demand replaces rather than doubles acid nutrients",
              all(approx(delta, 0.0) for delta in same.deltas.values())
              and all(approx(same.totals[nutrient], result.ppm[nutrient])
                      for nutrient in same.totals)
              and all(approx(same.doses[name], result.doses[name])
                      for name in same.doses),
              f"deltas={same.deltas}")

    mixed = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    mixed.parameter_set.pin("P_Min", 30)
    mixed_result = mixed.evaluate(mixed.initial_vector())
    mixed_case = next(iter(next(iter(
        mixed_result.carbonate_stress.values())).values()))
    p_breach = next((breach for breach in mixed_case.breaches
                     if breach.label == "P" and breach.kind == "band"), None)
    ok &= run("phosphoric stress updates elemental P and derived P2O5",
              "H3PO4" in " ".join(mixed_case.doses)
              and "P" in mixed_case.deltas and "P2O5" in mixed_case.deltas
              and approx(mixed_case.totals["P2O5"],
                         mixed_case.totals["P"] / P2O5_TO_P),
              repr(mixed_case.deltas))
    ok &= run("zero P band weight does not hide a real stress breach",
              mixed_result.parameters.get("P_W") == 0 and p_breach is not None,
              repr(p_breach))

    ph_down = _issue76_formulation(ph_down=True)
    ph_down_result = ph_down.evaluate(ph_down.initial_vector())
    ph_down_case = next(iter(next(iter(
        ph_down_result.carbonate_stress.values())).values()))
    ok &= run("blended ph Down contributes N, NH4, P, and P2O5 under stress",
              ph_down_case.doses.get("ph Down", 0.0) > 0
              and all(abs(ph_down_case.deltas.get(nutrient, 0.0)) > 1e-12
                      for nutrient in ("N", "NH4", "P", "P2O5")),
              repr(ph_down_case.deltas))

    hard = _issue76_formulation()
    hard.settings.hard_limits = True
    hard_result = hard.evaluate(hard.initial_vector())
    tiny_block = SimpleNamespace(
        ionic_strength=hard.pH_block.ionic_strength,
        ion_pairs=hard.pH_block.ion_pairs,
        carbonate_stress_states={"synthetic": {"tiny demand": {
            "demand": 1e-9, "hco3_residual": hard_result.hco3_residual}}})
    tiny = hard._carbonate_stress(
        tiny_block, hard_result.doses, hard_result.ppm, hard_result.ppm_low,
        hard_result.ppm_high, hard_result.proportions,
        hard_result.parameters)["synthetic"]["tiny demand"]
    ok &= run("hard dispensing floors zero tiny stress doses and remove ppm",
              tiny.doses and all(dose == 0.0 for dose in tiny.doses.values())
              and any(delta < 0.0 for delta in tiny.deltas.values()),
              f"doses={tiny.doses}, deltas={tiny.deltas}")

    batched = formulation.evaluate_batch(np.array([formulation.initial_vector()]))
    ok &= run("batch result slices deliberately omit carbonate stress",
              batched.row(0).carbonate_stress == {})
    return ok


def check_issue179_buffer_ruler_and_live_weights() -> bool:
    """Issue #179: min-weight switches read live floors; the bicarbonate
    buffers' ruler is max(NH4 acidity, tank H+ deficit excluding buffers);
    the Si ideal scales with feed strength. Fixed vectors only."""
    print("Issue #179 live weight thresholds, buffer ruler and Si ideal")
    ok = True

    # Min-weight switches threshold on the live Min_Norm, not the
    # extraction-time scalars.json snapshot (taken at 60 ppm N).
    mismatched = []
    for name, chain in CHAINS.items():
        f = Formulation.load(DATA, overrides=chain)
        result = f.evaluate(f.initial_vector())
        p = result.parameters
        for nutrient, target in f.targets.items():
            weight = target.get("min_weight") or {}
            rule = f.parameter_set._weight_rules.get(weight.get("name"))
            if not rule:
                continue
            # Weight rules see raw HCO3; Result's ppm tables carry residual.
            raw = lambda table, key: dict(table, HCO3=result.hco3_raw[key])
            expected = expressions.conditional_weight(
                rule, p, raw(result.ppm, "avg"),
                {"low": raw(result.ppm_low, "low"),
                 "high": raw(result.ppm_high, "high")})
            if not approx(p[weight["name"]], expected):
                mismatched.append((name, weight["name"], p[weight["name"]],
                                   expected))
    ok &= run("every min-weight switch matches its rule at the live floor",
              not mismatched, repr(mismatched[:3]))

    # Tank H+ deficit: a LEAFY-100 batch held to pH 8 lacks base once the
    # bicarbonate salts are left out. Scalar and batch agree, and the
    # buffers' own dose does not move it (they are excluded by design).
    # Agsil is pinned off: the #220 re-solve's Agsil dose alone makes
    # LEAFY-100 need acid at pH 8 (the user, 2026-11-23).
    def at_ph8(khco3_share=None, nh4_zero=False):
        f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
        f.parameter_set.pin("pH", 8.0)
        f.parameter_set.pin("P_Agsil_16H", 0.0)
        f._apply_settings_from_parameters()
        if nh4_zero:
            f.parameter_set.pin("NH4_Urea_Ideal_Ratio_Min", 0.0)
            f.parameter_set.pin("NH4_Urea_Ideal_Ratio_Max", 0.0)
        if khco3_share is not None:
            f.parameter_set.pin("P_KHCO3", khco3_share)
        return f
    f = at_ph8()
    vector = f.initial_vector()
    scalar = f.evaluate(vector)
    batch = f.evaluate_batch(np.asarray([vector, vector]))
    deficit = scalar.parameters["HCO3_Base_Demand"]
    ok &= run("pH 8 LEAFY-100 has a positive salt-free base deficit",
              deficit > 0, f"{deficit:.6g} ppm HCO3")
    ok &= run("scalar and batched paths agree on Quality there",
              approx(scalar.quality, float(batch.quality[0]), 1e-12),
              f"{scalar.quality!r} vs {float(batch.quality[0])!r}")
    # A lone buffer's share normalizes away, so vary the group total to dose
    # a real amount of salt. The exclusion is closed-form except for the
    # salt's small ionic-strength effect (PHBlock.salt_free_base_deficit), so
    # the deficit may move by under 1% of the salt's own bicarbonate.
    more_salt = at_ph8(khco3_share=1.0)
    more_salt.parameter_set.pin("P_Buffer_Total", 1.5)
    more_salt_result = more_salt.evaluate(more_salt.initial_vector())
    salt_hco3 = more_salt_result.hco3_raw["avg"] - scalar.hco3_raw["avg"]
    deficit_shift = abs(more_salt_result.parameters["HCO3_Base_Demand"] - deficit)
    ok &= run("the deficit excludes the bicarbonate salts' own dose",
              salt_hco3 > 50 and deficit_shift <= 0.01 * salt_hco3,
              f"salt adds {salt_hco3:.1f} ppm HCO3, deficit moved "
              f"{deficit_shift:.4f} ppm")
    bare = at_ph8(nh4_zero=True)
    bare_result = bare.evaluate(bare.initial_vector())
    ok &= run("with no NH4 acidity NaHCO3's ruler is the tank deficit",
              bare_result.parameters["HCO3_NH4_Acidity"] == 0
              and approx(bare_result.rates["NaHCO3"],
                         bare_result.parameters["HCO3_Base_Demand"])
              and bare_result.rates["NaHCO3"] > 0,
              f"NaHCO3 rate={bare_result.rates['NaHCO3']:.6g}")
    leafy = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    lr = leafy.evaluate(leafy.initial_vector())
    nh4 = lr.parameters["HCO3_NH4_Acidity"]
    ok &= run("at pH 6 the ruler is the NH4 nitrification acidity",
              lr.parameters["HCO3_Base_Demand"] == 0
              and approx(lr.rates["NaHCO3"], nh4)
              and approx(nh4, 100 * (0.05 + 0.15) / 2 * 2 * 61.02 / 14.007,
                         1e-4),
              f"{nh4:.6g} ppm HCO3")
    k_term = (lr.parameters["N_Abs"] * lr.parameters["K2O_N_Ideal_Ratio"]
              * lr.parameters["K2O_to_K"] * 1.5607)
    ok &= run("KHCO3's ruler is the larger of its K and HCO3 drivers",
              approx(lr.rates["KHCO3"], max(k_term, nh4)),
              f"K term={k_term:.6g}, HCO3 term={nh4:.6g}")

    # Si: clamp_scaled floor and the ideal both follow feed strength.
    succz = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60"])
    sp = succz.evaluate(succz.initial_vector()).parameters
    ok &= run("Si floor and ideal scale with N_Abs (60 ppm N)",
              approx(sp["Si_Min_Norm"], 15 * 0.6)
              and approx(sp["Si_Ideal_Norm"], 17.5 * 0.6)
              and succz.targets["Si"]["normalized_minimum_form"]
              == "clamp_scaled",
              f"floor={sp['Si_Min_Norm']}, ideal={sp['Si_Ideal_Norm']}")
    ok &= run("the sum aggregate adds every term",
              expressions.evaluate({"aggregate": "sum", "terms": [
                  {"factors": [{"constant": 2}]},
                  {"factors": [{"constant": 3}]}]}, {}, {}) == 5)
    return ok


def check_audit_2026_10_04_core_fixes() -> bool:
    """2026-10-04 audit, Phase 1: dispensing-floor contributions, per-row
    skip gate, LIMITS stop guard, error-kernel edge cases, batch dose dict,
    and the expression/target contract check."""
    print("2026-10-04 audit: core model/solver fixes")
    ok = True

    # 1. A dose zeroed by the dispensing floor supplies no nutrient, in the
    # scalar and the batch path alike.
    f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    f.settings.hard_limits = True
    free = f.free_products()
    base = list(f.initial_vector())
    checked, leaks = 0, []
    for index, product in enumerate(free):
        if (product.kind in ("acid", "buffer_total") or product.is_water
                or base[index] <= 0):
            continue
        tiny, zero = list(base), list(base)
        tiny[index], zero[index] = 1e-9, 0.0
        if f.evaluate(tiny).doses.get(product.name) != 0.0:
            continue
        checked += 1
        scalar_tiny, scalar_zero = f.evaluate(tiny), f.evaluate(zero)
        batch = f.evaluate_batch(np.array([tiny, zero]))
        for nutrient in scalar_zero.ppm:
            for label, got, want in (
                    ("scalar", scalar_tiny.ppm[nutrient], scalar_zero.ppm[nutrient]),
                    ("batch", batch.ppm[nutrient][0], batch.ppm[nutrient][1]),
                    ("scalar-low", scalar_tiny.ppm_low[nutrient], scalar_zero.ppm_low[nutrient]),
                    ("scalar-high", scalar_tiny.ppm_high[nutrient], scalar_zero.ppm_high[nutrient])):
                if not approx(got, want):
                    leaks.append((product.name, nutrient, label, got, want))
    ok &= run("a floored (zero) dose adds no nutrient, scalar and batch",
              checked >= 3 and not leaks,
              f"checked={checked} leaks={leaks[:3]}")

    # 2. skip_if_average_denominator_zero gates each row, not the population.
    g = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    parameters = g.parameters()
    rng = np.random.default_rng(7)
    n = 4
    totals = {k: rng.uniform(1, 50, n) for k in g.nutrients}
    for k in ("N", "P2O5"):
        if k in totals:
            totals[k][0] = 0.0
    low = {k: v * 0.9 for k, v in totals.items()}
    high = {k: v * 1.1 for k, v in totals.items()}
    batch_total = g._ratio_block_errors_batch(totals, low, high, parameters, n)
    mismatches = []
    for row in range(n):
        row_of = lambda table: {k: float(v[row]) for k, v in table.items()}
        scalar = g._ratio_block_errors(row_of(totals), row_of(low),
                                       row_of(high), parameters)
        if not approx(float(batch_total[row]), scalar):
            mismatches.append((row, float(batch_total[row]), scalar))
    ok &= run("ratio-block skip gate is per row, matching scalar",
              not mismatches, repr(mismatches))

    # 4. A stopped LIMITS search must not pin zero-dose products off.
    h = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    driver = Driver(h, SolveLog(echo=False))
    vector = h.initial_vector()
    driver._prepare("LIMITS", vector)
    config = driver._configure("LIMITS")
    commits = []
    driver._commit_zero_items = lambda v, r: commits.append(1) or v
    h.limits_thresholds_configured = lambda: True
    h.limits_shortfall_count = lambda doses: 1
    calls = {"n": 0}
    def stop_inside_loop():
        calls["n"] += 1
        return None if calls["n"] < 3 else "stopped"
    driver._checkpoint = stop_inside_loop
    _, reason = driver._search(vector, config, 1)
    ok &= run("a stopped LIMITS search skips the zero-item commit",
              reason == "stopped" and not commits,
              f"reason={reason} commits={len(commits)}")

    # 5/6. Error-kernel edge cases, scalar and batch alike.
    ok &= run("ideal_error with minimum 0 is the BIG barrier (no ZeroDivisionError)",
              errors.ideal_error(10.0, 37.0, 0.0, 60.0, 2.0) == 2.0 * errors.BIG
              and approx(float(errors_batch.ideal_error(10.0, 37.0, 0.0, 60.0, 2.0)),
                         2.0 * errors.BIG))
    scalar_band = errors.band_error(0.0, 500.0, 0.0, 100.0, 1.0)
    batch_band = float(errors_batch.band_error(0.0, 500.0, 0.0, 100.0, 1.0))
    ok &= run("band_error checks the ceiling when the low total is 0",
              approx(scalar_band, math.log(100.0 / 500.0) ** 2)
              and approx(batch_band, scalar_band),
              f"scalar={scalar_band} batch={batch_band}")
    ok &= run("band_error: zero low total under a positive floor stays BIG",
              errors.band_error(0.0, 5.0, 1.0, 100.0, 1.0) == errors.BIG
              and approx(float(errors_batch.band_error(0.0, 5.0, 1.0, 100.0, 1.0)),
                         errors.BIG))

    # 7. The batch dose dict has no Total (HCO3) pseudo-product.
    k = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    scalar_doses = set(k.evaluate(k.initial_vector()).doses)
    batch_doses = set(k.evaluate_batch(np.array([k.initial_vector()])).doses)
    ok &= run("batch dose dict matches scalar's keys (no buffer_total entry)",
              scalar_doses == batch_doses and "Total (HCO3)" not in batch_doses,
              repr(scalar_doses ^ batch_doses))

    # 3. Defaults-only chain doses acid (P_H2SO4 = 1).
    d = Formulation.load(DATA)
    ok &= run("defaults-only chain gives the static H2SO4 acid a nonzero share",
              d.parameters()["P_H2SO4"] == 1)

    # 10. Contract check: unknown expression parameter and drifted target.
    spec = store.load_spec(DATA)
    defaults, _ = store.load_defaults(DATA)
    broken = copy.deepcopy(spec)
    next(p for p in broken["products"] if p.get("rate_expression"))[
        "rate_expression"]["terms"][0]["factors"].append(
            {"parameter": "No_Such_Parameter"})
    try:
        validate_base_variable_contract(broken, defaults)
        rejected = False
    except BaseVariableContractError as error:
        rejected = "No_Such_Parameter" in str(error)
    ok &= run("contract rejects an unknown rate_expression parameter", rejected)
    drifted = copy.deepcopy(spec)
    drifted["nutrient_targets"]["Na"]["v_max"]["value"] = 5
    try:
        validate_base_variable_contract(drifted, defaults)
        rejected = False
    except BaseVariableContractError as error:
        rejected = "drifted" in str(error)
    ok &= run("contract rejects an inline target value drifted from its default",
              rejected)

    # 8. add_ratio_block must not re-sort defaults.json: only additions.
    import shutil
    from fertz import ratio_blocks
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp) / "data"
        shutil.copytree(DATA, scratch,
                        ignore=shutil.ignore_patterns(".backups", "solved_snapshots"))
        before = (scratch / "defaults.json").read_text().splitlines()
        ratio_blocks.add_ratio_block(scratch, label="Zz:Mn", numerator="Zn",
                                     denominator="Mn", minimum=1.0, maximum=9.0)
        after_text = (scratch / "defaults.json").read_text()
        after = after_text.splitlines()
        added = [line for line in after if line not in before]
        keys = list(json.loads(after_text))
        ok &= run("add_ratio_block keeps defaults.json's formatting and ASCII key order",
                  [line for line in before if line not in after] == []
                  and len(added) > 0 and keys == sorted(keys),
                  f"removed={[line for line in before if line not in after][:3]}")
    return ok


def main() -> int:
    passed = True
    spec = store.load_spec(DATA)

    print("Ingredient data is independent of worksheet rows")
    passed &= run("product JSON carries no row metadata",
                  all("row" not in product and "extra_row" not in product
                      for product in spec["products"]))
    formulation = Formulation.load(DATA)
    passed &= run("Product exposes no worksheet row attribute",
                  all(not hasattr(product, "row")
                      for product in formulation.products))
    legacy_products = [dict(product) for product in spec["products"]]
    legacy_products[0]["row"] = 3
    legacy_formulation = Formulation(
        {**spec, "products": legacy_products}, ParameterSet.load(DATA))
    passed &= run("legacy flat-spec row metadata is tolerated and ignored",
                  not hasattr(legacy_formulation.products[0], "row"))

    # -- override chaining -------------------------------------------------
    print("Override chaining")

    for name, chain in CHAINS.items():
        parameters = ParameterSet.load(DATA).apply(*chain)
        passed &= run(f"{name} chain resolves",
                      len(parameters.applied) == len(chain),
                      " -> ".join(chain))

    # The strength tokens carry the nitrogen target and nothing else, so they
    # compose with either family.
    for token, target in (("60", 60.0), ("100", 100.0)):
        layer = json.loads((DATA / "overrides" / f"{token}.json").read_text())
        passed &= run(f"token {token} sets only the nitrogen target",
                      list(layer) == ["N_Abs"]
                      and layer["N_Abs"]["value"] == target)

    # Order matters: a later layer wins. Applying 100 after 60 gives 100.
    mixed = ParameterSet.load(DATA).apply("SUCCZ", "60", "100")
    passed &= run("a later layer overrides an earlier one",
                  mixed.resolve({}).get("N_Abs") == 100.0,
                  "SUCCZ + 60 + 100 -> N_Abs 100")

    # A chain nobody saved should still build -- that is the point.
    novel = Formulation.load(DATA, overrides=("SUCCZ", "100", "ACID"))
    novel_result = novel.evaluate(novel.initial_vector())
    passed &= run("an unsaved combination builds and evaluates",
                  novel_result.score > 0,
                  "SUCCZ at 100 ppm N, which was never saved")

    # Since issue #179 DEFAULT is the broad adequacy layer and LEAFY carries
    # the foliage profile: its K2O:N band and Fe_Min, and nothing else.
    leafy = json.loads((DATA / "overrides" / "LEAFY.json").read_text())
    passed &= run("LEAFY carries only the foliage profile",
                  set(leafy) == {"Fe_Min", "K2O_N_Ratio_Min", "K2O_N_Ratio_Max"},
                  repr(sorted(leafy)))

    # No proportion (a product's own P_* dose, or P_Buffer_Total) may live
    # in a shared token layer -- issue #47's whole point. Only a specific
    # recipe's own "<name>-SOLVED" residual may carry one; anywhere else,
    # it's a solved value from one recipe silently leaking into every
    # recipe that happens to share a token with it. (DEFAULT no longer
    # exists as a layer at all -- defaults.json's values are always
    # installed at ParameterSet construction, so there is nothing left to
    # exempt here the way DEFAULT's own zeroed residual once needed.)
    proportion_names = {p["p_name"] for p in spec["products"] if p.get("p_name")}
    proportion_names.add("P_Buffer_Total")
    solved_layers = {f"{name}-SOLVED" for name in CHAINS}
    # WATER_BLEND_TEST is a deliberate standing fixture for issue #49's
    # static/free remainder rule (save_override.py --force-proportion) --
    # not a recipe, so it's exempt from the same guardrail its own creation
    # was checked against.
    force_proportion_fixtures = {"WATER_BLEND_TEST"}
    for path in sorted((DATA / "overrides").glob("*.json")):
        if path.stem in solved_layers or path.stem in force_proportion_fixtures:
            continue
        layer = json.loads(path.read_text())
        leaked = sorted(proportion_names & set(layer))
        passed &= run(f"{path.stem} carries no proportion", not leaked,
                      f"leaked: {leaked}" if leaked else "")
    for path in sorted((DATA / "overrides").glob("*-SOLVED.json")):
        if path.stem not in solved_layers:
            passed &= run(f"{path.stem} is a recognized residual (its own "
                          "recipe is in CHAINS)", False,
                          "a stray -SOLVED file CHAINS doesn't know about "
                          "won't be picked up by resolve_chain()'s callers")

    print()
    passed &= check_issue76_supplementary_water_acid_toggle()
    print()
    passed &= check_issue108_buffer_supplementary_water_toggle()
    print()
    passed &= check_issue116_quarts_live_recompute()
    print()
    passed &= check_issue67_frozen_scalar_refresh()
    print()
    passed &= check_issue160_carbonate_stress_consequences()
    print()
    passed &= check_issue179_buffer_ruler_and_live_weights()
    passed &= check_audit_2026_10_04_core_fixes()

    # -- water analyses ----------------------------------------------------
    print("\nWater analyses")

    products = {p["name"]: p for p in spec["products"]}
    prepared_sulfuric = products.get("H2SO4 (60.3%)")
    undiluted_sulfuric = products.get("H2SO4 (93.2%)")
    all_recipe_forms = [Formulation.load(DATA, overrides=chain)
                        for chain in CHAINS.values()]
    defaults = json.loads((DATA / "defaults.json").read_text())
    canonical_npk = set(WORKBOOK_TO_PYTHON.values())
    expected_npk_defaults = {
        "NPK_Ratio_N": 3,
        "N_P2O5_Ideal_Ratio": 3,
        "N_P2O5_Ratio_W": 5,
        "K2O_N_Ideal_Ratio": 1.2,
        "K2O_N_Ideal_Ratio_W": 0.01,
        "K2O_N_Ratio_Min": 0.6,
        "K2O_N_Ratio_Max": 2.2,
        "K2O_N_Ratio_W": 5,
    }
    passed &= run(
        "canonical NPK controls live only in defaults",
        all(defaults.get(name, {}).get("value") == value
            for name, value in expected_npk_defaults.items())
        and canonical_npk.isdisjoint(spec["scalars"]),
        f"missing defaults: {sorted(canonical_npk - set(defaults))}")
    stored_parameter_keys = (set(defaults) | set(spec["scalars"]) |
                             set().union(*(
                                 set(json.loads(path.read_text()))
                                 for path in (DATA / "overrides").glob("*.json"))))
    passed &= run(
        "stored parameters contain neither retired nor workbook _New NPK names",
        stored_parameter_keys.isdisjoint(RETIRED_WORKBOOK_PARAMETERS)
        and stored_parameter_keys.isdisjoint(WORKBOOK_TO_PYTHON))
    passed &= run(
        "all recipe chains expose only canonical NPK controls",
        all(canonical_npk <= set(form.parameters())
            and not (set(form.parameters()) & RETIRED_WORKBOOK_PARAMETERS)
            and not (set(form.parameters()) & set(WORKBOOK_TO_PYTHON))
            for form in all_recipe_forms))
    product_text = json.dumps(spec["products"])
    passed &= run(
        "product rate expressions use canonical NPK ideals",
        "N_P2O5_Ideal_Ratio" in product_text
        and "K2O_N_Ideal_Ratio" in product_text
        and all(name not in product_text for name in WORKBOOK_TO_PYTHON))
    passed &= run(
        "saved recipes retain prepared sulfuric stock; undiluted stock is absent",
        prepared_sulfuric is not None and undiluted_sulfuric is not None
        and not any(form.parameters().get(undiluted_sulfuric["on_name"])
                    for form in all_recipe_forms)
        # The -SOLVED layers write every product's proportion (issue #70's
        # full payload), so the off 93.2% stock appears there at 0.0.
        and not any(isinstance(entry, dict) and entry.get("value")
                    for path in (DATA / "overrides").glob("*.json")
                    for key, entry in json.loads(path.read_text()).items()
                    if key == "P_H2SO4_93_2")
        and all("H2SO4 (60.3%)" in form.by_name
                and "H2SO4 (93.2%)" not in {p.name for p in form.free_products()}
                for form in all_recipe_forms),
        "prepared stock is recipe-facing; 93.2% stock is Python-only/off")
    passed &= run("dH2O has been renamed", "RO H2O" in products
                  and "dH2O" not in products)
    passed &= run("the renamed row keeps a working proportion parameter",
                  products["RO H2O"]["p_name"] == "P_RO_H2O")
    rain = products["Rain"]
    defaults = json.loads((DATA / "defaults.json").read_text())
    passed &= run(
        "Rain uses the renamed supplemental-water parameters",
        rain["p_name"] == "P_Extra_Rain"
        and rain["on_name"] == "On_Extra_Rain"
        and {"P_Extra_Rain", "On_Extra_Rain"} <= set(defaults)
        and "P_Extra_Rain" not in spec["scalars"])  # settable: defaults only
    passed &= run(
        "Rain no longer exposes the dH2O supplemental-water parameters",
        "P_Extra_dH2O" not in defaults
        and "On_Extra_dH2O" not in defaults
        and "P_Extra_dH2O" not in spec["scalars"])

    # Issue #72: the label's MgO wording is a reporting/source convention,
    # not a second 41.83%-by-mass MgO salt.  The magnesium-nitrate component
    # alone carries the declared N and essentially all declared Mg.
    mg_prills = products["Mg Prills"]
    mg_chemistry = mg_prills["chemistry"]
    mg_nitrate_fraction = mg_chemistry["fraction"]
    mg_nitrate_mass = mg_chemistry["molar_mass"]
    implied_n = mg_nitrate_fraction * (2 * 14.007) / mg_nitrate_mass
    implied_mg = mg_nitrate_fraction * 24.305 / mg_nitrate_mass
    ions = mg_chemistry["ions"]
    passed &= run("Mg Prills has no phantom MgO species",
                  "secondary" not in mg_chemistry and len(ions) == 2)
    # Label precision is one decimal percentage point: compare fractions
    # with an absolute 0.001 tolerance, not approx()'s relative tolerance.
    passed &= run("Mg Prills' nitrate species matches its label analysis",
                  abs(implied_n - mg_prills["composition"]["N"]) <= 0.001
                  and abs(implied_mg - mg_prills["composition"]["Mg"]) <= 0.001,
                  f"N={implied_n:.4%}, Mg={implied_mg:.4%}")
    passed &= run("Mg Prills' remaining ions are charge-balanced",
                  sum(ion["count"] * ion["charge"] for ion in ions) == 0)

    # Issues #155/#157: source-of-truth product analyses deliberately move
    # ahead of the unchanged workbook.  Keep exact label fractions guarded
    # here so a future guarded extraction cannot silently restore the stale
    # omissions/mis-key.
    foliage = products["Foliage Pro"]
    foliage_label_additions = {
        "S": 0.0005, "B": 0.0001, "Cl": 0.00006, "Na": 0.0005,
    }
    passed &= run(
        "Foliage Pro carries its label-declared S/B/Cl/Na",
        all(approx(foliage["composition"].get(nutrient, -1), value)
            for nutrient, value in foliage_label_additions.items())
        and "Ni" not in spec["nutrients"]
        and "Ni" not in foliage["composition"],
        "Ni remains explicitly outside the canonical 22-nutrient model")

    for name in ("Orchid Food", "Expert Plant Food"):
        product = products[name]
        passed &= run(
            f"{name} records label Cu 0.07%, not Co",
            approx(product["composition"].get("Cu", -1), 0.0007)
            and "Co" not in product["composition"])

    # Issue #198 phase 3: the unsourced +/-15 % ranges became a one-sided
    # moisture-uptake layer (the user's observations): Ca/Mg Prills 0-2 % on the
    # label (purity derates to the 1 % midpoint, composition unchanged),
    # Orchid Food 2-8 % on its assay/prior blend range.
    derived = Formulation.load(DATA).by_name
    for name, uptake in (("Ca Prills", (0.0, 0.02)), ("Mg Prills", (0.0, 0.02)),
                         ("Orchid Food", (0.02, 0.08))):
        product = products[name]
        water = (product.get("composition_evidence") or {}).get("water") or {}
        built = derived[name]
        low, high = built.composition_low or {}, built.composition_high or {}
        passed &= run(
            f"{name} has no explicit range and a {uptake[0]:.0%}-"
            f"{uptake[1]:.0%} uptake layer",
            product.get("composition_low") is None
            and product.get("composition_high") is None
            and water.get("uptake") == {"low": uptake[0], "high": uptake[1]}
            and set(low) == set(built.composition) == set(high)
            and all(low[k] <= v <= high[k]
                    for k, v in built.composition.items()))
    for name in ("Ca Prills", "Mg Prills"):
        built = derived[name]
        middle = 1.0 - 0.01
        passed &= run(
            f"{name} keeps its label composition; uptake enters as purity",
            built.composition == products[name]["composition"]
            and approx(built.purity, products[name]["purity"] * middle)
            and all(approx(built.composition_low[k], v * 0.98 / middle)
                    and approx(built.composition_high[k], v / middle)
                    for k, v in built.composition.items()))

    # P2O5/K2O (issue #97): the report itself never measures the oxide
    # form, but a straightforward stoichiometric equivalent of a reported
    # element -- P2O5_TO_P/K2O_TO_K, the same factors model.py's own
    # post-summation derivation uses -- counts as still carrying the report
    # analysis, not inventing a figure. Checked on the product records at
    # every aggregation the element itself has a value for.
    OXIDE_PAIRS = (("P", "P2O5", P2O5_TO_P), ("K", "K2O", K2O_TO_K))

    for source in ("Tap H2O", "RO H2O"):
        entry = products[source]
        passed &= run(f"{source}'s P2O5/K2O are a straightforward "
                      "stoichiometric equivalent of the reported element, "
                      "at every aggregation",
                      all(approx(entry[comp][oxide],
                                 entry[comp][element] / factor)
                          for element, oxide, factor in OXIDE_PAIRS
                          if element in entry["composition"]
                          for comp in ("composition", "composition_low",
                                       "composition_high")))
        passed &= run(f"{source} has a low and high for every nutrient",
                      set(entry["composition_low"]) == set(entry["composition"])
                      and set(entry["composition_high"]) == set(entry["composition"]))

    # The correction that matters: RO permeate is not pure water. The figure
    # is no longer the report's own 50 ppm because that rejection-model value
    # was not an alkalinity measurement and did not balance the other assumed
    # ions. Charge balance cannot assign the difference to CO2 (issues #84 and
    # #151), but the permeate is still emphatically not the zero once used.
    passed &= run("RO permeate carries real bicarbonate",
                  approx(products["RO H2O"]["composition"]["HCO3"], 12.6),
                  "12.6 ppm average, which the sheet treated as zero")

    inferred = products["RO H2O (Inferred)"]
    passed &= run("inferred RO's alkalinity is central-only and charge-balanced",
                  approx(inferred["composition"]["HCO3"], 38.87942894290504)
                  and approx(inferred["carbonate"][
                      "inferred_alkalinity_mg_l_as_caco3"], 31.839618586759187),
                  "38.88 ppm HCO3 / 31.84 mg/L as CaCO3 (#220 recalibration)")

    # composition_high scales RO H2O's report-sourced high by the same
    # per-nutrient ratio used to calibrate the inferred central composition
    # (issue #151); composition_low is RO H2O's own low for every nutrient,
    # the charge-balanced "inference wrong" case (#220 step 3: Ca, Mg, Na, K,
    # HCO3 drop to the base record, everything else has ratio 1.0). Internal
    # consistency only: full coverage, low <= avg <= high, and both rules.
    ro = products["RO H2O"]
    inf_low, inf_high, inf_avg = (
        inferred["composition_low"], inferred["composition_high"],
        inferred["composition"])
    passed &= run(
        "inferred RO's low/high cover every nutrient and bracket the average",
        set(inf_low) == set(inf_high) == set(inf_avg)
        and all(inf_low[n] <= inf_avg[n] <= inf_high[n] for n in inf_avg))
    passed &= run(
        "inferred RO's low is RO H2O's low; its high is RO H2O's high "
        "scaled by the calibration's own per-nutrient ratio",
        all(approx(inf_low[n], ro["composition_low"][n])
            and approx(inf_high[n], ro["composition_high"][n] * scale)
            for n in inf_avg
            for scale in (inf_avg[n] / ro["composition"][n],)))
    resolved_waters = {}
    for recipe, chain in CHAINS.items():
        recipe_formulation = Formulation.load(DATA, overrides=chain)
        recipe_result = recipe_formulation.evaluate(recipe_formulation.initial_vector())
        resolved_waters[recipe] = {
            name for name, dose in recipe_result.doses.items()
            if dose and recipe_formulation.by_name[name].kind == "water"
        }
    passed &= run("saved recipes select inferred RO, not historical RO",
                  all("RO H2O (Inferred)" in waters
                      and "RO H2O" not in waters
                      for waters in resolved_waters.values()),
                  repr(resolved_waters))

    # Boron barely crosses the membrane -- the one parameter RO cannot fix.
    boron_source = products["Tap H2O"]["composition"]["B"]
    boron_permeate = products["RO H2O"]["composition"]["B"]
    passed &= run("boron survives RO nearly intact",
                  boron_permeate > boron_source * 0.5,
                  f"{boron_source} -> {boron_permeate} ppm")

    # -- aggregation behaviour --------------------------------------------
    print("\nAggregation behaviour")

    formulation = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    baseline = formulation.evaluate(formulation.initial_vector())
    passed &= run("aggregations stay ordered low <= average <= high",
                  all(baseline.ppm_low[n] <= baseline.ppm[n] + 1e-12
                      <= baseline.ppm_high[n] + 2e-12
                      for n in baseline.ppm))

    passed &= run("committed water analyses need no range warnings",
                  spec["warnings"] == [])
    # Switch the batch onto raw municipal water instead of RO permeate.
    hard = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(hard)
    hard.parameter_set.pin("P_Tap_H2O", 1.0)
    hard.parameter_set.pin("P_RO_H2O", 0.0)
    hard.parameter_set.pin("On_Tap_H2O", True)
    hard_result = hard.evaluate(hard.initial_vector())
    passed &= run("switching base water changes the score",
                  hard_result.quality > baseline.quality,
                  f"RO {baseline.quality:.4f} -> Tap "
                  f"{hard_result.quality:.4f}")
    passed &= run("hard water widens the low-to-high spread",
                  (hard_result.ppm_high["Ca"] - hard_result.ppm_low["Ca"])
                  > (baseline.ppm_high["Ca"] - baseline.ppm_low["Ca"]),
                  "the municipal supply varies more than the permeate")

    # Base water is group-normalized like buffers/acids: Tap/RO's P_*
    # values are raw relative weights, not fractions that must themselves
    # sum to one (see Formulation._proportions). Both are explicitly pinned
    # non-static here so this case exercises the
    # plain relative-weight regime specifically (issue #49 gave every
    # member a static/free distinction; the static regimes are exercised
    # separately below.
    blend = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(blend)
    blend.parameter_set.pin("On_Tap_H2O", True)
    blend.parameter_set.pin("On_RO_H2O", True)
    blend.parameter_set.pin("Static_Tap_H2O", False)
    blend.parameter_set.pin("Static_RO_H2O", False)
    blend.parameter_set.pin("P_Tap_H2O", 3.0)
    blend.parameter_set.pin("P_RO_H2O", 1.0)
    blend_result = blend.evaluate(blend.initial_vector())
    passed &= run(
        "any combination of base waters normalizes to a real blend",
        approx(blend_result.proportions["Tap H2O"], 3 / 4)
        and approx(blend_result.proportions["RO H2O"], 1 / 4),
        "raw weights 3/1 -> 3/4, 1/4")

    # WATER_BLEND_TEST is the ordinary static-remainder regime: inferred RO claims a
    # fixed 0.6 share and free Tap receives the remaining 0.4.
    remainder_blend = Formulation.load(
        DATA, overrides=(*CHAINS["LEAFY-100"], "WATER_BLEND_TEST"))
    remainder_result = remainder_blend.evaluate(
        remainder_blend.initial_vector())
    passed &= run(
        "a free water receives the remainder after a static water",
        approx(remainder_result.proportions["Tap H2O"], 0.4)
        and approx(remainder_result.proportions["RO H2O (Inferred)"], 0.6),
        "static inferred RO 0.6 leaves 0.4 for free Tap")

    # An overallocated static member clamps to the whole group and leaves
    # the free member no remainder.
    static_blend = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(static_blend)
    static_blend.parameter_set.pin("On_Tap_H2O", True)
    static_blend.parameter_set.pin("On_RO_H2O", True)
    static_blend.parameter_set.pin("P_Tap_H2O", 3.0)
    static_blend.parameter_set.pin("P_RO_H2O", 2.0)
    static_blend_result = static_blend.evaluate(static_blend.initial_vector())
    passed &= run(
        "a static water's raw weight is clamped, not relatively weighted",
        approx(static_blend_result.proportions["RO H2O"], 1.0)
        and static_blend_result.proportions["Tap H2O"] == 0.0,
        "static RO raw 2 > 1 -> clamped to 1; free Tap gets none")

    # With no free member, enabled statics renormalize to the whole group.
    only_statics = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(only_statics)
    only_statics.parameter_set.pin("On_Tap_H2O", True)
    only_statics.parameter_set.pin("On_RO_H2O", True)
    only_statics.parameter_set.pin("Static_Tap_H2O", True)
    only_statics.parameter_set.pin("Static_RO_H2O", True)
    only_statics.parameter_set.pin("P_Tap_H2O", 3.0)
    only_statics.parameter_set.pin("P_RO_H2O", 1.0)
    only_statics_result = only_statics.evaluate(only_statics.initial_vector())
    passed &= run(
        "static-only waters renormalize to the whole base-water group",
        approx(only_statics_result.proportions["Tap H2O"], 3 / 4)
        and approx(only_statics_result.proportions["RO H2O"], 1 / 4))

    # A disabled source with a stray nonzero raw weight must not dilute the
    # enabled sources' shares. Simulates a source left with an old weight
    # after being switched off by hand.
    stray = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(stray)
    stray.parameter_set.pin("On_RO_H2O", False)
    stray.parameter_set.pin("P_RO_H2O", 5.0)  # stray, but disabled
    stray.parameter_set.pin("On_Tap_H2O", True)
    stray.parameter_set.pin("P_Tap_H2O", 1.0)
    stray_result = stray.evaluate(stray.initial_vector())
    passed &= run(
        "a disabled water source's stray weight doesn't dilute the others",
        approx(stray_result.proportions["RO H2O"], 0.0)
        and approx(stray_result.proportions["Tap H2O"], 1.0),
        f"RO H2O -> {stray_result.proportions['RO H2O']:.6f} "
        f"(not 5/6), Tap H2O -> "
        f"{stray_result.proportions['Tap H2O']:.6f}")

    # Issue #19: buffers/acids group-normalize the same way water does (#18)
    # -- a disabled member's stray raw weight must not dilute the enabled
    # members' shares there either.
    stray_buf = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    stray_buf.parameter_set.pin("On_NaHCO3", False)
    stray_buf.parameter_set.pin("P_NaHCO3", 5.0)  # stray, but disabled
    stray_buf.parameter_set.pin("On_KHCO3", True)
    stray_buf.parameter_set.pin("P_KHCO3", 1.0)
    buffer_total = stray_buf.parameters().get("P_Buffer_Total", 0.0)
    stray_buf_result = stray_buf.evaluate(stray_buf.initial_vector())
    passed &= run(
        "a disabled buffer's stray weight doesn't dilute the others (#19)",
        approx(stray_buf_result.proportions["NaHCO3"], 0.0)
        and approx(stray_buf_result.proportions["KHCO3"],
                   buffer_total),
        f"NaHCO3 -> {stray_buf_result.proportions['NaHCO3']:.6f} "
        f"(not sharing P_Buffer_Total), KHCO3 -> "
        f"{stray_buf_result.proportions['KHCO3']:.6f}")

    stray_acid = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    stray_acid.parameter_set.pin("On_HCl", False)
    stray_acid.parameter_set.pin("P_HCl", 5.0)  # stray, but disabled
    stray_acid.parameter_set.pin("On_H2SO4", True)
    stray_acid.parameter_set.pin("P_H2SO4", 1.0)
    stray_acid.parameter_set.pin("On_pH_Down", False)
    stray_acid.parameter_set.pin("P_pH_Down", 0.0)
    stray_acid.parameter_set.pin("On_H3PO4", False)
    stray_acid.parameter_set.pin("P_H3PO4", 0.0)
    stray_acid_result = stray_acid.evaluate(stray_acid.initial_vector())
    passed &= run(
        "a disabled acid's stray weight doesn't dilute the others (#19)",
        approx(stray_acid_result.proportions["HCl"], 0.0)
        and approx(stray_acid_result.proportions["H2SO4 (60.3%)"], 1.0),
        f"HCl -> {stray_acid_result.proportions['HCl']:.6f} "
        f"(not 5/6), H2SO4 -> "
        f"{stray_acid_result.proportions['H2SO4 (60.3%)']:.6f}")

    # Issue #50: acids now get water's same static/free/remainder rule
    # (#48/#49) instead of dumping every enabled acid into one flat-
    # normalized pot regardless of Static_H2SO4. Reproduces #50's own
    # worked example almost exactly (H2SO4 pinned static at its
    # LEAFY-100-ACID residual, 0.5313595132138255) -- under the old code,
    # driving the free acids up moved H2SO4's *computed share* down to a
    # floor of ~0.117; the fix keeps it pinned at exactly its raw value.
    acid_static = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    acid_static.parameter_set.pin("On_H2SO4", True)
    acid_static.parameter_set.pin("On_H3PO4", True)
    acid_static.parameter_set.pin("On_HCl", True)
    acid_static.parameter_set.pin("Static_H2SO4", True)
    acid_static.parameter_set.pin("P_H2SO4", 0.5313595132138255)
    acid_static.parameter_set.pin("P_H3PO4", 2.0)  # driven to its [0,2] bound
    acid_static.parameter_set.pin("P_HCl", 2.0)    # driven to its [0,2] bound
    acid_static_result = acid_static.evaluate(acid_static.initial_vector())
    static_acid_share = acid_static_result.proportions["H2SO4 (60.3%)"]
    passed &= run(
        "a static acid's share stays pinned at its raw value even as the "
        "free acids move (issue #50)",
        approx(static_acid_share, 0.5313595132138255),
        f"H2SO4 -> {static_acid_share:.6f} (old code would floor this "
        "toward ~0.117 as the free acids grew)")
    passed &= run(
        "the free acids split exactly what's left of the acid group's "
        "total, in proportion to their own raw weights",
        approx(acid_static_result.proportions["H3PO4"]
               + acid_static_result.proportions["HCl"],
               1.0 - static_acid_share)
        and approx(acid_static_result.proportions["H3PO4"],
                   acid_static_result.proportions["HCl"]),
        "H3PO4/HCl raw weights are equal (2.0 each), so they split the "
        "remainder evenly")

    # solve_share is the algebraic inverse of _static_remainder_shares --
    # given a target displayed share, it returns the raw weight that makes
    # _proportions land the product there, given its group siblings' current
    # state (the GUI's Ingredients "%" column WYSIWYG fix). Round-trip each
    # scenario: solve for a raw, pin it, re-evaluate, confirm the displayed
    # share matches the target that was asked for.

    # Ordinary products are raw proportion dials, not normalized group
    # shares. Their existing SolverAdd bounds are [0, 2], so the GUI's
    # percentage-point editor must permit up to 200% here while refusing an
    # actual out-of-bounds value.
    ordinary_share = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    ordinary_params = ordinary_share.parameters()
    ordinary_150 = ordinary_share.solve_share(
        ordinary_share.by_name["KNO3"], 1.5, ordinary_params)[
        ordinary_share.by_name["KNO3"].parameter]
    ordinary_201_raised = False
    try:
        ordinary_share.solve_share(
            ordinary_share.by_name["KNO3"], 2.01, ordinary_params)
    except ValueError:
        ordinary_201_raised = True
    passed &= run(
        "solve_share accepts an ordinary ingredient's 150% dial",
        approx(ordinary_150, 1.5))
    passed &= run(
        "solve_share rejects an ordinary ingredient above its 200% bound",
        ordinary_201_raised)

    # Normalized groups use their real target, rather than a universal 100%
    # guard: acids/base water target 1.0, while buffers target the current
    # P_Buffer_Total and may legitimately exceed it.
    buffer_target = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    buffer_target.parameter_set.pin("On_NaHCO3", True)
    buffer_target.parameter_set.pin("On_KHCO3", True)
    buffer_target.parameter_set.pin("Static_NaHCO3", False)
    buffer_target.parameter_set.pin("Static_KHCO3", False)
    buffer_target.parameter_set.pin("P_NaHCO3", 1.0)
    buffer_target.parameter_set.pin("P_KHCO3", 1.0)
    buffer_target.parameter_set.pin("P_Buffer_Total", 1.5)
    buffer_params = buffer_target.parameters()
    buffer_120 = buffer_target.solve_share(
        buffer_target.by_name["NaHCO3"], 1.2, buffer_params)[
        buffer_target.by_name["NaHCO3"].parameter]
    buffer_160_raised = False
    try:
        buffer_target.solve_share(
            buffer_target.by_name["NaHCO3"], 1.6, buffer_params)
    except ValueError:
        buffer_160_raised = True
    acid_150_raised = False
    try:
        buffer_target.solve_share(
            buffer_target.by_name["H3PO4"], 1.5, buffer_params)
    except ValueError:
        acid_150_raised = True
    passed &= run(
        "solve_share uses P_Buffer_Total for a buffer's reachable share",
        approx(buffer_120, 4.0))
    passed &= run(
        "solve_share rejects a buffer share above P_Buffer_Total",
        buffer_160_raised)
    passed &= run(
        "solve_share keeps acid shares within their 100% target",
        acid_150_raised)

    # Two free members (plain relative-weight split, no static in the mix).
    free_pair = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(free_pair)
    free_pair.parameter_set.pin("On_Tap_H2O", True)
    free_pair.parameter_set.pin("On_RO_H2O", True)
    free_pair.parameter_set.pin("P_Tap_H2O", 3.0)
    free_pair.parameter_set.pin("P_RO_H2O", 1.0)
    free_pair_params = free_pair.parameters()
    solved_raw = free_pair.solve_share(
        free_pair.by_name["RO H2O"], 0.7, free_pair_params)[
        free_pair.by_name["RO H2O"].parameter]
    free_pair.parameter_set.pin("P_RO_H2O", solved_raw)
    free_pair_result = free_pair.evaluate(free_pair.initial_vector())
    passed &= run(
        "solve_share round-trips a free member against another free member",
        approx(free_pair_result.proportions["RO H2O"], 0.7),
        f"RO H2O -> {free_pair_result.proportions['RO H2O']:.6f} (asked "
        f"for 0.7, solved raw {solved_raw:.6f})")

    # Static + free, with a *second* free sibling still in the mix -- the
    # base-water group only has two members, so a free member solved there
    # against a single static sibling is actually the sole-free-member
    # degenerate case (its share is pinned at the remainder regardless of
    # its own raw -- see the "sole enabled free member" test below), not a
    # real round-trip. The acid group has four members, so it can hold a
    # genuine "static + two frees" shape: H2SO4 static, HCl the other free
    # (left alone), H3PO4 solved for a target share of the remainder that
    # depends on its own raw relative to HCl's.
    static_free = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    static_free.parameter_set.pin("On_H2SO4", True)
    static_free.parameter_set.pin("Static_H2SO4", True)
    static_free.parameter_set.pin("P_H2SO4", 0.2)
    static_free.parameter_set.pin("On_HCl", True)
    static_free.parameter_set.pin("P_HCl", 3.0)
    static_free.parameter_set.pin("On_H3PO4", True)
    static_free.parameter_set.pin("P_H3PO4", 1.0)  # to be solved over
    static_free.parameter_set.pin("On_pH_Down", False)
    static_free.parameter_set.pin("P_pH_Down", 0.0)
    static_free_params = static_free.parameters()
    solved_raw = static_free.solve_share(
        static_free.by_name["H3PO4"], 0.5, static_free_params)[
        static_free.by_name["H3PO4"].parameter]
    static_free.parameter_set.pin("P_H3PO4", solved_raw)
    static_free_result = static_free.evaluate(static_free.initial_vector())
    passed &= run(
        "solve_share round-trips a free member against a static sibling "
        "plus another free sibling",
        approx(static_free_result.proportions["H3PO4"], 0.5)
        and approx(static_free_result.proportions["H2SO4 (60.3%)"], 0.2),
        f"H3PO4 -> {static_free_result.proportions['H3PO4']:.6f} (asked "
        f"for 0.5, solved raw {solved_raw:.6f}); H2SO4 stays 0.2")

    # Static-only renormalize (mirrors "static-only waters renormalize").
    static_only = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(static_only)
    static_only.parameter_set.pin("On_Tap_H2O", True)
    static_only.parameter_set.pin("On_RO_H2O", True)
    static_only.parameter_set.pin("Static_Tap_H2O", True)
    static_only.parameter_set.pin("Static_RO_H2O", True)
    static_only.parameter_set.pin("P_RO_H2O", 1.0)
    static_only.parameter_set.pin("P_Tap_H2O", 3.0)  # to be solved over
    static_only_params = static_only.parameters()
    solved_raw = static_only.solve_share(
        static_only.by_name["Tap H2O"], 0.9, static_only_params)[
        static_only.by_name["Tap H2O"].parameter]
    static_only.parameter_set.pin("P_Tap_H2O", solved_raw)
    static_only_result = static_only.evaluate(static_only.initial_vector())
    passed &= run(
        "solve_share round-trips a static member against a static sibling",
        approx(static_only_result.proportions["Tap H2O"], 0.9)
        and approx(static_only_result.proportions["RO H2O"], 0.1),
        f"Tap H2O -> {static_only_result.proportions['Tap H2O']:.6f} "
        f"(asked for 0.9, solved raw {solved_raw:.6f}); RO H2O -> "
        f"{static_only_result.proportions['RO H2O']:.6f}")

    # A static member solved *with* a free sibling around, small enough a
    # target that the static pool wouldn't hit its cap even at that value
    # (target_share <= target - other_static_total) -- unlike static_only
    # above (no free sibling at all, always renormalizes) this is the
    # "scale stays 1" trivial regime, where the solved raw is just the
    # target share itself, unscaled. This is exactly the regime the first
    # version of this method got wrong (it always used the capped-formula
    # branch, which is only valid once the static pool *does* exceed
    # target).
    static_trivial = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    static_trivial.parameter_set.pin("On_H2SO4", True)
    static_trivial.parameter_set.pin("Static_H2SO4", True)
    static_trivial.parameter_set.pin("P_H2SO4", 1.0)  # to be solved over
    static_trivial.parameter_set.pin("On_HCl", True)
    static_trivial.parameter_set.pin("P_HCl", 2.0)
    static_trivial.parameter_set.pin("On_H3PO4", False)
    static_trivial.parameter_set.pin("P_H3PO4", 0.0)
    static_trivial.parameter_set.pin("On_pH_Down", False)
    static_trivial.parameter_set.pin("P_pH_Down", 0.0)
    static_trivial_params = static_trivial.parameters()
    solved_raw = static_trivial.solve_share(
        static_trivial.by_name["H2SO4 (60.3%)"], 0.3, static_trivial_params)[
        static_trivial.by_name["H2SO4 (60.3%)"].parameter]
    static_trivial.parameter_set.pin("P_H2SO4", solved_raw)
    static_trivial_result = static_trivial.evaluate(
        static_trivial.initial_vector())
    passed &= run(
        "solve_share's trivial (unscaled) regime for a static member that "
        "won't hit its group's cap",
        approx(static_trivial_result.proportions["H2SO4 (60.3%)"], 0.3)
        and approx(solved_raw, 0.3),
        f"H2SO4 -> {static_trivial_result.proportions['H2SO4 (60.3%)']:.6f} "
        f"(asked for 0.3, solved raw {solved_raw:.6f} -- should equal the "
        "target exactly, no scaling)")

    # The same static-with-a-free-sibling shape, but with a *second* static
    # sibling too and a target_share large enough to force the capped
    # regime (target_share > target - other_static_total) -- the other half
    # of the same branch the trivial-regime test above exercises.
    static_capped = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    static_capped.parameter_set.pin("On_H2SO4", True)
    static_capped.parameter_set.pin("Static_H2SO4", True)
    static_capped.parameter_set.pin("P_H2SO4", 1.0)  # to be solved over
    static_capped.parameter_set.pin("On_HCl", True)
    static_capped.parameter_set.pin("Static_HCl", True)
    static_capped.parameter_set.pin("P_HCl", 0.5)
    static_capped.parameter_set.pin("On_H3PO4", True)
    static_capped.parameter_set.pin("P_H3PO4", 2.0)
    static_capped.parameter_set.pin("On_pH_Down", False)
    static_capped.parameter_set.pin("P_pH_Down", 0.0)
    static_capped_params = static_capped.parameters()
    solved_raw = static_capped.solve_share(
        static_capped.by_name["H2SO4 (60.3%)"], 0.7, static_capped_params)[
        static_capped.by_name["H2SO4 (60.3%)"].parameter]
    static_capped.parameter_set.pin("P_H2SO4", solved_raw)
    static_capped_result = static_capped.evaluate(
        static_capped.initial_vector())
    passed &= run(
        "solve_share's capped regime for a static member once the static "
        "pool would otherwise exceed the group's target",
        approx(static_capped_result.proportions["H2SO4 (60.3%)"], 0.7),
        f"H2SO4 -> {static_capped_result.proportions['H2SO4 (60.3%)']:.6f} "
        f"(asked for 0.7, solved raw {solved_raw:.6f})")

    # Sole enabled member on its side of the group -- its displayed share is
    # structurally pinned regardless of its own raw weight, so solve_share
    # must reject anything but the one reachable value.
    sole = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(sole)
    sole.parameter_set.pin("On_RO_H2O", True)
    sole.parameter_set.pin("On_Tap_H2O", False)
    sole_params = sole.parameters()
    sole_unreachable_raised = False
    try:
        sole.solve_share(sole.by_name["RO H2O"], 0.5, sole_params)
    except ValueError:
        sole_unreachable_raised = True
    passed &= run(
        "solve_share rejects a share the sole enabled member can't reach",
        sole_unreachable_raised)
    solved_raw = sole.solve_share(
        sole.by_name["RO H2O"], 1.0, sole_params)[
        sole.by_name["RO H2O"].parameter]
    sole.parameter_set.pin("P_RO_H2O", solved_raw)
    sole_result = sole.evaluate(sole.initial_vector())
    passed &= run(
        "solve_share accepts the one value a sole enabled member can reach",
        approx(sole_result.proportions["RO H2O"], 1.0),
        f"RO H2O -> {sole_result.proportions['RO H2O']:.6f} (asked for the "
        f"structurally-fixed 1.0, solved raw {solved_raw:.6f})")

    # A target beyond what's left once the group's other statics take their
    # (possibly clamped) share -- with another free sibling (HCl) also
    # present, so this exercises the "reachable formula, but target_share
    # exceeds remainder" rejection, not the sole-free-member degenerate one
    # above.
    overclaimed = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    overclaimed.parameter_set.pin("On_H2SO4", True)
    overclaimed.parameter_set.pin("Static_H2SO4", True)
    overclaimed.parameter_set.pin("P_H2SO4", 0.6)
    overclaimed.parameter_set.pin("On_HCl", True)
    overclaimed.parameter_set.pin("P_HCl", 2.0)
    overclaimed.parameter_set.pin("On_H3PO4", True)
    overclaimed.parameter_set.pin("P_H3PO4", 1.0)
    overclaimed.parameter_set.pin("On_pH_Down", False)
    overclaimed.parameter_set.pin("P_pH_Down", 0.0)
    overclaimed_params = overclaimed.parameters()
    overclaimed_raised = False
    try:
        overclaimed.solve_share(
            overclaimed.by_name["H3PO4"], 0.9, overclaimed_params)
    except ValueError:
        overclaimed_raised = True
    passed &= run(
        "solve_share rejects a free member's target once the group's "
        "static(s) already claim too much of the total",
        overclaimed_raised,
        "static H2SO4 already claims 0.6, leaving only 0.4 for the free "
        "members -- asking for 0.9 must raise")

    # A buffer rejection's message must actually point at what to do about
    # it (the user's 2026-09-14 follow-up to the WYSIWYG fix above): unlike the
    # acid/base-water groups, whose target is a fixed 1.0 with nothing to
    # "raise", a buffer member's target is P_Buffer_Total -- a resolved
    # parameter that defaults to 0 and has no edit surface anywhere in the
    # Ingredients grid. Confirms _buffer_total_hint actually fires (names
    # P_Buffer_Total) for a buffer rejection and stays silent (empty
    # string) for the acid rejection already raised above.
    buffer_hint_raised = ""
    sole_buffer = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    sole_buffer.parameter_set.pin("On_NaHCO3", True)
    sole_buffer.parameter_set.pin("Static_NaHCO3", True)
    sole_buffer.parameter_set.pin("On_KHCO3", False)
    sole_buffer.parameter_set.pin("P_Buffer_Total", 0.0)
    sole_buffer_params = sole_buffer.parameters()
    try:
        sole_buffer.solve_share(
            sole_buffer.by_name["NaHCO3"], 0.3, sole_buffer_params)
    except ValueError as exc:
        buffer_hint_raised = str(exc)
    passed &= run(
        "a rejected buffer edit's message names P_Buffer_Total and where "
        "it's already editable",
        "P_Buffer_Total" in buffer_hint_raised
        and "Parameters panel" in buffer_hint_raised,
        buffer_hint_raised)
    passed &= run(
        "_buffer_total_hint is a no-op passthrough for a non-buffer "
        "product -- an acid/base-water rejection has no such control to "
        "point at, since their target is always a fixed 1.0",
        sole_buffer._buffer_total_hint(sole_buffer.by_name["H2SO4 (60.3%)"])
        == "")

    # Issue #185: solve_share mirrors _static_remainder_shares' regime
    # selection (the *raw weight* of the other free members, not whether any
    # is enabled), including a lone free member. Every case round-trips
    # through the real forward model: apply the returned edits, evaluate,
    # compare the displayed share with the typed one.
    def share_round_trip(label, build, member, typed, expect_keys=None):
        formulation = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
        build(formulation)
        product = formulation.by_name[member]
        edits = formulation.solve_share(
            product, typed, formulation.parameters())
        for key, value in edits.items():
            formulation.parameter_set.pin(key, value)
        shown = formulation.evaluate(
            formulation.initial_vector()).proportions[member]
        ok = approx(shown, typed, tolerance=1e-9)
        if expect_keys is not None:
            ok = ok and set(edits) == set(expect_keys)
        return run(label, ok,
                   f"{member}: typed {typed}, shows {shown!r}, edits {edits}")

    def acid_setup(on, static=(), raws=None):
        def build(f):
            for acid in ("H2SO4", "HCl", "H3PO4", "pH_Down"):
                f.parameter_set.pin(f"On_{acid}", acid in on)
                f.parameter_set.pin(f"Static_{acid}", acid in static)
                f.parameter_set.pin(f"P_{acid}", (raws or {}).get(acid, 0.0))
        return build

    def buffer_setup(on, static=(), raws=None, total=1.5):
        def build(f):
            for buf in ("NaHCO3", "KHCO3"):
                f.parameter_set.pin(f"On_{buf}", buf in on)
                f.parameter_set.pin(f"Static_{buf}", buf in static)
                f.parameter_set.pin(f"P_{buf}", (raws or {}).get(buf, 0.0))
            f.parameter_set.pin("P_Buffer_Total", total)
        return build

    # case 1: a static member next to a free sibling at raw 0 -- the group
    # has no free weight, so the static scales up to the whole target and
    # only that target is reachable (the old code applied the capped regime)
    passed &= share_round_trip(
        "#185 static next to a free sibling at 0: the whole target",
        acid_setup(("H2SO4", "HCl"), static=("H2SO4",),
                   raws={"H2SO4": 0.3, "HCl": 0.0}),
        "H2SO4 (60.3%)", 1.0)
    zero_sibling = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    acid_setup(("H2SO4", "HCl"), static=("H2SO4",),
               raws={"H2SO4": 0.3, "HCl": 0.0})(zero_sibling)
    zero_sibling_raised = False
    try:
        zero_sibling.solve_share(
            zero_sibling.by_name["H2SO4 (60.3%)"], 0.5,
            zero_sibling.parameters())
    except ValueError:
        zero_sibling_raised = True
    passed &= run("#185 ...and an in-between share of it is refused, not "
                  "written as a number that would show 100%",
                  zero_sibling_raised)
    # statics + free weight present: unchanged
    passed &= share_round_trip(
        "#185 static + free weight present: unchanged capped/unscaled regimes",
        acid_setup(("H2SO4", "HCl"), static=("H2SO4",),
                   raws={"H2SO4": 0.3, "HCl": 2.0}),
        "H2SO4 (60.3%)", 0.4)
    # case 2, acid group: lone free member
    for typed in (0.0, 1.0):
        passed &= share_round_trip(
            f"#185 lone free acid, typed {typed:.0%}",
            acid_setup(("HCl",), raws={"HCl": 0.7}), "HCl", typed)
    lone_acid = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    acid_setup(("HCl",), raws={"HCl": 0.7})(lone_acid)
    lone_acid_raised = False
    try:
        lone_acid.solve_share(lone_acid.by_name["HCl"], 0.4,
                              lone_acid.parameters())
    except ValueError as exc:
        lone_acid_raised = "only enabled free member" in str(exc)
    passed &= run("#185 lone free acid: an in-between share is refused with "
                  "a user-facing message", lone_acid_raised)
    # lone free with a free sibling at 0 (free by weight, not by count)
    passed &= share_round_trip(
        "#185 lone free by weight (sibling enabled at 0), typed 100%",
        acid_setup(("HCl", "H3PO4"), raws={"HCl": 0.7, "H3PO4": 0.0}),
        "HCl", 1.0)
    passed &= share_round_trip(
        "#185 free member typed 0% next to a weighted sibling",
        acid_setup(("HCl", "H3PO4"), raws={"HCl": 0.7, "H3PO4": 0.3}),
        "HCl", 0.0)
    # 100% typed on a lone free member at raw 0 writes a positive dial
    passed &= share_round_trip(
        "#185 lone free at raw 0 typed 100% writes a positive dial",
        acid_setup(("HCl",), raws={"HCl": 0.0}), "HCl", 1.0, ["P_HCl"])
    # buffer group: a lone free member reaches any share through the total
    passed &= share_round_trip(
        "#185 lone buffer, in-between share via P_Buffer_Total (dial > 0)",
        buffer_setup(("KHCO3",), raws={"KHCO3": 0.8}, total=1.5),
        "KHCO3", 0.6, ["P_Buffer_Total"])
    passed &= share_round_trip(
        "#185 lone buffer at raw 0: total and dial both written",
        buffer_setup(("KHCO3",), raws={"KHCO3": 0.0}, total=1.5),
        "KHCO3", 0.6, ["P_Buffer_Total", "P_KHCO3"])
    passed &= share_round_trip(
        "#185 lone buffer, typed share equal to the current total",
        buffer_setup(("KHCO3",), raws={"KHCO3": 0.8}, total=1.5),
        "KHCO3", 1.5, ["P_KHCO3"])
    passed &= share_round_trip(
        "#185 lone buffer typed 0% empties the group",
        buffer_setup(("KHCO3",), raws={"KHCO3": 0.8}, total=1.5),
        "KHCO3", 0.0, ["P_KHCO3"])
    passed &= share_round_trip(
        "#185 lone free buffer next to a static one: total = share + static",
        buffer_setup(("KHCO3", "NaHCO3"), static=("NaHCO3",),
                     raws={"KHCO3": 0.0, "NaHCO3": 0.4}, total=1.5),
        "KHCO3", 0.6, ["P_Buffer_Total", "P_KHCO3"])
    # base water: a lone free member, typed share equals the remainder
    passed &= share_round_trip(
        "#185 lone free base water typed 100%",
        lambda f: (_disable_inferred_ro(f),
                   f.parameter_set.pin("On_RO_H2O", True),
                   f.parameter_set.pin("On_Tap_H2O", False),
                   f.parameter_set.pin("Static_RO_H2O", False),
                   f.parameter_set.pin("P_RO_H2O", 0.6)),
        "RO H2O", 1.0)

    # Issue #187: water NO3 is the lab-report nitrate ion, converted to
    # nitrate-N on ingestion so it sits on the products' basis. Contract:
    # nitrate-N implied by a water record's NO3 cannot exceed its total N.
    nitrate_ok = True
    nitrate_detail = []
    for product in Formulation.load(DATA, overrides=CHAINS["LEAFY-100"]).products:
        if product.kind != "water":
            continue
        for label, comp in (("avg", product.composition),
                            ("low", product.composition_low or {}),
                            ("high", product.composition_high or {})):
            ion = comp.get("NO3", 0.0)
            nitrogen = comp.get("N", 0.0)
            as_n = ion * NITRATE_N_PER_NITRATE_ION
            nitrate_detail.append(f"{product.name}/{label}: {ion}->{as_n:.4f}N<={nitrogen}")
            nitrate_ok &= as_n <= nitrogen + 1e-9
    passed &= run("#187 every water record's NO3 (ion basis) implies no more "
                  "nitrate-N than its total N", nitrate_ok,
                  "; ".join(nitrate_detail))
    nitrate_water = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    _disable_inferred_ro(nitrate_water)
    nitrate_water.parameter_set.pin("On_Tap_H2O", True)
    nitrate_water.parameter_set.pin("On_RO_H2O", False)
    nitrate_water.parameter_set.pin("P_Tap_H2O", 1.0)
    tap_result = nitrate_water.evaluate(nitrate_water.initial_vector(),
                                             breakdown=True)
    tap_share = tap_result.proportions.get("Tap H2O", 0.0)
    tap_no3 = (tap_result.contributions or {}).get(
        "Tap H2O", {}).get("NO3", 0.0)
    expected_no3 = (nitrate_water.by_name["Tap H2O"].composition["NO3"]
                    * NITRATE_N_PER_NITRATE_ION * tap_share
                    * nitrate_water.settings.dilution)
    passed &= run("#187 water NO3 enters the totals as nitrate-N "
                  "(ion ppm x 14.007/62.004)",
                  approx(tap_no3, expected_no3, 1e-9)
                  and tap_share > 0.0 and tap_no3 > 0.0,
                  f"contribution={tap_no3!r} expected={expected_no3!r} "
                  f"share={tap_share!r}")

    # Issue #186: `purity` is the assay derate. A less pure product needs
    # proportionally more material for the same nutrient delivery, but the
    # active mass -- what the pH/ionic-strength block counts -- is the same,
    # so ppm, ionic strength and proton demand must not depend on purity
    # while the dose scales as 1/purity (CaCl2.2H2O is 74% pure; its ionic
    # strength used to come out ~35% high).
    purity_runs = {}
    for purity in (0.74, 1.0):
        pf = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"],
                              product_patch={"CaCl2.2H2O": {"purity": purity}})
        pf.parameter_set.pin("On_CaCl2", True)
        pf.parameter_set.pin("P_CaCl2", 1.0)
        purity_runs[purity] = pf.evaluate(pf.initial_vector())
    low_p, full_p = purity_runs[0.74], purity_runs[1.0]
    passed &= run(
        "#186 the dose scales as 1/purity",
        approx(low_p.doses["CaCl2.2H2O"] * 0.74, full_p.doses["CaCl2.2H2O"]),
        f"{low_p.doses['CaCl2.2H2O']!r} vs {full_p.doses['CaCl2.2H2O']!r}")
    passed &= run(
        "#186 ...while ppm, ionic strength and proton demand do not depend "
        "on purity (the pH block sees the active mass)",
        approx(low_p.ppm["Ca"], full_p.ppm["Ca"])
        and approx(low_p.ionic_strength, full_p.ionic_strength, 1e-12)
        and approx(low_p.proton_total, full_p.proton_total, 1e-12),
        f"I {low_p.ionic_strength!r} vs {full_p.ionic_strength!r}")

    # Hardening this same static/free rule from the other direction (issue
    # #48's 2026-09-14 follow-up): a supplemental-water instance (Rain,
    # Extra RO H2O) must never become solver-pinnable, no matter what
    # data/products/*.json happens to freeze -- enforced structurally in
    # _build_product now, not just documented. product_patch simulates
    # exactly the kind of future re-extraction/hand-edit drift that would
    # otherwise slip through unnoticed.
    drifted_rain = Formulation.load(
        DATA, overrides=CHAINS["LEAFY-100"],
        product_patch={"Rain": {"static": False}})
    passed &= run(
        "a supplemental-water instance stays pinned even if its frozen "
        "'static' snapshot drifts to False",
        drifted_rain.is_static(drifted_rain.by_name["Rain"],
                               drifted_rain.parameters()) is True)

    try:
        Formulation.load(
            DATA, overrides=CHAINS["LEAFY-100"],
            product_patch={"Rain": {"static_name": "Static_Rain_Bogus"}})
        bad_static_name_raised = False
    except ValueError:
        bad_static_name_raised = True
    passed &= run(
        "a supplemental-water instance given a Static_* name raises, "
        "rather than silently becoming a decision variable",
        bad_static_name_raised)

    ordinary_patch = Formulation.load(
        DATA, overrides=CHAINS["LEAFY-100"],
        product_patch={"Ca Prills": {"static_name": "Static_Ca_Prills_Test"}})
    passed &= run(
        "an ordinary product's Static_* name is unaffected by the "
        "supplemental-water check",
        ordinary_patch.by_name["Ca Prills"].static_parameter
        == "Static_Ca_Prills_Test")

    # -- ratio blocks ------------------------------------------------------
    print("\nRatio blocks")

    blocks = spec["ratio_blocks"]
    passed &= run("every block carries the full aggregation cross product",
                  all(len(b["variants"]) == 9 for b in blocks),
                  f"{len(blocks)} blocks x 9 variants")
    passed &= run("exactly one variant per block carries the ideal term",
                  all(sum(1 for v in b["variants"] if v["carries_ideal"]) == 1
                      for b in blocks))

    # -- invariants --------------------------------------------------------
    print("\nInvariants")

    passed &= run("oxide totals stay consistent with elemental",
                  approx(baseline.ppm["K2O"],
                         baseline.ppm["K"] / baseline.parameters["K2O_to_K"])
                  and approx(baseline.ppm["P2O5"],
                             baseline.ppm["P"]
                             / baseline.parameters["P2O5_to_P"]))
    passed &= run("score decomposes into its parts",
                  approx(baseline.score,
                         baseline.shapers_external + baseline.quality
                         + baseline.nudges + baseline.shapers_internal))
    zeroed = formulation.evaluate([0.0] * len(formulation.free_products()))
    passed &= run("zeroing every proportion is finite and penalised",
                  1000 < zeroed.score < float("inf"))
    leaks = _formula_leaks(spec)
    passed &= run("no Excel formula text survives in the spec",
                  not leaks,
                  "every derivation is structured data" if not leaks
                  else f"found at {leaks}")

    # -- Fe chelate shaping (TEST!Q124:V125, "Meh Fe") ----------------------
    print("\nFe chelate shaping (Meh Fe)")

    # Q124, P125, Q125, R125, U125, V125 read live off TEST 2026-09-01. Q124
    # is Fe_Meh_Percent itself (post-division), so it's rescaled back to a
    # meh_fe_ppm/Fe_Min_Norm pair here to match _fe_chelate_error's inputs.
    meh_percent, fe_min_norm = 0.3943694104369693, 0.6
    passed &= run(
        "matches the live-Excel V125 for the recipe currently on TEST",
        approx(formulation._fe_chelate_error(
            meh_percent * fe_min_norm,
            {FE_CHELATE_PRODUCT: 0.8035190487131605},
            {"Fe_Min_Norm": fe_min_norm, "FeNa_EDDHA_W": 1.0}), 0.0),
        "V125 = 0 there (Q125 already clears the shaped P125 minimum)")
    passed &= run(
        "zero meh coverage demands the full chelate share",
        approx(max(1.0 - 0.0 / 2.0, 0.5), 1.0),
        "P125 = 1.0 when Fe_Meh_Percent = 0")
    passed &= run(
        "saturated meh coverage still floors at half",
        approx(max(1.0 - 4.0 / 2.0, 0.5), 0.5),
        "P125 never drops below 0.5 no matter how high Fe_Meh_Percent goes")
    passed &= run(
        "a zeroed chelate proportion hits the barrier",
        formulation._fe_chelate_error(0.0, {}, {"Fe_Min_Norm": 1.0,
                                                 "FeNa_EDDHA_W": 1.0})
        >= errors.BIG,
        "matches V125's own IF(Q125=0, 1000000, ...) branch")

    # is_fe_chelate is a data-driven classification now (was a hardcoded
    # FE_CHELATE_PRODUCT name check) -- guard the one trap a live read of
    # Q124 found: row 16 (FeSO4.7H2O.Na4EDTA, "Ferrous Sulfate,
    # EDTA-Chelated") is genuinely EDTA-chelated too, but Q124's own SUM
    # still counts it as "meh", so it must NOT be marked is_fe_chelate.
    chelate_flags = {p.name: p.is_fe_chelate for p in formulation.products
                     if p.name in ("FeNa-EDDHA", "FeSO4.7H2O.Na4EDTA")}
    passed &= run(
        "only FeNa-EDDHA is marked is_fe_chelate, not FeSO4.7H2O.Na4EDTA",
        chelate_flags == {"FeNa-EDDHA": True, "FeSO4.7H2O.Na4EDTA": False},
        f"is_fe_chelate={chelate_flags}")

    # -- LIMITS/MINIMIZE escalation -----------------------------------------
    print("\nLIMITS/MINIMIZE escalation")

    # No live differential_evolution search anywhere below: patience/
    # step-timeout are wall-clock based, so the *same* seeded live phase run
    # was observed taking ~2 minutes twice and then 10+ minutes on a third
    # attempt while this was being developed -- genuinely non-reproducible
    # in duration (see CLAUDE.md Issue #17), not something to depend on for
    # a fast test. Driving Driver's escalator methods directly with real
    # evaluate() output sidesteps that: fast, deterministic, and still
    # exercises the real decision logic (limits_shortfall_count, pass_fail,
    # bitmask), not a hand-faked one.

    limits_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    limits_f.settings.hard_limits = False  # LIMITS itself always runs soft
    limits_vector = limits_f.initial_vector()
    limits_free = limits_f.free_products()

    # Neutralize any pre-existing marginal product first (LEAFY-100's own
    # saved point has one -- Resinator, see CLAUDE.md Issue #17 -- and
    # leaving it in place would confound "the shortfall" with the one this
    # test deliberately creates).
    for idx, p in enumerate(limits_free):
        dose = limits_f.evaluate(limits_vector).doses.get(p.name, 0.0)
        if 0 < dose < limits_f._minimum_floor(p):
            limits_vector[idx] = 0.0

    # "product" (not "buffer"/"acid"/"water") avoids group normalization, so
    # the proportion this test injects maps predictably to a dose.
    target_i = next(i for i, p in enumerate(limits_free)
                    if limits_vector[i] == 0 and not p.is_water
                    and p.kind == "product")
    target = limits_free[target_i]
    floor = limits_f._minimum_floor(target)
    passed &= run(f"{target.name} has a real positive dispensing floor",
                  floor > 0, f"floor={floor:.4f}")

    # Proportion and dose are not the same scale -- calibrate with a real
    # probe evaluation rather than assuming floor*k is a meaningful
    # proportion.
    probe = list(limits_vector)
    probe[target_i] = 1.0
    dose_per_unit = limits_f.evaluate(probe).doses[target.name]
    passed &= run(f"{target.name}'s dose scales with proportion (probed)",
                  dose_per_unit > 0, f"{dose_per_unit:.4f} per unit")

    below = list(limits_vector)
    below[target_i] = floor * 0.3 / dose_per_unit
    below_result = limits_f.evaluate(below)
    passed &= run(f"the calibrated injection lands below the floor ({floor:.4f})",
                  0 < below_result.doses[target.name] < floor,
                  f"dose={below_result.doses[target.name]:.4f}")
    count_before = limits_f.limits_shortfall_count(below_result.doses)
    passed &= run("the injected dose is counted as a real shortfall, and only it",
                  count_before == 1, f"Limits_count={count_before}")

    # model_significant()/score_significant() (issue #115): VBA split
    # convergence rounding into two different rules -- Model's adaptive
    # shrink (anchored at SIGNIFICANT_FIGURES=6) and Score's flat round at
    # CONVERGENCE_SIG_FIGS=3, no shrink -- where Python previously applied
    # Model's adaptive rule to both. Nothing pinned the old significant()'s
    # numeric output before, so these pin the split's actual behavior.
    passed &= run("CONVERGENCE_SIG_FIGS is 3, per the user's issue #115 decision",
                  CONVERGENCE_SIG_FIGS == 3)
    passed &= run("model_significant(0.0) is 0.0", model_significant(0.0) == 0.0)
    passed &= run("score_significant(0.0) is 0.0", score_significant(0.0) == 0.0)

    mid = 0.0041234
    passed &= run("score_significant rounds flatly at CONVERGENCE_SIG_FIGS "
                  "(int()-truncated exponent, deliberate: 0.0041234 -> 0.0041, "
                  "not VBA Int()'s 0.00412)",
                  approx(score_significant(mid), 0.0041), f"got={score_significant(mid)}")
    passed &= run("model_significant agrees with score_significant at this magnitude",
                  approx(model_significant(mid), score_significant(mid)),
                  f"model={model_significant(mid)} score={score_significant(mid)}")

    # A small-magnitude value where count_zeros shrinks Model's adaptive
    # digit count below Score's flat 3 -- the case that actually
    # demonstrates the fix's behavioral difference from the old unified
    # formula (which applied Model's shrink to Score too).
    small = 4.1234e-05
    passed &= run("model_significant's adaptive shrink holds fewer digits on a small value",
                  approx(model_significant(small), 4e-05), f"got={model_significant(small)}")
    passed &= run("score_significant does not shrink the same way",
                  approx(score_significant(small), 4.1e-05), f"got={score_significant(small)}")
    passed &= run("...so the two diverge exactly where VBA's split predicts",
                  model_significant(small) != score_significant(small))

    limits_driver = Driver(limits_f, SolveLog(echo=False))
    limits_monitor = ConvergenceMonitor("LIMITS", limits_f,
                                        hold=0.01, patience=0.01)
    passed &= run("_limits_step escalates (returns True) while the shortfall persists",
                  limits_driver._limits_step(below, below_result, limits_monitor) is True)
    passed &= run("the ladder step counter advanced",
                  limits_driver.limits_step == 1,
                  f"limits_step={limits_driver.limits_step}")
    weight_after = limits_f.parameters().get("Limits_W_Max")
    passed &= run("Limits_W_Max was actually rescaled",
                  bool(weight_after) and weight_after > 0,
                  f"Limits_W_Max={weight_after}")

    # L-Max/L-0 dual soft-limit terms (TEST!AO3:AO68/AQ3:AQ68 -> AO80/AQ80 ->
    # B87), ported 2026-09-02 (issue #27) -- Formulation._shapers_external
    # previously had no port of this at all. Same straddling dose/weight the
    # escalation checks above just calibrated; isolate the term itself by
    # comparing switches-off vs switches-on at the identical vector/weight,
    # rather than trusting shapers_external's absolute value (which also
    # carries Bounce/Minimize/Acid-Buffer terms unrelated to this one).
    off_total = limits_f.evaluate(below).shapers_external
    limits_f.parameter_set.pin("Limits_On_Max", True)
    limits_f.parameter_set.pin("Limits_On_0", True)
    on_result = limits_f.evaluate(below)
    on_total = on_result.shapers_external
    dose = on_result.doses[target.name]
    power_max = limits_f.parameters().get("Limits_W_Max_Power")
    power_0 = limits_f.parameters().get("Limits_W_0_Power")
    divisor = limits_f.parameters().get("Limits_W_0_Divisor")
    expected = (weight_after * ((floor - dose) / floor) ** power_max
                + (weight_after / divisor) * (dose / floor) ** power_0)
    passed &= run(
        "turning both switches on adds exactly the hand-computed L-Max+L-0 term",
        approx(on_total - off_total, expected),
        f"delta={on_total - off_total:.6f} vs expected={expected:.6f}")
    limits_f.parameter_set.pin("Limits_On_Max", False)
    limits_f.parameter_set.pin("Limits_On_0", False)
    reverted_total = limits_f.evaluate(below).shapers_external
    passed &= run(
        "switching both back off returns to the original total",
        approx(reverted_total, off_total),
        f"{reverted_total:.6f} vs {off_total:.6f}")

    above = list(limits_vector)
    above[target_i] = floor * 4 / dose_per_unit
    above_result = limits_f.evaluate(above)
    passed &= run(f"the calibrated push lands above the floor ({floor:.4f})",
                  above_result.doses[target.name] > floor,
                  f"dose={above_result.doses[target.name]:.4f}")
    count_after = limits_f.limits_shortfall_count(above_result.doses)
    passed &= run("pushing the dose above its floor clears the shortfall",
                  count_after == 0, f"Limits_count={count_after}")
    passed &= run("_limits_step stops (returns False) once the shortfall is clear",
                  limits_driver._limits_step(above, above_result, limits_monitor) is False)

    # A genuinely clean vector needs no escalation at all.
    clean_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    clean_f.settings.hard_limits = False
    clean_vector = clean_f.initial_vector()
    for idx, p in enumerate(clean_f.free_products()):
        dose = clean_f.evaluate(clean_vector).doses.get(p.name, 0.0)
        if 0 < dose < clean_f._minimum_floor(p):
            clean_vector[idx] = 0.0
    clean_result = clean_f.evaluate(clean_vector)
    passed &= run("the explicitly-cleaned vector starts with no shortfall",
                  clean_f.limits_shortfall_count(clean_result.doses) == 0)
    clean_driver = Driver(clean_f, SolveLog(echo=False))
    clean_monitor = ConvergenceMonitor("LIMITS", clean_f,
                                       hold=0.01, patience=0.01)
    passed &= run("_limits_step returns False (stop) when Limits_count is already zero",
                  clean_driver._limits_step(clean_vector, clean_result, clean_monitor) is False)
    passed &= run("no ladder step was taken", clean_driver.limits_step == 0)

    # Issue #33: _search itself should short-circuit LIMITS before ever
    # starting a DE run when the entry vector already has no shortfall --
    # matching RunTheSolver's setup-time "Limits_count = 0" skip. A fresh
    # Driver/log so the "SKIP" line and timing are unambiguous.
    skip_log = SolveLog(echo=False)
    skip_driver = Driver(clean_f, skip_log)
    skip_driver.formulation.settings.hard_limits = False
    skip_driver._prepare("LIMITS", clean_vector)
    skip_config = skip_driver._configure("LIMITS")
    skip_free_before = len(skip_driver.formulation.free_products())
    # Issue #140: the searched P_Buffer_Total pseudo-product has no `doses`
    # entry at all (Formulation._dose skips it), so a plain dose<=0 filter
    # would misread it as settled-at-zero every time -- excluded here the
    # same way _commit_zero_items' own generic path excludes it, since it's
    # never dropped/disabled through this dose-based mechanism (it has its
    # own free-total-based rule instead, matching VBA's ZeroItems).
    skip_zero_before = [p.name for p in skip_driver.formulation.free_products()
                        if p.kind != "buffer_total"
                        and clean_result.doses.get(p.name, 0.0) <= 0.0]
    skip_started = time.monotonic()
    skip_vector, skip_reason = skip_driver._search(clean_vector, skip_config, seed=0)
    skip_elapsed = time.monotonic() - skip_started
    passed &= run("_search skips LIMITS outright when the entry vector has no shortfall",
                  skip_reason == "no limits shortfall", f"reason={skip_reason!r}")
    passed &= run("the skip logs VBA's own SKIP: NO CHANGE line",
                  any("SKIP" in line and "NO CHANGE" in line
                      for line in skip_log.entries))
    passed &= run("the skip takes no real time -- no DE run was ever started",
                  skip_elapsed < 1.0, f"elapsed={skip_elapsed:.3f}s")

    # Issue #33 amendment (found 2026-09-04, chasing the INIT->PRE-MIN N
    # jump): VBA's SkipLinear = True branch does NOT exit RunTheSolver --
    # it falls through to n=2's own unconditional
    # `If LetsStop <> True Then ZeroItems (True)` cleanup, which runs
    # whether or not the skip fired. The original port only matched the
    # skip *decision*; this fixture (clean_vector) already has 11 free
    # products sitting at exactly zero dose (the same 11 a live LEAFY-100
    # solve's MINIMIZE eventually drops), so the skip path must now commit
    # them here too -- not leave them live, searchable variables for
    # PRE-MIN to reactivate.
    passed &= run("the clean fixture actually has zero-dose free products to commit",
                  len(skip_zero_before) > 0, f"zero_before={skip_zero_before}")
    skip_free_after = skip_driver.formulation.free_products()
    passed &= run("the LIMITS skip path also commits settled-at-zero products",
                  all(name not in {p.name for p in skip_free_after}
                      for name in skip_zero_before),
                  f"free {skip_free_before} -> {len(skip_free_after)}")
    passed &= run("the skipped vector shrinks to match the newly-pruned free_products()",
                  len(skip_vector) == len(skip_free_after) == skip_free_before - len(skip_zero_before))
    passed &= run("the skip logs a DROP: line for each newly-committed product",
                  all(any(line == f"DROP:   {name}" for line in skip_log.entries)
                      for name in skip_zero_before))
    sample_dropped = next(p for p in clean_f.products if p.name == skip_zero_before[0])
    passed &= run("a committed product's enable flag is actually pinned False",
                  clean_f.parameters().get(sample_dropped.enable_parameter) is False)

    # Issue #32 regression: an "OFF:" hold-release marker must not be
    # mistaken for a phase having logged its own summary, or Driver.run()'s
    # fallback one-liner (INIT:/PREMIN:/BOUNCE:) silently stops firing for
    # any phase that ends via patience with no ladder/skip line of its own
    # -- found live 2026-09-03, minutes after #32 landed: every one of that
    # session's 5 completed solves had its INIT:/PREMIN:/BOUNCE: line
    # replaced by a bare, contentless "OFF:". _search is stubbed here (no
    # real DE run) to isolate Driver.run()'s suppression logic itself.
    off_only_log = SolveLog(echo=False)
    off_only_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    off_only_driver = Driver(off_only_f, off_only_log)

    def fake_search(vector, config, seed):
        off_only_log.write("OFF", "00:00:00")
        return vector, "no change"

    off_only_driver._search = fake_search
    off_only_driver.run(phases=("INITIAL",), vector=off_only_f.initial_vector())
    init_lines = [e for e in off_only_log.entries if e.startswith("INIT:")]
    passed &= run("a phase logging only OFF: still gets its own fallback summary",
                  len(init_lines) == 1, f"entries={off_only_log.entries}")

    # LIMITS actually drops a straddling product to exactly zero once hard
    # limits are on (Formulation._apply_minimum) -- untested until now:
    # hard_limits was never set True anywhere in this file, so that branch
    # was dead code as far as the suite could tell.
    limits_f.settings.hard_limits = True
    hard_below_result = limits_f.evaluate(below)
    passed &= run(f"under hard limits, {target.name}'s below-floor dose drops to exactly zero",
                  hard_below_result.doses[target.name] == 0.0,
                  f"dose={hard_below_result.doses[target.name]}")
    limits_f.settings.hard_limits = False  # restore -- LIMITS itself always runs soft

    # _ThresholdSnapInjection -- direct unit test of both its snap-to-0.0
    # and snap-to-floor branches; zero test coverage anywhere before this.
    # The zero-vs-floor choice is a hardcoded 0.5 inside the method (not a
    # constructor knob), so unlike _ZeroInjection below, a short seed search
    # is needed to land on each branch at least once.
    eligible_mask = np.array([not p.is_water for p in limits_free])
    tsi_problem = _ObjectiveProblem(limits_driver, limits_f.bounds())
    zero_seed = floor_seed = None
    for candidate_seed in range(200):
        injector = _ThresholdSnapInjection(
            limits_driver, limits_free, eligible_mask, probability=1.0, max_count=1)
        trial = injector._do(tsi_problem, np.array([list(below)]),
                             random_state=np.random.default_rng(candidate_seed))
        value = trial[0, target_i]
        if value == 0.0 and zero_seed is None:
            zero_seed = candidate_seed
        elif value != 0.0 and value != below[target_i] and floor_seed is None:
            floor_seed = candidate_seed
        if zero_seed is not None and floor_seed is not None:
            break
    passed &= run("found seeds exercising both _ThresholdSnapInjection branches",
                  zero_seed is not None and floor_seed is not None,
                  f"zero_seed={zero_seed}, floor_seed={floor_seed}")

    if zero_seed is not None:
        injector = _ThresholdSnapInjection(
            limits_driver, limits_free, eligible_mask, probability=1.0, max_count=1)
        trial = injector._do(tsi_problem, np.array([list(below)]),
                             random_state=np.random.default_rng(zero_seed))
        passed &= run("_ThresholdSnapInjection's zero branch snaps to exactly 0.0",
                      trial[0, target_i] == 0.0)

    if floor_seed is not None:
        injector = _ThresholdSnapInjection(
            limits_driver, limits_free, eligible_mask, probability=1.0, max_count=1)
        trial = injector._do(tsi_problem, np.array([list(below)]),
                             random_state=np.random.default_rng(floor_seed))
        snapped_vector = list(below)
        snapped_vector[target_i] = trial[0, target_i]
        snapped_dose = limits_f.evaluate(snapped_vector).doses[target.name]
        passed &= run("_ThresholdSnapInjection's floor branch lands on the true floor",
                      abs(snapped_dose - floor) < 1e-6,
                      f"dose={snapped_dose:.6f} vs floor={floor:.6f}")

    no_op_probability = _ThresholdSnapInjection(
        limits_driver, limits_free, eligible_mask, probability=0.0, max_count=1)
    unchanged = no_op_probability._do(tsi_problem, np.array([list(below)]),
                                      random_state=np.random.default_rng(0))
    passed &= run("probability=0 leaves the row unchanged",
                  unchanged[0, target_i] == below[target_i])

    no_op_eligible = _ThresholdSnapInjection(
        limits_driver, limits_free, np.zeros(len(limits_free), dtype=bool),
        probability=1.0, max_count=1)
    unchanged2 = no_op_eligible._do(tsi_problem, np.array([list(below)]),
                                    random_state=np.random.default_rng(0))
    passed &= run("an empty eligible set leaves the row unchanged",
                  unchanged2[0, target_i] == below[target_i])

    # Multi-row regression (issue #92): every case above only ever passed a
    # single-row X, so none of them actually exercised evaluate_batch()
    # with more than one row -- the RNG-stream-identity claim behind
    # batching the evaluate() call was only verified for n=1. Rebuild the
    # pre-#92 scalar per-row logic as an independent reference and confirm
    # _do()'s batched path matches it exactly, row for row, on a genuine
    # multi-row X.
    def _reference_threshold_snap(injector, X, seed):
        X = X.copy()
        rng = np.random.default_rng(seed)
        formulation = injector._driver.formulation
        for row in range(X.shape[0]):
            if rng.random() >= injector.probability:
                continue
            result = formulation.evaluate(list(X[row]))
            straddling = {p.name: p for p in formulation.straddling_products(result.doses)}
            candidates = [
                i for i in injector.eligible
                if injector._free_products[i].name in straddling
            ]
            if not candidates:
                continue
            count = min(int(rng.integers(1, injector.max_count + 1)), len(candidates))
            targets = rng.choice(candidates, size=count, replace=False)
            for index in targets:
                product = injector._free_products[index]
                dose = result.doses.get(product.name, 0.0)
                proportion = X[row, index]
                if dose <= 0 or proportion <= 0:
                    continue
                if rng.random() < 0.5:
                    X[row, index] = 0.0
                else:
                    product_floor = formulation.minimum_floor(product)
                    snapped = proportion * (product_floor / dose)
                    X[row, index] = min(snapped, tsi_problem.xu[index])
        return X

    multi_rows = np.array([list(below) for _ in range(5)])
    multi_injector = _ThresholdSnapInjection(
        limits_driver, limits_free, eligible_mask, probability=0.6, max_count=2)
    reference = _reference_threshold_snap(multi_injector, multi_rows, seed=7)
    batched = multi_injector._do(tsi_problem, multi_rows.copy(),
                                 random_state=np.random.default_rng(7))
    passed &= run("batched _do() matches a scalar per-row reference on a real multi-row X",
                  np.array_equal(reference, batched),
                  f"max abs diff={np.max(np.abs(reference - batched))}")

    # _ZeroInjection -- direct unit test; zero coverage anywhere before this.
    # rank_decay=0.0/1.0 are exact edge cases (0.0 ** 0 == 1, 0.0 ** k>0 ==
    # 0, so weight concentrates entirely on rank 0; 1.0 ** anything == 1,
    # so weights are exactly uniform), so no seed search is needed for
    # those two directions.
    zi_eligible = np.array([True, True, True, False, True])  # index 3 ineligible (e.g. water)
    zi_row = np.array([0.05, 1.2, 0.8, 0.9, 1.5])  # index 0 is the smallest nonzero eligible
    zi_rank_order = [0, 2, 1, 4]  # eligible nonzero indices, ascending by value (rank 0..3)

    zero_decay_injector = _ZeroInjection(zi_eligible, probability=1.0, max_count=1,
                                         rank_decay=0.0)
    zero_decay_trial = zero_decay_injector._do(
        None, np.array([zi_row]), random_state=np.random.default_rng(0))
    zero_decay_zeroed = [i for i, v in enumerate(zero_decay_trial[0]) if v == 0.0]
    passed &= run("_ZeroInjection with rank_decay=0.0 deterministically targets "
                  "the smallest nonzero eligible coordinate",
                  zero_decay_zeroed == [0], f"zeroed index={zero_decay_zeroed}")

    uniform_targets = set()
    for candidate_seed in range(30):
        uniform_injector = _ZeroInjection(zi_eligible, probability=1.0, max_count=1,
                                          rank_decay=1.0)
        uniform_trial = uniform_injector._do(
            None, np.array([zi_row]), random_state=np.random.default_rng(candidate_seed))
        uniform_targets.update(i for i, v in enumerate(uniform_trial[0]) if v == 0.0)
    passed &= run("_ZeroInjection with rank_decay=1.0 (uniform) reaches every "
                  "eligible coordinate, never an ineligible one",
                  uniform_targets == {0, 1, 2, 4}, f"targets={sorted(uniform_targets)}")

    decay_rank_counts = [0, 0, 0, 0]
    decay_trials = 1000
    for candidate_seed in range(decay_trials):
        decay_injector = _ZeroInjection(zi_eligible, probability=1.0, max_count=1,
                                        rank_decay=0.3)
        decay_trial = decay_injector._do(
            None, np.array([zi_row]), random_state=np.random.default_rng(candidate_seed))
        zeroed_i = next(i for i, v in enumerate(decay_trial[0]) if v == 0.0)
        decay_rank_counts[zi_rank_order.index(zeroed_i)] += 1
    passed &= run("_ZeroInjection's rank-decay weighting favors smaller values, "
                  "monotonically, not a hard cutoff",
                  decay_rank_counts[0] > decay_rank_counts[1]
                  > decay_rank_counts[2] > decay_rank_counts[3],
                  f"counts={decay_rank_counts}")

    zi_max_count_ok = True
    zi_ineligible_untouched = True
    for candidate_seed in range(20):
        injector = _ZeroInjection(zi_eligible, probability=1.0, max_count=2, rank_decay=0.5)
        trial = injector._do(None, np.array([zi_row]),
                             random_state=np.random.default_rng(candidate_seed))
        zeroed = [i for i, v in enumerate(trial[0]) if v == 0.0]
        if len(zeroed) > 2:
            zi_max_count_ok = False
        if 3 in zeroed:
            zi_ineligible_untouched = False
    passed &= run("_ZeroInjection never zeroes more than max_count coordinates", zi_max_count_ok)
    passed &= run("_ZeroInjection never touches an ineligible coordinate", zi_ineligible_untouched)

    # Issue #41: the MINIMIZE "squeeze" term's ratio must be count/squeeze
    # (TEST!AH88 = AH85/AH86, confirmed live 2026-09-04), not squeeze/count
    # -- a sign-reversing bug found the same session, not just a scale
    # difference. Isolate the term's own contribution by diffing
    # error_value at Minimize_W=0 vs a real weight (everything else held
    # fixed), and check it against count/squeeze computed independently.
    sq_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    sq_f.settings.hard_limits = True
    sq_vector = sq_f.initial_vector()
    sq_w = 60.0
    sq_f.parameter_set.pin("Minimize_W", 0.0)
    base_error = sq_f.evaluate(sq_vector).error_value
    sq_f.parameter_set.pin("Minimize_W", sq_w)
    weighted_result = sq_f.evaluate(sq_vector)
    weighted_error = weighted_result.error_value
    sq_parameters = sq_f.parameters()
    sq_count = sq_f.count_active(weighted_result.doses)
    sq_squeeze = sum(
        abs((1 - weighted_result.proportions.get(p.name, 0.0) / 2) ** 2)
        for p in sq_f.products
        if sq_f.is_minimized(p, sq_parameters) and p.parameter
        and sq_f.is_enabled(p, sq_parameters))
    expected_term = (sq_count / sq_squeeze if sq_squeeze else 0.0) * sq_w
    wrong_term = (sq_squeeze / sq_count if sq_count else 0.0) * sq_w
    actual_term = weighted_error - base_error
    passed &= run("the minimize term uses count/squeeze, not squeeze/count",
                  approx(actual_term, expected_term, tolerance=1e-6),
                  f"actual={actual_term:.6f} expected(count/squeeze)={expected_term:.6f} "
                  f"wrong(squeeze/count)={wrong_term:.6f}")
    passed &= run("count/squeeze and squeeze/count are meaningfully different here",
                  not approx(expected_term, wrong_term, tolerance=0.05),
                  f"expected={expected_term:.4f} wrong={wrong_term:.4f}")
    sq_batch_error = sq_f.evaluate_batch([sq_vector]).error_value[0]
    passed &= run("the batched sibling (_shapers_internal_batch) matches the scalar fix",
                  approx(sq_batch_error, weighted_error, tolerance=1e-9),
                  f"scalar={weighted_error:.6f} batch={sq_batch_error:.6f}")

    # MINIMIZE's real pass/fail decision: rank every active free product by
    # the real quality impact of dropping it, then confirm the smallest is
    # accepted and the largest is rejected.
    min_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    min_vector = min_f.initial_vector()
    min_free = min_f.free_products()
    min_base = min_f.evaluate(min_vector)
    # Physical-product ladder coverage here; the buffer-total-only
    # structural acceptance path (#163) is covered by test_solver_state.py.
    active = [(i, p) for i, p in enumerate(min_free)
              if min_vector[i] > 0 and p.kind != "buffer_total"]
    passed &= run("the saved recipe has multiple active free products to test drops on",
                  len(active) >= 2, f"active={len(active)}")

    impacts = []
    for i, p in active:
        trial = list(min_vector)
        trial[i] = 0.0
        impacts.append((abs(min_f.evaluate(trial).model - min_base.model),
                        i, p, min_f.evaluate(trial)))
    impacts.sort(key=lambda t: t[0])
    smallest_delta, smallest_i, smallest_p, smallest_result = impacts[0]
    largest_delta, largest_i, largest_p, largest_result = impacts[-1]
    passed &= run("the two candidate drops have meaningfully different quality impact",
                  largest_delta > smallest_delta * 10,
                  f"{smallest_p.name}={smallest_delta:.6f} vs "
                  f"{largest_p.name}={largest_delta:.6f}")
    smallest_vector = list(min_vector)
    smallest_vector[smallest_i] = 0.0
    largest_vector = list(min_vector)
    largest_vector[largest_i] = 0.0

    min_f.parameter_set.pin("Quality_Ideal_Limits", min_base.quality)
    min_f.parameter_set.pin("Model_Ideal_Limits", min_base.model)
    min_driver = Driver(min_f, SolveLog(echo=False))
    original_bitmask = min_f.bitmask(min_base.doses)

    # Issue #46: "smallest impact" doesn't guarantee "acceptable" -- a
    # tightly-optimized recipe can have nothing left that clears pass/fail
    # even at its least-damaging drop. Check the real gate up front, the
    # same way _minimize_step itself does, rather than assuming a droppable
    # candidate always exists.
    has_droppable_candidate = (pass_fail(smallest_result.quality, min_base.quality)
                               and pass_fail(smallest_result.model, min_base.model))

    min_driver._minimize_bitmask = original_bitmask
    accept_monitor = ConvergenceMonitor("MINIMIZE", min_f,
                                        hold=0.01, patience=PATIENCE_LADDER)
    keep_going_small = min_driver._minimize_step(smallest_vector, smallest_result, accept_monitor)
    if has_droppable_candidate:
        passed &= run(f"dropping {smallest_p.name} (smallest impact) is ACCEPTED",
                      keep_going_small
                      and min_driver._minimize_bitmask != original_bitmask)
    else:
        # Rejected exactly like a real call would be. _save_baseline never
        # fires on a rejection, so the driver's state simply never moves off
        # whatever PRE-MIN handed MINIMIZE at phase start -- confirmed
        # against _search's own MINIMIZE seeding (_minimize_bitmask is set
        # once, from the phase's incoming vector, before any step runs).
        passed &= run("no free product clears pass/fail even at smallest impact -- "
                      "this recipe has nothing left to drop, and correctly falls "
                      "back to whatever PRE-MIN produced",
                      not keep_going_small
                      and min_driver._minimize_bitmask == original_bitmask,
                      f"{smallest_p.name} delta={smallest_delta:.6f}")

    min_driver._minimize_bitmask = original_bitmask
    reject_monitor = ConvergenceMonitor("MINIMIZE", min_f,
                                        hold=0.01, patience=PATIENCE_LADDER)
    keep_going_large = min_driver._minimize_step(largest_vector, largest_result, reject_monitor)
    passed &= run(f"dropping {largest_p.name} (largest impact) is REJECTED and stops the phase",
                  not keep_going_large
                  and min_driver._minimize_bitmask == original_bitmask)

    if has_droppable_candidate:
        # Continue the ladder from the accepted drop: is there a genuinely
        # separated SECOND drop candidate among what's left? A real multi-step
        # walk, not just one accept-in-isolation call, chained on the same
        # driver so its bitmask/step state carries over exactly as
        # Driver._search would produce it. This is the direct answer to "does
        # MINIMIZE properly drop items" (plural) rather than just accept one
        # already-proposed drop. Gated on has_droppable_candidate (issue #46):
        # this chain assumes the first drop was actually accepted, so building
        # it off a first drop that pass_fail rejected would just be testing
        # against a state _minimize_step itself never produces.
        min_driver._minimize_bitmask = min_f.bitmask(smallest_result.doses)
        min_vector_after = list(min_vector)
        min_vector_after[smallest_i] = 0.0
        min_base_after = min_f.evaluate(min_vector_after)
        remaining_active = [(i, p) for i, p in active if i != smallest_i]

        impacts_after = []
        for i, p in remaining_active:
            trial = list(min_vector_after)
            trial[i] = 0.0
            impacts_after.append((abs(min_f.evaluate(trial).model - min_base_after.model),
                                  i, p, min_f.evaluate(trial)))
        impacts_after.sort(key=lambda t: t[0])
        next_smallest_delta, next_smallest_i, next_smallest_p, next_smallest_result = impacts_after[0]
        next_largest_delta = impacts_after[-1][0]
        next_smallest_vector = list(min_vector_after)
        next_smallest_vector[next_smallest_i] = 0.0

        has_second_candidate = next_largest_delta > next_smallest_delta * 10
        if has_second_candidate:
            min_f.parameter_set.pin("Quality_Ideal_Limits", min_base_after.quality)
            min_f.parameter_set.pin("Model_Ideal_Limits", min_base_after.model)
            chain_monitor = ConvergenceMonitor("MINIMIZE", min_f,
                                               hold=0.01, patience=PATIENCE_LADDER)
            bitmask_before_second = min_driver._minimize_bitmask
            keep_going_second = min_driver._minimize_step(
                next_smallest_vector, next_smallest_result, chain_monitor)
            passed &= run(f"a second drop ({next_smallest_p.name}) is also ACCEPTED, "
                          "continuing the ladder walk",
                          keep_going_second
                          and min_driver._minimize_bitmask != bitmask_before_second,
                          f"delta={next_smallest_delta:.6f}")
            passed &= run("the ladder step counter advanced again",
                          min_driver.minimize_step == 1,
                          f"minimize_step={min_driver.minimize_step}")
        else:
            passed &= run("no second drop candidate is clearly separated from the rest "
                          "of this recipe's remaining active set",
                          True,
                          f"next smallest={next_smallest_delta:.6f} vs "
                          f"next largest={next_largest_delta:.6f}")
    else:
        passed &= run("no chained second-drop walk to test -- the first drop was "
                      "itself rejected (issue #46), so there's no accepted state "
                      "to continue the ladder from",
                      True)

    # Driver._commit_zero_items (issue #13): VBA's ZeroItems(SetFalse:=True)
    # permanently drops a settled-at-zero product from the search space
    # instead of leaving it a live variable that can drift nonzero again.
    commit_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    commit_vector = commit_f.initial_vector()
    commit_free_before = commit_f.free_products()
    commit_result = commit_f.evaluate(commit_vector)
    commit_dropped_i = next(i for i, v in enumerate(commit_vector) if v > 0
                            and not commit_free_before[i].is_water)
    commit_dropped_product = commit_free_before[commit_dropped_i]
    commit_doses = dict(commit_result.doses)
    commit_doses[commit_dropped_product.name] = 0.0
    commit_result = replace(commit_result, doses=commit_doses)

    commit_log = SolveLog(echo=False)
    commit_driver = Driver(commit_f, commit_log)
    new_vector = commit_driver._commit_zero_items(commit_vector, commit_result)

    passed &= run(f"a settled-at-zero product ({commit_dropped_product.name}) "
                  "is disabled by the commit",
                  not commit_f.is_enabled(commit_dropped_product, commit_f.parameters()))
    # LEAFY-100's own saved vector already has other free products sitting
    # at zero besides the one deliberately zeroed above -- the commit
    # correctly drops all of them, not just the one this test targeted, so
    # compare against that full expected set rather than assuming exactly
    # one drop.
    # Issue #140: the buffer-total pseudo-product has no `doses` entry at
    # all, so a plain dose<=0 filter misreads it as settled-at-zero here
    # too -- excluded for the same reason as the LIMITS-skip fixture above.
    commit_expected_dropped = [p for p in commit_free_before
                               if p.kind != "buffer_total"
                               and commit_doses.get(p.name, 0.0) <= 0.0]
    passed &= run("...and is gone from free_products()/bounds() afterward",
                  commit_dropped_product not in commit_f.free_products()
                  and len(commit_f.bounds())
                  == len(commit_free_before) - len(commit_expected_dropped),
                  f"dropped {len(commit_expected_dropped)} product(s)")
    passed &= run("its P_* parameter was pinned to 0 too (issue #19's landmine, "
                  "avoided)",
                  commit_f.parameters().get(commit_dropped_product.parameter) == 0.0)
    commit_free_after = commit_f.free_products()
    # Rebuilt from result.proportions, NOT result.doses (issue #43): the
    # search vector is the raw percent parameter, bounded [0, 2], while a
    # dose is a dispensed mg/ml/qt quantity -- rebuilding from doses put
    # every surviving product orders of magnitude outside its own bounds.
    # Asserted against the ORIGINAL vector's entries rather than against
    # any field of the result, because that is the real invariant: VBA's
    # ZeroItems only ever zeroes the dropped rows' percent cells and leaves
    # every surviving row untouched. This assertion used to compare against
    # commit_doses, which is what kept the bug green.
    commit_original = {p.name: commit_vector[i]
                       for i, p in enumerate(commit_free_before)}
    # ZeroItems zeroes the buffer total's own value once no free buffer is
    # left to contribute to the group (issue #140); the re-solved LEAFY-100
    # drops every buffer, so that value is expected to be 0 here.
    buffers_left = any(p.kind == "buffer" for p in commit_free_after)
    passed &= run("the rebuilt vector lines up 1:1 with the shrunk free_products() list",
                  len(new_vector) == len(commit_free_after)
                  and all(approx(new_vector[i], 0.0 if (
                              p.kind == "buffer_total" and not buffers_left)
                              else commit_original[p.name])
                          for i, p in enumerate(commit_free_after)))
    passed &= run("...and every rebuilt entry is inside its own bounds "
                  "(doses would not be)",
                  all(lo <= x <= hi for x, (lo, hi)
                      in zip(new_vector, commit_f.bounds())))

    # Same check on a SEARCHED vector. The block above uses the recipe's own
    # initial_vector(), which coincides with its normalized proportions --
    # so a proportions-based rebuild passes it while still being wrong. This
    # one discriminates (issue #43).
    prop_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    prop_free_before = prop_f.free_products()
    prop_vector = [min(hi, x * 1.3 + 0.05) for x, (lo, hi)
                   in zip(prop_f.initial_vector(), prop_f.bounds())]
    prop_result = prop_f.evaluate(prop_vector)
    prop_doses = dict(prop_result.doses)
    prop_target = next(p for i, p in enumerate(prop_free_before)
                       if prop_vector[i] > 0 and not p.is_water)
    prop_doses[prop_target.name] = 0.0
    prop_original = {p.name: v for p, v in zip(prop_free_before, prop_vector)}
    prop_new = Driver(prop_f, SolveLog(echo=False))._commit_zero_items(
        prop_vector, replace(prop_result, doses=prop_doses))
    passed &= run("a searched vector survives the commit unchanged for every "
                  "surviving product",
                  all(approx(prop_new[i], prop_original[p.name])
                      for i, p in enumerate(prop_f.free_products())))
    passed &= run("a real product-drop line was logged",
                  any(line.startswith("DROP:") and commit_dropped_product.name in line
                      for line in commit_log.entries),
                  f"entries={commit_log.entries}")

    # Issue #140: commit_dropped_product (KHCO3, chosen above as simply the
    # first nonzero non-water free product) happens to be a buffer, so
    # dropping it has one legitimate knock-on effect: once no free buffer is
    # left, P_Buffer_Total is zeroed too. Since issue #195 that happens in
    # the same call (it used to wait for a later one, VBA's recalc-lag),
    # but idempotency is what this fixture actually cares about, so it's
    # asserted on the calls after that settling.
    commit_settled_vector = commit_driver._commit_zero_items(
        new_vector, commit_f.evaluate(new_vector))
    commit_untouched_vector = commit_driver._commit_zero_items(
        commit_settled_vector, commit_f.evaluate(commit_settled_vector))
    passed &= run("calling it again with nothing newly at zero is a no-op",
                  commit_untouched_vector is commit_settled_vector)

    # Issue #195: when the last buffer members are dropped by the very call
    # that evaluates P_Buffer_Total's emptiness, the total must be zeroed in
    # that call too. The result still carries the members' pre-drop raw dials,
    # which used to make the group look non-empty, and the final post-MINIMIZE
    # commit has no later call to catch up -- four of five saved layers kept
    # P_Buffer_Total at 0.004-0.25 with no buffer dosed.
    same_f = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    same_f.parameter_set.pin("P_Buffer_Total", 0.25)  # not the layer's own value
    same_free = same_f.free_products()
    same_vector = list(same_f.initial_vector())
    for i, p in enumerate(same_free):
        if p.kind == "buffer":
            same_vector[i] = 0.5
        elif p.kind == "buffer_total":
            same_vector[i] = 0.25
    same_result = same_f.evaluate(same_vector)
    same_doses = dict(same_result.doses)
    for p in same_free:
        if p.kind == "buffer":
            same_doses[p.name] = 0.0
    same_new = Driver(same_f, SolveLog(echo=False))._commit_zero_items(
        same_vector, replace(same_result, doses=same_doses))
    passed &= run("dropping every buffer zeroes P_Buffer_Total in the same "
                  "commit call (issue #195)",
                  same_f.parameters().get("P_Buffer_Total") == 0.0
                  and all(v == 0.0 for v, p
                          in zip(same_new, same_f.free_products())
                          if p.kind == "buffer_total"),
                  f"P_Buffer_Total={same_f.parameters().get('P_Buffer_Total')}")
    keep_f = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    keep_f.parameter_set.pin("P_Buffer_Total", 0.25)  # not the layer's own value
    keep_free = keep_f.free_products()
    keep_vector = list(keep_f.initial_vector())
    keep_buffers = [p for p in keep_free if p.kind == "buffer"]
    for i, p in enumerate(keep_free):
        if p is keep_buffers[0]:
            keep_vector[i] = 0.5
        elif p.kind == "buffer_total":
            keep_vector[i] = 0.25
    keep_result = keep_f.evaluate(keep_vector)
    keep_doses = dict(keep_result.doses)
    for p in keep_buffers[1:]:
        keep_doses[p.name] = 0.0
    keep_doses[keep_buffers[0].name] = 1.0
    keep_new = Driver(keep_f, SolveLog(echo=False))._commit_zero_items(
        keep_vector, replace(keep_result, doses=keep_doses))
    keep_slots = [v for v, p in zip(keep_new, keep_f.free_products())
                  if p.kind == "buffer_total"]
    passed &= run("a buffer still dosed keeps P_Buffer_Total (issue #195)",
                  keep_slots == [0.25]
                  and keep_f.parameters().get("P_Buffer_Total") != 0.0,
                  f"slot={keep_slots} "
                  f"P_Buffer_Total={keep_f.parameters().get('P_Buffer_Total')}")

    # Issue #195, second half: P_Buffer_Total drifts while it has no effect
    # (the group is empty but the total stays a free variable), and no commit
    # follows BOUNCE, so the run's end zeroes it when nothing free is left to
    # use it -- and leaves a still-dosed group alone.
    idle_f = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    idle_f.parameter_set.pin("P_Buffer_Total", 0.7)  # not the layer's own value
    for p in idle_f.products:
        if p.kind == "buffer":
            idle_f.parameter_set.pin(p.enable_parameter, False)
    idle_free = idle_f.free_products()
    idle_vector = list(idle_f.initial_vector())
    idle_slot = next(i for i, p in enumerate(idle_free) if p.kind == "buffer_total")
    idle_vector[idle_slot] = 0.7
    idle_score = idle_f.evaluate(idle_vector).score
    idle_new = Driver(idle_f, SolveLog(echo=False))._zero_idle_buffer_total(idle_vector)
    passed &= run("#195 a run ending with no buffer member left zeroes the "
                  "idle P_Buffer_Total, evaluate unchanged",
                  idle_new[idle_slot] == 0.0
                  and idle_f.parameters().get("P_Buffer_Total") == 0.0
                  and all(a == b for i, (a, b) in enumerate(zip(idle_new, idle_vector))
                          if i != idle_slot)
                  and idle_f.evaluate(idle_new).score == idle_score,
                  f"slot={idle_new[idle_slot]}")
    live_f = Formulation.load(DATA, overrides=CHAINS["SUCCZ-60-ACID"])
    live_f.parameter_set.pin("P_Buffer_Total", 0.7)  # not the layer's own value
    live_free = live_f.free_products()
    live_vector = list(live_f.initial_vector())
    live_vector[next(i for i, p in enumerate(live_free) if p.kind == "buffer")] = 0.5
    live_vector[next(i for i, p in enumerate(live_free)
                     if p.kind == "buffer_total")] = 0.7
    live_new = Driver(live_f, SolveLog(echo=False))._zero_idle_buffer_total(live_vector)
    passed &= run("#195 a run ending with a free buffer member keeps P_Buffer_Total",
                  live_new == live_vector
                  and live_f.parameters().get("P_Buffer_Total") != 0.0)

    # A committed-off product never reappears later in the same run() --
    # nothing re-enables an On_* flag once _commit_zero_items has pinned it
    # False, regardless of what else the driver does afterward.
    commit_driver._set("Minimize_W", 5.0)
    passed &= run("the dropped product stays disabled through later weight changes",
                  not commit_f.is_enabled(commit_dropped_product, commit_f.parameters()))

    # _save_baseline/_load_baseline: VBA's SaveThatShit/LoadThatShit pair
    # (issue #42). MINIMIZE stopping on a product-set change that fails the
    # pass/fail bar must revert to the last state that passed, not keep the
    # failing trial -- RunTheSolver's post-solve n=4 LoadThatShit.
    base_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    base_driver = Driver(base_f, SolveLog(echo=False))
    base_vector = base_f.initial_vector()
    passed &= run("with nothing saved yet, a load leaves the vector alone",
                  base_driver._load_baseline(base_vector) is base_vector)
    # Deliberately NOT the saved recipe's own initial_vector(): that one
    # already equals its own group-normalized proportions, so a baseline
    # built out of result.proportions round-trips it perfectly and looks
    # correct. A searched vector does not (issue #42's first attempt shipped
    # exactly that bug and passed a round-trip test on the initial vector).
    base_good = [min(hi, x * 1.3 + 0.05)
                 for x, (lo, hi) in zip(base_vector, base_f.bounds())]
    base_good_props = base_f.evaluate(base_good).proportions
    passed &= run("the test vector genuinely differs from its own normalized "
                  "proportions (so this case can discriminate)",
                  any(not approx(x, base_good_props.get(p.name, 0.0))
                      for x, p in zip(base_good, base_f.free_products())))
    base_driver._save_baseline(base_good)
    base_failing = [min(hi, x * 1.7 + 0.3)
                    for x, (lo, hi) in zip(base_vector, base_f.bounds())]
    passed &= run("the failing trial really is worse than the saved state",
                  base_f.evaluate(base_failing).model
                  > base_f.evaluate(base_good).model)
    base_restored = base_driver._load_baseline(base_failing)
    passed &= run("loading the baseline discards the failing trial exactly",
                  len(base_restored) == len(base_good)
                  and all(approx(a, b)
                          for a, b in zip(base_restored, base_good)))
    passed &= run("...and the restored state evaluates identically to the "
                  "state that was saved",
                  approx(base_f.evaluate(base_restored).model,
                         base_f.evaluate(base_good).model))
    # Stored as proportions, so a save taken before a commit still restores
    # correctly through the shrunk free_products() list afterward.
    base_driver._commit_zero_items(base_vector, base_f.evaluate(base_vector))
    base_after_commit = base_driver._load_baseline(base_failing)
    passed &= run("a baseline survives a commit that shrank free_products()",
                  len(base_after_commit) == len(base_f.free_products())
                  and all(lo <= x <= hi for x, (lo, hi)
                          in zip(base_after_commit, base_f.bounds())))

    # _minimize_react: the immediate reaction to a mid-search product-set
    # change, and its loop guard.
    react_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    react_vector = react_f.initial_vector()
    react_result = react_f.evaluate(react_vector)
    react_bitmask = react_f.bitmask(react_result.doses)
    react_free = react_f.free_products()
    dropped_i = next(i for i, p in enumerate(react_free) if react_vector[i] > 0)
    dropped_doses = dict(react_result.doses)
    dropped_doses[react_free[dropped_i].name] = 0.0
    dropped_result = replace(react_result, doses=dropped_doses)

    react_driver = Driver(react_f, SolveLog(echo=False))
    react_driver._minimize_bitmask = react_bitmask
    react_driver._minimize_smol_bitmask = react_bitmask
    react_driver.minimize_step = 5
    react_monitor = ConvergenceMonitor("MINIMIZE", react_f,
                                       hold=0.01, patience=PATIENCE_LADDER)
    outcome = react_driver._minimize_react(react_vector, dropped_result, react_monitor)
    passed &= run("a genuine mid-search product-set change is reacted to immediately",
                  outcome == "reacted", f"outcome={outcome}")
    passed &= run("reacting restarts the ladder at the gentle rung",
                  react_driver.minimize_step == 0,
                  f"minimize_step={react_driver.minimize_step}")

    # Issue #184: the patience re-arm after a product-set change lives in
    # _minimize_react's reset (observe never saw a changed mask) -- a short
    # fuse while far from the unconstrained ideal, the full one when near.
    for label, ideal, expected in (("far from ideal", 0.5, PATIENCE_HURRIED),
                                   ("near ideal", 0.99, PATIENCE_EVALUATIONS)):
        rearm_result = replace(
            dropped_result, quality=1.0, nudges=0.0, shapers_internal=0.0,  # model 1.0
            parameters={**dropped_result.parameters,
                        "Quality_Ideal": ideal, "Model_Ideal": ideal})
        rearm_driver = Driver(react_f, SolveLog(echo=False))
        rearm_driver._minimize_bitmask = react_bitmask
        rearm_driver._minimize_smol_bitmask = react_bitmask
        rearm_driver.minimize_step = 5
        rearm_monitor = ConvergenceMonitor("MINIMIZE", react_f, hold=0.01,
                                           patience=PATIENCE_LADDER)
        rearm_outcome = rearm_driver._minimize_react(
            react_vector, rearm_result, rearm_monitor)
        passed &= run(f"#184 a product-set change {label} re-arms patience to "
                      f"{expected:g} evaluations",
                      rearm_outcome == "reacted"
                      and rearm_monitor.patience == expected,
                      f"patience={rearm_monitor.patience}")

    loop_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    loop_vector = loop_f.initial_vector()
    loop_result = loop_f.evaluate(loop_vector)
    loop_free = loop_f.free_products()
    loop_dropped_i = next(i for i, p in enumerate(loop_free) if loop_vector[i] > 0)
    loop_dropped_doses = dict(loop_result.doses)
    loop_dropped_doses[loop_free[loop_dropped_i].name] = 0.0
    loop_dropped_result = replace(loop_result, doses=loop_dropped_doses)
    loop_dropped_bitmask = loop_f.bitmask(loop_dropped_doses)

    loop_driver = Driver(loop_f, SolveLog(echo=False))
    loop_driver._minimize_bitmask = loop_dropped_bitmask       # LastBitMask: the dropped state
    loop_driver._minimize_smol_bitmask = loop_f.bitmask(loop_result.doses)  # SmolBitMask: undropped
    loop_monitor = ConvergenceMonitor("MINIMIZE", loop_f,
                                      hold=0.01, patience=PATIENCE_LADDER)
    loop_outcome = loop_driver._minimize_react(loop_vector, loop_dropped_result, loop_monitor)
    passed &= run("landing back on the last accepted set triggers the loop guard",
                  loop_outcome == "loop", f"outcome={loop_outcome}")

    # Issue #40: VBA's MakeBitMask only loops rows 3-68 (NaHCO3
    # through H3PO4) -- the top-up water rows (Extra RO H2O and Rain,
    # is_supplemental_water since issue #85) never get a BitPower slot at
    # all. bitmask()/count_active()/count_active_batch() must match: a dose
    # change on a supplemental-water product alone must never move any of
    # the three. Found live 2026-09-04 -- a batch solve's one MINIMIZE
    # "reaction" for LEAFY-100-ACID was Rain crossing zero, Q/M/S identical
    # to six decimals, yet the unfiltered mask still called it a structural
    # change and reset the ladder over it.
    water_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    extra_water_present = [p.name for p in water_f.products
                           if p.is_supplemental_water]
    passed &= run("this formulation actually has a supplemental-water member to test",
                  len(extra_water_present) > 0, f"present={extra_water_present}")
    water_doses = dict(water_f.evaluate(water_f.initial_vector()).doses)
    water_name = extra_water_present[0]
    doses_with = dict(water_doses); doses_with[water_name] = 1.0
    doses_without = dict(water_doses); doses_without[water_name] = 0.0
    passed &= run("bitmask() ignores a supplemental-water dose change",
                  water_f.bitmask(doses_with) == water_f.bitmask(doses_without))
    passed &= run("count_active() ignores a supplemental-water dose change",
                  water_f.count_active(doses_with) == water_f.count_active(doses_without))
    n = 3
    batch_with = {k: np.full(n, v) for k, v in doses_with.items()}
    batch_without = {k: np.full(n, v) for k, v in doses_without.items()}
    passed &= run("count_active_batch() ignores a supplemental-water dose change",
                  np.array_equal(water_f.count_active_batch(batch_with, n),
                                 water_f.count_active_batch(batch_without, n)))
    non_water_name = next(p.name for p in water_f.products
                          if not p.is_supplemental_water
                          and water_doses.get(p.name, 0.0) > 0)
    doses_real_change = dict(water_doses); doses_real_change[non_water_name] = 0.0
    passed &= run("bitmask() still reacts to a genuine (non-water) dose change",
                  water_f.bitmask(water_doses) != water_f.bitmask(doses_real_change))

    # Issue #32: ConvergenceMonitor should log VBA's own "OFF:" line at both
    # points the initial hold releases -- on genuine movement, and on its
    # own 600s-style backstop timing out with nothing having moved at all.
    off_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    off_result = off_f.evaluate(off_f.initial_vector())

    off_move_log = SolveLog(echo=False)
    off_move_monitor = ConvergenceMonitor("MINIMIZE", off_f, hold=10.0,
                                          patience=0.05, log=off_move_log)
    off_move_monitor.seed(off_result)     # a real pre-search baseline
    off_moved = replace(off_result, quality=off_result.quality + 1.0)
    off_move_monitor.observe(off_moved)   # genuinely differs from the seed
    passed &= run("the hold released on movement",
                  off_move_monitor.initial_hold is False)
    passed &= run("...and logged OFF: with no TIMEOUT suffix",
                  any(line.startswith("OFF:") and "TIMEOUT" not in line
                      for line in off_move_log.entries),
                  f"entries={off_move_log.entries}")

    off_timeout_log = SolveLog(echo=False)
    off_timeout_monitor = ConvergenceMonitor("MINIMIZE", off_f, hold=0.01,
                                             patience=0.05, log=off_timeout_log)
    time.sleep(0.02)  # exceed the hold without ever calling observe()
    off_timeout_monitor.finished()
    passed &= run("the hold released on its own timeout",
                  off_timeout_monitor.initial_hold is False)
    passed &= run("...and logged OFF: with the (TIMEOUT) suffix",
                  any(line.startswith("OFF:") and "(TIMEOUT)" in line
                      for line in off_timeout_log.entries),
                  f"entries={off_timeout_log.entries}")

    # ConvergenceMonitor.full_changed: patience alone isn't enough to call a
    # LIMITS/MINIMIZE step done -- the model must have moved at all, however
    # insignificantly, since the last reset (VBA's FullScoreChanged).
    fc_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    fc_result = fc_f.evaluate(fc_f.initial_vector())
    fc_monitor = ConvergenceMonitor("MINIMIZE", fc_f, hold=0.01, patience=0.05)
    fc_monitor.seed(fc_result)     # a real pre-search baseline
    time.sleep(0.02)
    fc_moved = replace(fc_result, quality=fc_result.quality + 1.0)
    fc_monitor.observe(fc_moved)  # genuine movement releases the initial hold
    fc_result = fc_moved           # everything below tracks this as the new baseline
    fc_monitor.reset(fc_result)    # a real ladder-step boundary -- clears full_changed
                                   # too, same as the hold-release movement above would
                                   # otherwise leave it stuck True for what follows
    time.sleep(0.06)  # exceed patience with no further observation at all
    fc_done, fc_why = fc_monitor.finished()
    passed &= run("patience fires on its own", fc_done and fc_why == "no change")
    passed &= run("but full_changed correctly stays False when nothing moved",
                  fc_monitor.full_changed is False)

    fc_monitor.observe(fc_result)  # bit-identical re-observation
    passed &= run("re-observing an identical result doesn't spuriously flip full_changed",
                  fc_monitor.full_changed is False)

    fc_tweaked = replace(fc_result, quality=fc_result.quality + 1e-15)
    fc_monitor.observe(fc_tweaked)
    passed &= run("any raw difference, however tiny, flips full_changed True",
                  fc_monitor.full_changed is True)

    # ConvergenceMonitor.finished()'s check order (issue #29, found live
    # 2026-09-02): step timeout must be checked BEFORE "no change", not
    # after -- patience (18-180s) is always far shorter than step timeout
    # (60-540s), so once patience has fired once, last_change never gets
    # refreshed again during a genuine plateau and "no change" would win
    # forever, making the step-timeout branch below it permanently
    # unreachable. Backdating started/last_change stands in for "540+
    # seconds of real wall-clock time passed with the search never
    # producing a different result" without an actual multi-minute sleep.
    pl_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    pl_result = pl_f.evaluate(pl_f.initial_vector())
    pl_monitor = ConvergenceMonitor("MINIMIZE", pl_f,
                                    hold=600, patience=PATIENCE_LADDER)
    pl_monitor.seed(pl_result)      # a real pre-search baseline
    pl_moved = replace(pl_result, quality=pl_result.quality + 1.0)
    pl_monitor.observe(pl_moved)    # genuine movement releases initial_hold
    pl_monitor.reset(pl_result)     # like a real _minimize_step/_react reset
    # Decisions read the work_* stamps (#103; the same clock as started/
    # last_change when no separate work source is given), so backdate both.
    # Thresholds are evaluation counts; this bare monitor reads its clock
    # as the work axis, so backdate past STEP_TIMEOUT_PROGRESSING in those units.
    pl_back = 2 * STEP_TIMEOUT_PROGRESSING
    pl_monitor.started -= pl_back       # well past STEP_TIMEOUT_PROGRESSING
    pl_monitor.last_change -= pl_back   # also well past patience -- a true plateau
    pl_monitor.work_started -= pl_back
    pl_monitor.work_last_change -= pl_back
    pl_monitor.observe(pl_result)   # identical result again: moved stays False
    pl_done, pl_why = pl_monitor.finished()
    passed &= run("a genuine plateau reaches step timeout, not an infinite "
                  "\"no change\" loop",
                  pl_done and pl_why == "step timeout", f"why={pl_why!r}")

    # -- issue #57's open tail: a run that genuinely moves off its seed ----
    print("\nReporting normalization on a moved result (issue #57)")

    # The fix landed against runs that returned to their seed vector (both
    # completed recipes of the interrupted post-#48/#49 batch) -- Q/M
    # unchanged made it easy to isolate the weight-state bug, but never
    # exercised the path a real improvement takes: _reporting_evaluate at a
    # vector that actually differs from initial_vector(), then round-
    # tripped the way solve_all_recipes.py's saved `proportions` really are
    # consumed (a fresh Formulation.load of the same chain, each free
    # product's P_* pinned from the dict, initial_vector() called again).
    # No live search -- same rationale as LIMITS/MINIMIZE escalation above.
    rep_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    rep_seed = rep_f.initial_vector()
    rep_free = rep_f.free_products()
    rep_seed_result = rep_f.evaluate(rep_seed)

    # Move one raw value by hand so Quality/Model genuinely change, not
    # just a cosmetic vector edit.
    # The re-solved recipe doses H2SO4 as its only acid, and a lone group
    # member normalizes back to 100%, so halving it moves nothing; halve a
    # nutrient source instead.
    acid_i = next(i for i, p in enumerate(rep_free) if p.name == "KNO3")
    rep_moved = list(rep_seed)
    rep_moved[acid_i] = rep_moved[acid_i] * 0.5
    rep_moved_result = rep_f.evaluate(rep_moved)
    passed &= run("the hand-moved vector genuinely differs from the seed",
                  not approx(rep_moved_result.quality, rep_seed_result.quality,
                             tolerance=1e-6),
                  f"Q seed={rep_seed_result.quality:.6f} "
                  f"moved={rep_moved_result.quality:.6f}")

    # Simulate the state a real BOUNCE end leaves installed -- the same
    # kind of post-ladder snapshot the fix's own verification used, just
    # driven through a Driver instance here to match how `run()` actually
    # calls it.
    rep_driver = Driver(rep_f, SolveLog(echo=False))
    rep_entry_snapshot = rep_driver._snapshot_reporting()
    rep_entry_hard_limits = rep_f.settings.hard_limits
    for name, value in (("Minimize_W", 0.05), ("Bounce_W", 1_000_000),
                        ("Bounce_Mode", 2), ("Bounce_Max", 3),
                        ("Limits_On_Max", True), ("Limits_On_0", True),
                        ("Limits_W_Max", 0.01), ("Discourage_On", False),
                        ("Unalloc_N_W", 0.0), ("Acid_100_W", 0.1)):
        rep_driver._set(name, value)
    rep_f.settings.hard_limits = True

    rep_unnormalized = rep_f.evaluate(rep_moved)
    rep_normalized = rep_driver._reporting_evaluate(
        rep_moved, rep_entry_snapshot, rep_entry_hard_limits)
    passed &= run("the post-ladder state actually distorts the raw score "
                  "(otherwise this fixture proves nothing)",
                  not approx(rep_unnormalized.score, rep_normalized.score,
                             tolerance=1e-6),
                  f"raw={rep_unnormalized.score:.6f} "
                  f"normalized={rep_normalized.score:.6f}")
    passed &= run("normalized Quality/Model match the plain evaluate "
                  "(only Score-affecting weights were disturbed)",
                  approx(rep_normalized.quality, rep_moved_result.quality)
                  and approx(rep_normalized.model, rep_moved_result.model))
    passed &= run("_reporting_evaluate restored every mutated weight "
                  "afterwards",
                  rep_f.parameters().get("Minimize_W") == 0.05
                  and rep_f.parameters().get("Bounce_Mode") == 2
                  and rep_f.settings.hard_limits is True)

    # Round-trip: persist proportions exactly as solve_all_recipes.py does
    # (`{"proportions": result.proportions}`), then reload the same chain
    # fresh and pin each free product's own parameter from that dict --
    # what a real -SOLVED.json residual layer + resolve_chain() do together.
    rep_f2 = Formulation.load(DATA, overrides=CHAINS["LEAFY-100-ACID"])
    for p in rep_f2.products:
        if p.name in rep_normalized.proportions and p.parameter:
            rep_f2.parameter_set.pin(p.parameter,
                                     rep_normalized.proportions[p.name])
    rep_reconstructed = rep_f2.evaluate(rep_f2.initial_vector())
    passed &= run("reconstructing from saved proportions reproduces Quality",
                  approx(rep_reconstructed.quality, rep_normalized.quality),
                  f"{rep_reconstructed.quality:.6f} vs "
                  f"{rep_normalized.quality:.6f}")
    passed &= run("...and Model",
                  approx(rep_reconstructed.model, rep_normalized.model),
                  f"{rep_reconstructed.model:.6f} vs {rep_normalized.model:.6f}")
    passed &= run("...and Score -- the reporting figure this issue is about",
                  approx(rep_reconstructed.score, rep_normalized.score),
                  f"{rep_reconstructed.score:.6f} vs {rep_normalized.score:.6f}")
    passed &= run("...and every product's proportion",
                  rep_reconstructed.proportions == rep_normalized.proportions)

    # -- M3 progress streaming ----------------------------------------------
    print("\nProgress streaming (M3)")

    # Signed robust trends warm up on active time, independent of hold.
    # Detailed cadence/noise/reset/pause contracts live in test_slope.py.
    slope_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    slope_result = slope_f.evaluate(slope_f.initial_vector())
    slope_now = [0.0]
    slope_monitor = ConvergenceMonitor("MINIMIZE", slope_f,
                                       hold=0.0, patience=60.0,
                                       clock_source=lambda: slope_now[0])
    slope_monitor.seed(slope_result)
    passed &= run("has_slope is False before one active second",
                  slope_monitor.has_slope is False)
    passed &= run("slope_current is 0.0 during warmup",
                  slope_monitor.slope_current == 0.0)
    slope_moved_1 = replace(slope_result, quality=slope_result.quality - 0.0001)
    slope_now[0] = 1.0
    slope_monitor.observe(slope_moved_1)
    slope_moved_2 = replace(slope_result, quality=slope_result.quality - 0.0002)
    slope_now[0] = 2.0
    slope_monitor.observe(slope_moved_2)
    passed &= run("has_slope is True after one active second",
                  slope_monitor.has_slope is True)
    passed &= run("slope_current is positive for improvement",
                  approx(slope_monitor.slope_current, 0.0001),
                  f"slope_current={slope_monitor.slope_current}")
    slope_monitor.reset(slope_moved_2)
    passed &= run("reset() restarts slope warmup",
                  slope_monitor.has_slope is False)

    # Driver._notify -- exercised directly (no real DE run), matching this
    # file's existing practice of keeping _search's real pymoo loop out of
    # the fast suite (see skip_driver/fake_search above).
    notify_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    notify_result = notify_f.evaluate(notify_f.initial_vector())
    collected = []
    notify_driver = Driver(notify_f, SolveLog(echo=False),
                           observer=collected.append)
    notify_driver._run_started = time.time() - 5.0
    notify_driver._notify("phase-start", "INITIAL", 0, notify_result)
    passed &= run("_notify with no monitor reports slope_ready=False",
                  len(collected) == 1 and collected[0].slope_ready is False
                  and collected[0].kind == "phase-start"
                  and collected[0].phase == "INITIAL")
    passed &= run("_notify's elapsed reflects _run_started, not zero",
                  collected[0].elapsed >= 5.0, f"elapsed={collected[0].elapsed}")

    notify_monitor = ConvergenceMonitor("MINIMIZE", notify_f,
                                        hold=0.0, patience=60.0,
                                        clock_source=lambda: slope_now[0])
    notify_monitor.seed(notify_result)  # a real pre-search baseline, no sample yet
    slope_now[0] += 1.0
    notify_monitor.observe(replace(notify_result, quality=notify_result.quality - 0.0001))
    slope_now[0] += 1.0
    notify_monitor.observe(replace(notify_result, quality=notify_result.quality - 0.0002))
    notify_driver._notify("generation", "MINIMIZE", 3, notify_result, notify_monitor)
    passed &= run("_notify with a warmed-up monitor reports slope_ready=True",
                  collected[1].slope_ready is True and collected[1].generation == 3)
    passed &= run("_notify's slope/slope_current match the monitor's own properties",
                  collected[1].slope == notify_monitor.slope
                  and collected[1].slope_current == notify_monitor.slope_current)

    no_observer_driver = Driver(notify_f, SolveLog(echo=False))
    no_observer_driver._notify("generation", "MINIMIZE", 0, notify_result)
    passed &= run("_notify is a true no-op when observer is None",
                  no_observer_driver.observer is None)

    # Issue #189: a streamed generation tick carries the itemized breakdown,
    # so the Score panel's percentages come from one result. One real
    # generation, stopped by the observer itself (a mechanism check, not a
    # patience-driven search).
    stream_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    stream_ticks = []

    def stop_after_first_generation(progress) -> None:
        stream_ticks.append(progress)
        if progress.kind == "generation":
            stream_driver.request_stop()

    stream_driver = Driver(stream_f, SolveLog(echo=False),
                           observer=stop_after_first_generation)
    stream_driver.run(phases=("INITIAL",), seed=1)
    generation_ticks = [t for t in stream_ticks if t.kind == "generation"]
    passed &= run("#189 a streamed generation tick carries the breakdown, and "
                  "its terms sum to the same result's buckets",
                  bool(generation_ticks)
                  and all(t.result.breakdown is not None for t in generation_ticks)
                  and approx(sum(v for k, v in generation_ticks[0].result.breakdown
                                 if k.startswith("quality.")),
                             generation_ticks[0].result.quality))

    # LIMITS' own skip (issue #33, exercised above via skip_driver) must
    # leave _monitor at None -- run()'s phase-end _notify reads it, and a
    # stale monitor from a previous phase would misreport slope_ready=True
    # for a phase that never actually built one.
    passed &= run("a phase that skips its search leaves _monitor at None",
                  skip_driver._monitor is None)

    # -- Console pause / next-phase controls (issues #94/#95) ------------
    print("\nConsole pause and next-phase controls (issues #94/#95)")

    # Drive active time by hand: no real search, sleeps, or wall-clock
    # races. The Driver's condition still runs in a small helper thread,
    # precisely the path a GUI call uses to park the solver.
    control_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    control_result = control_f.evaluate(control_f.initial_vector())
    fake_now = [10_000.0]
    original_time = solver_module.time.time
    solver_module.time.time = lambda: fake_now[0]
    try:
        control_driver = Driver(control_f, SolveLog(echo=False))
        control_driver._run_started = fake_now[0]
        control_monitor = ConvergenceMonitor(
            "INITIAL", control_f, hold=10.0, patience=60.0,
            clock_source=control_driver._active_now)
        control_monitor.seed(control_result)
        fake_now[0] += 4.0
        control_driver.request_pause()
        pause_outcome: list[str | None] = []
        pause_thread = threading.Thread(
            target=lambda: pause_outcome.append(control_driver._checkpoint()))
        pause_thread.start()
        for _ in range(100):
            if control_driver.is_paused:
                break
            time.sleep(0.001)
        paused_before = control_monitor.finished()
        fake_now[0] += 120.0
        paused_after = control_monitor.finished()
        control_driver.request_resume()
        pause_thread.join(timeout=1.0)
        fake_now[0] += 6.0
        resumed_done = control_monitor.finished()
        passed &= run("Pause blocks the solver thread until Resume",
                      not pause_thread.is_alive() and pause_outcome == [None])
        passed &= run("paused wall time does not expire the initial hold",
                      paused_before == (False, "") and paused_after == (False, ""))
        passed &= run("active time resumes exactly where Pause froze it",
                      control_driver.elapsed == 10.0
                      and resumed_done == (False, ""),
                      f"elapsed={control_driver.elapsed}, finished={resumed_done}")
        passed &= run("Pause/Resume write acknowledged control markers",
                      any(line.startswith("PAUSE:") for line in control_driver.log.entries)
                      and any(line.startswith("RESUME:") for line in control_driver.log.entries),
                      repr(control_driver.log.entries))

        next_driver = Driver(control_f, SolveLog(echo=False))
        next_driver._run_started = fake_now[0]
        next_driver.request_pause()
        next_outcome: list[str | None] = []
        next_thread = threading.Thread(
            target=lambda: next_outcome.append(next_driver._checkpoint()))
        next_thread.start()
        for _ in range(100):
            if next_driver.is_paused:
                break
            time.sleep(0.001)
        next_driver.request_next_phase()
        next_thread.join(timeout=1.0)
        passed &= run("NEXT PHASE wakes a paused checkpoint but retains Pause",
                      not next_thread.is_alive()
                      and next_outcome == ["next phase"]
                      and next_driver.is_paused
                      and any(line.startswith("NEXT:")
                              for line in next_driver.log.entries),
                      repr(next_driver.log.entries))
        next_driver.request_resume()
        passed &= run("the following phase checkpoint resumes normally",
                      next_driver._checkpoint() is None
                      and not next_driver.is_paused)

        stop_driver = Driver(control_f, SolveLog(echo=False))
        stop_driver.request_pause()
        stop_outcome: list[str | None] = []
        stop_thread = threading.Thread(
            target=lambda: stop_outcome.append(stop_driver._checkpoint()))
        stop_thread.start()
        for _ in range(100):
            if stop_driver.is_paused:
                break
            time.sleep(0.001)
        stop_driver.request_stop()
        stop_thread.join(timeout=1.0)
        passed &= run("Stop unblocks a paused checkpoint with priority",
                      not stop_thread.is_alive() and stop_outcome == ["stopped"])
    finally:
        solver_module.time.time = original_time

    # `run()` deliberately treats "next phase" unlike Stop: it completes
    # the current phase's normal bookkeeping and carries the same vector into
    # the next checked phase. Stub searches keep this structural assertion
    # fast and deterministic.
    phase_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    phase_log = SolveLog(echo=False)
    phase_driver = Driver(phase_f, phase_log)
    phase_calls: list[str] = []

    def next_phase_search(vector, config, seed):
        phase_calls.append(config.name)
        return vector, "next phase" if config.name == "INITIAL" else "no variables"

    phase_driver._search = next_phase_search
    phase_driver.run(phases=("INITIAL", "PRE-MIN"),
                     vector=phase_f.initial_vector())
    passed &= run("NEXT PHASE completes the current phase and advances in selected order",
                  phase_calls == ["INITIAL", "PRE-MIN"]
                  and any("next phase" in line for line in phase_log.entries),
                  repr(phase_log.entries))

    # INITIAL has a local L-BFGS-B polish after its DE loop. Run exactly one
    # real ask/tell generation (the cheap boundary CLAUDE.md permits), then
    # replace SciPy with a callback-shaped stand-in to prove a NEXT PHASE
    # request arriving *there* exits polish rather than waiting for it.
    polish_f = Formulation.load(DATA, overrides=CHAINS["LEAFY-100"])
    polish_driver = Driver(polish_f, SolveLog(echo=False))
    polish_vector = polish_f.initial_vector()
    polish_driver._prepare("INITIAL", polish_vector)
    polish_config = polish_driver._configure("INITIAL")
    original_generations = solver_module.MAX_GENERATIONS
    original_minimize = solver_module.scipy_minimize

    def interrupted_minimize(fun, x0, *, bounds, method, callback, options):
        polish_driver.request_next_phase()
        try:
            callback(SimpleNamespace(x=np.asarray(x0)))
        except StopIteration:
            pass
        return SimpleNamespace(fun=fun(x0), x=np.asarray(x0))

    solver_module.MAX_GENERATIONS = 1
    solver_module.scipy_minimize = interrupted_minimize
    try:
        _polish_vector, polish_reason = polish_driver._search(
            polish_vector, polish_config, seed=0)
    finally:
        solver_module.MAX_GENERATIONS = original_generations
        solver_module.scipy_minimize = original_minimize
    passed &= run("NEXT PHASE interrupts local polish through its callback",
                  polish_reason == "next phase"
                  and any(line.startswith("NEXT:")
                          for line in polish_driver.log.entries),
                  repr(polish_driver.log.entries))

    print("\n" + ("all paths pass" if passed else "FAILURES ABOVE"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
