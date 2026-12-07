"""
Command line entry point.

    python solve_cli.py --recipe SUCCZ-60-ACID
    python solve_cli.py --recipe LEAFY 100 ACID --evaluate-only
    python solve_cli.py --recipe SUCCZ 100 ACID XTRAZ --water Tap
    python solve_cli.py --recipe LEAFY 100 ACID --water-mix Tap=3,RO=1

Override layers chain left to right, on top of data/defaults.json's
baseline (loaded automatically -- no explicit layer needed for it).
"""

from __future__ import annotations

import argparse
import sys

from fertz import Formulation, paths, solve
from fertz.recipes import chain_for_layers

WATER_PARAMETERS = {
    "RO": "P_RO_H2O",
    "Tap": "P_Tap_H2O",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve a fertigation formulation.")
    parser.add_argument("--data-dir", "--data", dest="data_dir", metavar="DIR",
                        help="model data folder; default: FERTZ_DATA_DIR, "
                        "the repo's data/, then a per-user folder")
    parser.add_argument("--recipe", nargs="*", default=["LEAFY", "100"],
                        help="override layers, applied in order")
    water_group = parser.add_mutually_exclusive_group()
    water_group.add_argument("--water", choices=sorted(WATER_PARAMETERS),
                        help="run the batch entirely on this base water")
    water_group.add_argument("--water-mix",
                        help="blend base water as raw relative weights, "
                        "e.g. Tap=3,RO=1 -- normalized "
                        "automatically, so any nonnegative combination "
                        "works (see Formulation._proportions)")
    parser.add_argument("--gallons", type=float)
    parser.add_argument("--ph", type=float)
    parser.add_argument("--seed", type=int, help="fix for reproducible runs")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="score the starting point without searching")
    arguments = parser.parse_args()
    # A --data-dir the user names is seeded when missing or empty, like
    # FERTZ_DATA_DIR and the per-user folder (fertz/paths.py).
    data_dir = (paths.prepare(arguments.data_dir) if arguments.data_dir
                else paths.data_dir())
    print(f"fertz: data folder {data_dir}", file=sys.stderr)

    # chain_for_layers appends the layers' own "-SOLVED" residual if one
    # exists -- required since issue #47, now that the baseline defaults and
    # token layers no longer carry any recipe's real proportions on their
    # own. A bare token
    # tuple silently gets an almost entirely zeroed formulation for any of
    # the saved recipes (this CLI's own --recipe default included).
    chain = chain_for_layers(data_dir, arguments.recipe)

    formulation = Formulation.load(data_dir, overrides=chain)

    if arguments.gallons:
        formulation.settings.gallons = arguments.gallons
    if arguments.ph:
        formulation.settings.pH = arguments.ph

    if arguments.water:
        for label, parameter in WATER_PARAMETERS.items():
            formulation.parameter_set.pin(
                parameter, 1.0 if label == arguments.water else 0.0)
            formulation.parameter_set.pin(
                parameter.replace("P_", "On_"), label == arguments.water)

    if arguments.water_mix:
        weights = {}
        for pair in arguments.water_mix.split(","):
            label, _, value = pair.partition("=")
            weights[label.strip()] = float(value)
        unknown = sorted(set(weights) - set(WATER_PARAMETERS))
        if unknown:
            parser.error(
                f"unknown water(s): {', '.join(unknown)}; choose from "
                f"{', '.join(sorted(WATER_PARAMETERS))}")
        for label, parameter in WATER_PARAMETERS.items():
            weight = weights.get(label, 0.0)
            formulation.parameter_set.pin(parameter, weight)
            formulation.parameter_set.pin(
                parameter.replace("P_", "On_"), weight > 0)

    if arguments.evaluate_only:
        result = formulation.evaluate(formulation.initial_vector())
        log = None
    else:
        result, log = solve(formulation, seed=arguments.seed, echo=True)

    print(f"\n{formulation.parameter_set.describe()}")
    print(f"{formulation.settings.gallons:g} gal at pH "
          f"{formulation.settings.pH:g}\n")
    print(f"quality {result.quality:.6f}   model {result.model:.6f}   "
          f"score {result.score:.6f}   "
          f"products {formulation.count_active(result.doses)}\n")
    if result.activity_warning:
        print(f"WARNING: {result.activity_warning}\n")
    if result.target_pH_warning:
        print(f"WARNING: {result.target_pH_warning}\n")
    if result.proton_balance_warning:
        print(f"WARNING: {result.proton_balance_warning}\n")

    print(f"{'Product':<26}{'Qty':>12}  Unit")
    for product in formulation.products:
        quantity = result.doses.get(product.name, 0.0)
        if quantity:
            print(f"{product.name:<26}{quantity:>12.3f}  {product.unit}")

    print(f"\n{'Nutrient':<10}{'low':>10}{'avg':>10}{'high':>10}")
    for nutrient in formulation.nutrients:
        average = result.ppm.get(nutrient, 0.0)
        if average:
            print(f"{nutrient:<10}{result.ppm_low.get(nutrient, 0.0):>10.4f}"
                  f"{average:>10.4f}"
                  f"{result.ppm_high.get(nutrient, 0.0):>10.4f}")

    if log:
        print()


if __name__ == "__main__":
    main()
