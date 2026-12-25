"""Issue #226: concentrate factor and dilution top-up. No solve: the saved
recipes' fixed vectors only. Run: `.venv/bin/python test_concentrate.py`."""
from __future__ import annotations

import json
import math

from fertz import concentrate
from fertz.model import Formulation
from fertz.paths import data_dir
from fertz.recipes import chains

CHAINS = chains(data_dir())


def evaluate(recipe: str):
    formulation = Formulation.load(data_dir(), overrides=CHAINS[recipe])
    return formulation, formulation.evaluate(formulation.initial_vector(),
                                             breakdown=True)


def close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-15)


def test_identity_at_one() -> None:
    """Strength 1 reproduces production's proton total, ionic
    strength, central dose and stage pHs."""
    for recipe in ("LEAFY-100", "SUCCZ-60"):
        formulation, result = evaluate(recipe)
        replay = concentrate.prepare(formulation, result)
        block, factors = concentrate.sized_state(replay, 1.0)
        run = block.band_run()
        assert close(run.proton_total, result.proton_total, 1e-9)
        assert close(run.ionic_strength, result.ionic_strength, 1e-9)
        raw = concentrate._raw_doses(replay, block)
        for name, info in result.acid_dose_band.items():
            assert close(raw[name], info["central"], 1e-9)
            assert close(factors[name], 1.0, 1e-9)
        # The generic path (not the strength-1 shortcut) matches the report.
        generic = concentrate.proton_band.compute(
            concentrate.band_inputs(replay, block))
        for ours, theirs in zip(generic.acid_dose_stages,
                                result.proton_band_report.acid_dose_stages):
            for key in ("predicted_pH_fresh", "predicted_pH",
                        "predicted_pH_air"):
                assert abs(ours[key] - theirs[key]) < 1e-6


def test_factor_two_acid() -> None:
    """LEAFY-100's strength-2 acid is #226's 2.045 mL (0.5 %), less than
    2 x the 1x dose because the water does not scale."""
    formulation, result = evaluate("LEAFY-100")
    replay = concentrate.prepare(formulation, result)
    block, _ = concentrate.sized_state(replay, 2.0)
    dose = next(iter(concentrate._raw_doses(replay, block).values()))
    assert abs(dose - 2.045) / 2.045 < 0.005, dose
    one = result.acid_dose_band["H2SO4 (60.3%)"]["central"]
    assert dose < 2 * one - 0.5


def test_report_and_topup() -> None:
    """LEAFY-33 from k = 2 within 2 % of 0.02554 mL/qt; schema is
    strict JSON; the EDTA rule compares with 1x; s > k pairs are absent."""
    formulation, result = evaluate("LEAFY-100")
    report = concentrate.concentrate_report(
        formulation, result, (1, 2, 3),
        [{"label": "100", "strength": 1.0}, {"label": "33", "strength": 1 / 3}])
    json.dumps(report, allow_nan=False)
    assert report["schema"] == 1 and report["base_quarts"] == 20.0
    assert report["provisional"] is True and "RO H2O" in report["basis"]
    name = report["acid"][0]
    by = {t["label"]: t for t in report["strengths"]}
    top = by["33"]["by_factor"]["2"]["topup_per_qt"][name]["central"]
    assert abs(top - 0.02554) / 0.02554 < 0.02, top
    assert by["100"]["by_factor"]["1"]["topup_per_qt"][name]["central"] == 0.0
    assert by["100"]["by_factor"]["2"]["topup_per_qt"][name]["central"] > 0
    for state in report["factors"]:
        edta = state["edta"]
        assert edta["ok"] and not edta["failing"]
        assert set(edta["baseline"]) == set(edta["chelated"])
        # Rested pH lands on the recipe's target.
        assert abs(state["concentrate_pH"]["predicted_pH"] - 6.0) < 1e-3
    # Stage amounts: the strength-2 stages are the state's own.
    two = report["factors"][1]["stages"]
    assert two[0]["label"].startswith("Initial") and two[1]["label"].startswith("Expected")
    assert close(two[1]["cumulative"][name], 2.0449, 5e-4)


def test_edta_rule_flags_a_drop() -> None:
    """A concentrate at 2 x the 1x acid (pH 3.5) loses Mn: the rule fails it."""
    formulation, result = evaluate("LEAFY-100")
    replay = concentrate.prepare(formulation, result)
    baseline = concentrate.chelation.analyze(
        result, formulation.products).at_feed_ph.chelated
    check = concentrate.edta_check(formulation, result, replay, 2.0, 3.5,
                                   0.0222, baseline)
    assert check["failing"] == ["Mn"] and not check["ok"]


def test_settings_by_token() -> None:
    """Targets follow the chain's tokens; the data file and the built-in
    default agree; a malformed entry is refused."""
    for recipe, labels in (("LEAFY-100", ["100", "33"]),
                           ("LEAFY-100-HYDRO", ["100", "33"]),
                           ("SUCCZ-60-ACID", ["60", "30"])):
        formulation, _ = evaluate(recipe)
        factors, targets = concentrate.settings(formulation)
        assert factors == (1, 2, 3)
        assert [t["label"] for t in targets] == labels, recipe
    assert targets[1]["strength"] == 0.5
    formulation, _ = evaluate("LEAFY-100")
    assert dict(formulation.concentrate_settings["targets"]
                ) == concentrate.DEFAULT_TARGETS
    formulation.concentrate_settings = None  # a tree without the file
    assert concentrate.settings(formulation)[1][1]["strength"] == 1 / 3
    formulation.concentrate_settings = {"factors": [1, 1]}
    try:
        concentrate.settings(formulation)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate factors accepted")
    formulation.concentrate_settings = {"factors": [2, 1, 3]}
    try:
        concentrate.settings(formulation)
    except ValueError:
        pass
    else:
        raise AssertionError("a first factor other than 1 accepted")
    formulation.concentrate_settings = {"targets": {"100": [
        {"label": "x", "strength": 2}]}}
    try:
        concentrate.settings(formulation)
    except ValueError:
        pass
    else:
        raise AssertionError("strength > 1 accepted")


def test_batch_log_concentrate_and_dilution() -> None:
    """A concentrate batch at its own central dose reads the target pH,
    and so does the diluted feed at carried + central top-up."""
    try:
        import report_batch_log as tool
    except ModuleNotFoundError as exc:  # not in the public repo
        if exc.name != "report_batch_log":
            raise
        print("  skipped: report_batch_log.py is not in this repository")
        return
    formulation, result = evaluate("SUCCZ-60")
    report = concentrate.concentrate_report(
        formulation, result, (1, 2),
        [{"label": "30", "strength": 0.5}])
    acid = report["acid"][0]
    central_k2 = report["factors"][1]["acid_dose_band"][acid]["central"]
    topup = report["strengths"][0]["by_factor"]["2"]["topup_per_qt"][acid]
    gallons, end_qt = 6.0, 12.0
    batch = {"date": "2026-12-17", "recipe": "SUCCZ-60", "gallons": gallons,
             "target_pH": 6.0, "acid": acid, "concentrate_factor": 2,
             "additions": [{"cumulative_ml": central_k2, "strip_pH": 6.0}],
             "dilution": {"target": "30", "strength": 0.5, "end_qt": end_qt,
                          "additions": [{"cumulative_ml": topup["central"] * end_qt,
                                         "strip_pH": 6.0}]}}
    tool.validate({"batches": [batch]})
    out = tool.evaluate_batch(batch)
    first = out["rows"][0]
    assert abs(first["predicted_pH"] - 6.0) < 1e-4, first
    assert out["position"] == "inside the RSS band"
    [feed_row] = out["feed"]["rows"]
    assert abs(feed_row["predicted_pH"] - 6.0) < 5e-3, feed_row
    assert out["feed"]["carried_basis"] == "logged final concentrate dose"
    text = tool.render([batch])
    assert "Concentrate x2" in text and "### Feed: target 30" in text
    # The 1x path is unchanged by the new fields.
    plain = {**batch, "concentrate_factor": 1}
    del plain["dilution"]
    assert tool.evaluate_batch(plain)["feed"] is None
    for broken in ({**batch, "concentrate_factor": 0.5},
                   {**batch, "dilution": {**batch["dilution"], "strength": 3}},
                   {**batch, "dilution": {"target": "30", "strength": 0.5}}):
        try:
            tool.validate({"batches": [broken]})
        except ValueError:
            continue
        raise AssertionError(broken)


def test_supplementary_water_refused() -> None:
    """A dosed supplementary water gets no concentrate block."""
    formulation, result = evaluate("LEAFY-100")
    water = next(p for p in formulation.products if p.is_supplemental_water)
    result.proportions[water.name] = 0.1
    formulation.is_enabled = lambda product, parameters: True
    report = concentrate.concentrate_report(formulation, result)
    assert report["schema"] == 1 and "unsupported_reason" in report
    assert "factors" not in report


def main() -> None:
    for test in (test_identity_at_one, test_factor_two_acid,
                 test_report_and_topup, test_edta_rule_flags_a_drop,
                 test_settings_by_token, test_batch_log_concentrate_and_dilution,
                 test_supplementary_water_refused):
        test()
        print(f"{test.__name__}: ok")
    print("issue #226 concentrate report: ok")


if __name__ == "__main__":
    main()
