"""pH-model validity envelope (issue #78, T46 part B): the target-pH warning
agrees between the scalar and batch paths, and the constants match the sweep
report they cite.
Run: python3 test_envelope.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fertz.paths import data_dir
from fertz import Formulation, chemistry
from fertz.recipes import resolve_chain

ROOT = Path(__file__).parent
DATA = data_dir()
FAILURES: list[str] = []


def check(condition: bool, message: str) -> bool:
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        FAILURES.append(message)
    return condition


def at_target(pH: float):
    formulation = Formulation.load(DATA, overrides=resolve_chain(DATA, "LEAFY-100"))
    vector = formulation.initial_vector()
    formulation.parameter_set.pin("pH", pH)
    formulation._apply_settings_from_parameters()
    return formulation, vector


def main() -> int:
    formulation, vector = at_target(6.0)
    check(formulation.evaluate(vector).target_pH_warning is None,
          "pH 6.0 is inside the envelope: no warning")
    for edge in (chemistry.ENVELOPE_PH_MIN, chemistry.ENVELOPE_PH_MAX):
        check(chemistry.target_pH_warning(edge) is None,
              f"the envelope edge pH {edge:g} is inside")

    formulation, vector = at_target(7.5)
    scalar = formulation.evaluate(vector)
    text = scalar.target_pH_warning
    check(text is not None
          and f"pH {chemistry.ENVELOPE_PH_MIN:g}-{chemistry.ENVELOPE_PH_MAX:g}" in text
          and "7.5" in text and "ph-model-envelope" in text,
          f"pH 7.5 warns and names the range and the document: {text}")
    check(chemistry.target_pH_warning(4.5) is not None, "pH 4.5 (below the range) warns")

    batch = formulation.evaluate_batch([vector, vector])
    check(not batch.target_pH_in_range.any()
          and batch.row(1).target_pH_warning == text,
          "batch row and scalar agree on the warning at pH 7.5")
    formulation, vector = at_target(6.0)
    batch = formulation.evaluate_batch([vector, vector])
    check(batch.target_pH_in_range.all() and batch.row(0).target_pH_warning is None,
          "batch and scalar agree at pH 6.0")

    report = json.loads((ROOT / "tests/fixtures/ph-envelope-sweep-2026-11.json").read_text())
    check(report["claimed_pH_range"] == [chemistry.ENVELOPE_PH_MIN, chemistry.ENVELOPE_PH_MAX]
          and report["claimed_temp_F_range"] == [chemistry.ENVELOPE_TEMP_F_MIN,
                                                 chemistry.ENVELOPE_TEMP_F_MAX],
          "ENVELOPE_* constants equal the sweep report's claimed ranges")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
