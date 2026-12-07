"""Issue #136 source contract and resolved-control regression checks."""
from __future__ import annotations

import math
import numpy as np

from fertz.paths import data_dir
from fertz.contracts import validate_base_variable_contract
from fertz.model import Formulation
from fertz.recipes import SAVED_RECIPES, resolve_chain
from fertz.store import load_spec, load_defaults


def main() -> None:
    spec = load_spec(data_dir())
    defaults, _ = load_defaults(data_dir())
    validate_base_variable_contract(spec, defaults)
    assert len(spec["ratio_blocks"]) == 23  # + Si ideal block (issue #179)
    assert all(isinstance(b.get("numerator"), list)
               for b in spec["ratio_blocks"] if b["kind"] == "ratio")

    gypsum = {}
    for recipe in SAVED_RECIPES:
        formulation = Formulation.load(data_dir(), overrides=resolve_chain(data_dir(), recipe))
        parameters = formulation.parameters()
        product = formulation.by_name["CaSO4.2H2O"]
        gypsum[recipe] = formulation.push_value(product, parameters)
        vector = [parameters.get(p.parameter, 0.0) for p in formulation.free_products()]
        scalar = formulation.evaluate(vector)
        batch = formulation.evaluate_batch(np.asarray([vector]))
        assert math.isclose(scalar.quality, float(batch.quality[0]), rel_tol=1e-12)
        assert math.isclose(scalar.shapers_internal, float(batch.shapers_internal[0]), rel_tol=1e-12)
    assert gypsum == {name: 0.01 for name in SAVED_RECIPES}  # issue #193
    print("issue #136 contracts and scalar/batch controls: ok")


if __name__ == "__main__":
    main()
