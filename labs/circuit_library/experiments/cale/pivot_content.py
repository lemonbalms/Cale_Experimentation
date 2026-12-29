"""298/299. Separate projected values from other inputs to the late read at −3."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_route as p

SEEDS = (281023, 281033)
PAST = p.PAST + p.panels("span") + p.panels("kind")
GROUPS = ("298", "299")


def plan():
    prior = p.specification("kind")
    return {
        **prior,
        "parent": lab_plan.digest(prior),
        "groups": GROUPS,
        "key": "parts",
        "seeds": SEEDS,
        "samples": p.timing.f.generate(SEEDS, PAST),
        "closed": {"early": p.masks(0), "late_module_input": p.masks(2)},
        "read": "Switch 0 opens both earlier positions during 25-31. At layers 32-39, switch 3 opens -2. Switch 2 selects all input at -3 before projection. Independently replace only the pre-mixing V projection at -3 according to switch 1. The 00 and 11 endpoints must agree with whole-input substitution. Hold the final input fixed during each rerun. At full attention this splits V from K for the final read. Linear attention splits the V section before convolution from other projections, including Q/K and recurrence gates. The final projected query after mixing need not be invariant at a linear layer.",
        "projection": "V=1 means from the trajectory with both newline transfers, V=0 from the first-only trajectory. Keep all native, displacement and rotation controls, and the same four whole-row repair paths at each layer. Always restore a V-only cut and a non-V-only cut on additional local probes at both early backgrounds. Verify exact reassembly and save local final-read norm changes before restoring. For each of the four local probes require some change in at least one full and one linear layer for every item. The split field groups local damage by reader type only.",
        "tests": prior["tests"]
        + " The same generic contrasts now use a for V and b for the other components. Fresh lists, separate family.",
        "claims": prior["claims"]
        + " Do not infer a component is stronger because only one passes. These are intermediate projection outputs, not a learned axis or a deletion of parameters.",
    }


class Study(p.Study):
    simultaneous = True

    def __init__(self):
        super().__init__("kind")
        self.PLAN = plan()
        self.key = "parts"
        self.GROUPS = GROUPS


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
