"""Freeze the exact 664 controls, independent of any outcome on this batch."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_alphabet as a


def test_alphabet_reuses_original_indices_for_every_restored_corner():
    doc = json.loads((a.ROOT / "pivot-alphabet-inputs.json").read_bytes())
    assert doc == {
        "source": lab_plan.digest(a.source.PLAN),
        "plan": lab_plan.digest(a.PLAN),
        "names": lab_plan.digest(a.NAMES),
    }
    assert tuple(a.HEADS) == tuple(a.source.HEADS) == (7, 6)
    assert a.NAMES[0] == "native" and len(set(a.NAMES)) == 112
    assert set(a.NAMES[:16]) <= set(a.source.NAMES)
    assert a.TAILS == 8640 and a.RANK == 25 and a.SHIFT == 79
    assert set(a.CONTROLS) == {"lower", "peer", "shift", "scaled"}
