import numpy as np

from experiments.cale import pivot_tandem_report as r


def test_discrete_superadditivity_need_not_imply_superadditive_logits():
    a = np.ones((96, 2))
    cell = {"verdict": {"5": {"pass": True}}}
    last = {
        k: {"T": np.full(a.shape, k == "5"), "diff": a * v}
        for k, v in [(r.p.NATIVE, 1), ("1", 0), ("4", 0), ("5", -1)]
    }
    first = {k: {"diff": a} for k in last}
    out = r.pair_effect(first, last, 1, cell)
    assert out["pass"] and out["lower"] == 1 and out["logit_interaction"] == 0
    last["1"]["T"][:24] = True
    assert not r.pair_effect(first, last, 1, cell)["pass"]
    last["1"]["T"][:24] = False
    cell["verdict"]["5"]["pass"] = False
    assert not r.pair_effect(first, last, 1, cell)["pass"]
