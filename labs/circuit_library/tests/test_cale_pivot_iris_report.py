import numpy as np

from experiments.cale import pivot_iris_report as r


def test_pass_requires_input_specific_transfer_and_recovery():
    p = r.p
    src = {"verdict": {"core": {"forward": True}}}
    first, last = {}, {}
    for k in p.ARMS:
        on = k in ("core.1", "core.3", "core.5", "core.7")
        first[k] = {
            "T": np.zeros((96, 2), bool),
            "C": np.ones((96, 2), bool),
            "diff": np.ones((96, 2)),
        }
        last[k] = {
            "T": np.full((96, 2), on),
            "C": np.full((96, 2), not on),
            "diff": np.full((96, 2), -1 if on else 1),
        }

    def run():
        return r.evaluate((first, last), 0, src)

    assert run()["contribution"] == {"1": True, "2": False, "4": False}
    last["core.6"]["C"][:] = False
    assert not run()["contribution"]["1"]
    last["core.plus.7"] = last["core.7"]
    assert not run()["controlled"]["7"]
    src["verdict"]["core"]["forward"] = False
    assert not any(run()["controlled"].values())
