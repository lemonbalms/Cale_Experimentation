import numpy as np

from experiments.cale import pivot_beacon_report as r


def test_first_answer_orientation_is_bound_to_the_stem_and_not_endpoint():
    p = r.p
    first, last = {}, {}
    for k in p.ARMS:
        on = k.startswith("erase.")
        a = np.ones((96, 2), bool)
        z = np.zeros((96, 2), bool)
        first[k] = {
            "C": a,
            "T": z,
            "bd": np.tile([[1.0, 1.0], [-1.0, -1.0]], (48, 1)) * (0 if on else 3),
        }
        last[k] = {
            "C": a,
            "T": z,
            "bd": np.tile([4.0, -4.0], (96, 1)) * (0 if on else 1),
        }
    pair = first, last
    for j in (0, 1):
        assert (r.effects(pair, j, "JE", "erase")["clean_first"] == 3).all()
        assert (r.effects(pair, j, "BD", "erase")["clean_last"] == 4).all()
        assert not r.effects(pair, j, "BD", "erase")["response"].any()
    source = {"controlled": {"7": True}}
    doses = {k: {"usable": True} for k in p.TARGETS}
    cell = r.evaluate(pair, 0, source, "JE", True, doses)
    assert cell["results"]["erase"]["passed"]["clean_first"]
    assert not cell["results"]["erase"]["score"]


def test_mismatched_rotation_cannot_support_a_weight_claim():
    gram = np.array([[2, 0, 0], [0, 2, -2], [0, -2, 2]])
    stats = {
        "projection": 1.0,
        "norm": 3.0,
        "gram": {"erase": gram, "invert": gram * 4},
        "after": {
            "swap": -1.0,
            "erase": 0.0,
            "invert": -1.0,
            **{k + s: 1.0 for k in r.p.TARGETS for s in ("_plus", "_minus")},
        },
    }
    assert all(v["usable"] for v in r.geometry(stats).values())
    stats["gram"]["erase"] = np.eye(3) * 4
    assert not r.geometry(stats)["erase"]["usable"]
