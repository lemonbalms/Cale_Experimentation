"""Exercise designs and numerical failure conditions independently of Qwen."""

import itertools

import numpy as np

from experiments.cale import hinge_data as d

p = d.p


def test_prompt_contract_balance_and_fixed_peers():
    seen = set()
    for seed in p.SEEDS:
        rows = p.generate(seed)
        frozen = p.inputs()[str(seed)]
        assert p.contract(seed, rows, frozen["inputs"]) == frozen
        assert frozen["inputs"]["lengths"] == [94]
        p.region_audit.include(seen, rows)
        for start in (0, 24):
            design = set()
            for k in range(start, start + 24):
                group = rows[16 * k : 16 * k + 16]
                a, b, c, other, flip = (group[r] for r in p.ROWS)
                design.add(
                    (a["cue"], a["letters"][:2], a["letters"][2] < a["letters"][3])
                )
                assert a["prompt_gold"] == c["prompt_gold"] == flip["prompt_gold"]
                assert a["prompt_gold"] != b["prompt_gold"] == other["prompt_gold"]
                assert a["options"] == b["options"] == c["options"]
                assert a["options"][0] == other["options"][1]
                assert a["letters"][2:] == c["letters"][2:][::-1]
                peers = p.layout(k, 0, "split")[1:]
                assert len(set(peers)) == 7
                assert all(rows[i]["cue"] != a["cue"] for i in peers)
                for r in p.ROWS:
                    assert p.layout(k, r, "solo") == [16 * k + r]
                    assert (
                        p.layout(k, r, "split")
                        == p.layout(k, r, "batch")
                        == [16 * k + r, *peers]
                    )
            assert design == set(
                itertools.product(
                    (0, 1), ("AB", "AC", "AD", "BC", "BD", "CD"), (True, False)
                )
            )


def test_ties_and_a_failed_stratum_are_not_native_passes():
    y = np.zeros((96, 16), int)
    z = {str(k): np.tile([1.0, 0.0, 0.0, 0.0], (96, 1)) for k in p.ROWS}
    assert d.grade(y, z)["passed"]
    z["5"][:24, 1] = 1
    result = d.grade(y, z)
    assert result["count"]["5"] == 72 and not result["passed"]
    assert result["tests"]["5.choice"]["panels"][0] == -1
