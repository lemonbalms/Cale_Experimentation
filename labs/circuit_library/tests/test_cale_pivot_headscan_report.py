import math
import random
from fractions import Fraction

import pytest

from experiments.cale import pivot_headscan_report as r

p = r.p


def test_ranking_is_per_layer_and_controls_are_disjoint():
    rows = {pair: {"score": -pair[1], "match": [pair[1] + 1, 1, 1]} for pair in p.ALL}
    z = r.select(rows)
    for k, v in z.items():
        assert v["selected"] == [0, 1]
        assert v["matched"] == [2, 3]
        assert len({h for a in v.values() for h in a}) == 6
        assert max(v["random"]) < p.HEADS[int(k)]
    rows[20, 0]["match"] = [float("nan"), 1, 1]
    with pytest.raises(ValueError, match="norm"):
        r.select(rows)


def test_screen_rank_from_26_letter_logits_only():
    ref = p.preflight.read(p.ROOT / "pivot-headscan.json")
    assert r.main() == ref
    sums = {k: [Fraction(0), Fraction(0)] for k in p.ALL}
    count = {k: 0 for k in p.ALL}
    for j in range(3):
        obj = p.preflight.read(p.ROOT / "pivot-273" / f"headscan-{j}.json")
        for (prompt, w, block), rec in zip(obj["order"], obj["scores"], strict=True):

            def swing(row, w=w, rec=rec):
                v = rec["letters"][row * 2 + 1]
                return Fraction(v[ord(w[0]) - 65]) - Fraction(v[ord(w[-1]) - 65])

            for slot, key in enumerate(p.BLOCKS[block]):
                if key is None:
                    continue
                sums[key][prompt] += (
                    swing(10 + 2 * slot) - swing(5) + swing(7) - swing(11 + 2 * slot)
                ) / 12
                count[key] += 1
    assert set(count.values()) == {12}
    order = sorted(sums, key=lambda k: (-min(sums[k]), k))
    assert [(z["layer"], z["head"]) for z in ref["heads"]] == order
    for z in ref["heads"]:
        assert z["score"] == float(min(sums[z["layer"], z["head"]]))
    rng = random.Random(280679)
    for layer, n in p.HEADS.items():
        plan = ref["selection"][str(layer)]
        actual = [h for i, h in order if i == layer][:2]
        assert actual == plan["selected"]
        pool = sorted(set(range(n)) - set(actual))
        values = {z["head"]: z["match"] for z in ref["heads"] if z["layer"] == layer}
        for chosen, control in zip(actual, plan["matched"], strict=True):

            def distance(k, chosen=chosen, values=values):
                return sum(
                    (math.log(max(u, 1e-12)) - math.log(max(v, 1e-12))) ** 2
                    for u, v in zip(values[chosen], values[k], strict=True)
                )

            assert min(pool, key=distance) == control
            pool.remove(control)
        rng.shuffle(pool)
        assert pool[:2] == plan["random"]
