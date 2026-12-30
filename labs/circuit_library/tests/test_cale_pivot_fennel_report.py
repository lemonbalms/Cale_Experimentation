"""Synthetic checks for bidirectional channel transport and matched controls."""

import numpy as np
from test_cale_pivot_fennel_audit import audit, direct

from experiments.cale import pivot_fennel_report as r

p = r.p


def synthetic(job, panel=0, last=True):
    words = [
        w for pair in p.pairs()[96 * panel + job : 96 * (panel + 1) : 3] for w in pair
    ]

    def score(shift):
        result = []
        for w in words:
            i = ord(w[-1]) - 65
            z = [-3] * 4
            z[i] = 9
            z[i ^ 2] = shift
            first = ord(w[0]) - 33
            result.append(
                [*z, 2, 32 + i, first, 9, 2] if last else [*z, 13, first, 32 + i, 13, 9]
            )
        return result

    base = score(-1)
    start = score(0)
    live = {k: base if k == "ref" else start for k in p.MODES}
    gram = [[1, 0, 0], [0, 1, -1], [0, -1, 1]]
    ref = {"geometry": {e: [[gram, gram], [gram, gram]] for e in p.EDGES}}
    block = {e: {k: start for k in ("ref", e + ".plus", e + ".minus")} for e in p.EDGES}

    def part(old, new, j):
        return {
            "scores": [old] if j else [new, old, old],
            "grams": [np.ones((3, 3)).tolist() if j else gram] * 2,
        }

    arms = [
        dict(
            ref=part(base, start, j),
            **{
                e: {
                    "insert": part(start, base, j),
                    "block": part(base, start, j),
                    "erase": part(start, start, j),
                }
                for e in p.EDGES
            },
        )
        for j in range(3)
    ]
    return {"live": live, "start": block, "sizes": {str(n): arms for n in p.SIZES}}, ref


def scenario():
    rows, earlier = zip(*(synthetic(j, 2) for j in range(3)), strict=True)
    return rows, earlier, {str(n): [1.0, 1.0] for n in p.SIZES}


def test_all_predeclared_contrasts_and_endpoints():
    rows, earlier, ratios = scenario()
    words = p.pairs()[192:288]
    for j, row in enumerate(rows):
        r.inspect(row, np.array([ord(w[0]) - 33 for pair in words[j::3] for w in pair]))
    values, fr = r.collect(rows, earlier, ratios, 9)
    test = r.old.test_effects(values, fr["gates"], np.ones((3, 96)))
    assert audit(values, fr["gates"], test) * 16 == p.TAILS
    assert r.passing(test["verdict"]) == list(p.SIZES)
    assert r.passing(test["verdict"], "R1") == []
    items, gates = direct(
        [{"rows": [v] * 16} for v in rows],
        [{"rows": [z] * 18} for z in earlier],
        9,
        fr,
        ratios,
    )
    assert audit(items, gates, test) * 16 == p.TAILS
    for k, n in zip(
        ("U1_1_peerBlock.D.gap", "U1_2_halfInsert.D.partner", "U1_4_delete.D.gap"),
        (1, 2, 4),
        strict=True,
    ):
        test["verdict"][k] = 0
        assert n not in r.passing(test["verdict"])


def test_bad_matching_and_peer_norm_have_distinct_gates():
    rows, earlier, ratios = scenario()
    rows[1]["sizes"]["1"][0]["U1"]["insert"]["grams"][0] = np.diag([1, 2, 1]).tolist()
    ratios["8"] = [1.0, 1.06]
    _, fr = r.collect(rows, earlier, ratios, 9)
    gates = fr["gates"]
    assert not gates["U1_1_insert"] and not gates["U1_1_halfInsert"]
    assert gates["U1_1_peerInsert"] and gates["U1_1_delete"]
    assert not gates["U1_8_peerNatural"] and gates["U1_8_natural"]


def test_common_response_is_not_channel_mediation():
    z = r.compare(2, 7, 5, 6, 1, 6)
    assert z == {"insert": 3, "block": 1, "natural": 1, "delete": 0}
