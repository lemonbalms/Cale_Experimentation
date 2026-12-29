"""Check all 1,728 ordered compositions and distinguish exact from functional undo."""

from itertools import permutations

from experiments.cale import lab_plan
from experiments.cale import locus_plan as p


def test_every_permutation_and_its_reverse_are_accounted_for():
    words = ["".join(x) for x in permutations("ABCD")]
    data = p.preflight.read(p.ROOT / "locus-permutation.json")
    assert (
        lab_plan.digest(data)
        == "128e41447633e0b6a542566bb822404940b8c40bfe99bc929f63e203c12964ec"
    )
    assert data["eligible"] and set(data["sites"]) == {"27", "31", "35"}
    ref = p.previous()
    for site, obj in data["sites"].items():
        c, r = obj["check"], obj["rows"]
        assert c["eligible"] and list(r) == words
        assert r["ABCD"]["edited"] == ref["basis"][site]["weight"]
        assert len({v["edited"] for v in r.values()}) == 24
        assert all(len(bytes.fromhex(v["edited"])) == 32 for v in r.values())
        for name, entry in r.items():
            assert list(entry["composition"]) == words
            undo = "".join("ABCD"[name.index(x)] for x in "ABCD")
            assert entry["inverse_error"] == entry["composition"][undo]
            assert len(entry["controls"]) == (0 if name == "ABCD" else 2)
            assert (entry["frob"] == 0) == (name == "ABCD")
            assert 0 <= entry["inverse_changed"] <= 512 * 2048
        assert (
            c["exact_inverse_nonidentity"]
            == sum(r[w]["inverse_changed"] == 0 for w in words[1:])
            == 0
        )
        assert c["action"] == max(v["fp64"] for v in r.values()) < 1e-10
        assert c["group"] < 1e-10
        assert c["direct"] == max(v["bf16"] for v in r.values()) < 0.02
        assert (
            c["composed"]
            == max(max(v["composition"].values()) for v in r.values())
            < 0.02
        )
        assert c["inverse"] == max(v["inverse_error"] for v in r.values()) < 0.02
        assert (
            c["control_error"]
            == max(q[1] for v in r.values() for q in v["controls"])
            < 0.02
        )
        assert (
            c["ratio_error"]
            == max(abs(q[0] - 1) for v in r.values() for q in v["controls"])
            < 0.02
        )
