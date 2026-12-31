import json

from experiments.cale import pivot_senna as p


def test_joint_and_operands_use_all_cells_and_unseen_stems():
    assert p.spec() == json.loads((p.ROOT / "pivot-senna-inputs.json").read_bytes())
    assert p.TAILS == 720 <= p.FAMILY
    assert len(p.stems()) == 384
    prior = {
        frozenset(x) for w in p.old.stems() for pair in p.variants(w) for x in pair
    }
    current = {frozenset(x) for w in p.stems() for pair in p.variants(w) for x in pair}
    assert len(current) == 1536 and prior.isdisjoint(current)
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        assert len(p.words(i)) == 96
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for x, r in zip(pair, rivals, strict=True):
                assert x[p.position(i)] != r
                if i // 2 % 3 == 2:
                    assert "B" not in x and x[0] != x[-1]

    assert p.PANELS == ((1, 2), (3, 4))
    assert len(p.WRITES) == 73 and p.WRITES[-1] == "35.mlp"
    assert p.WRITES[2] == "1.ple"
    assert p.PLAN["template"] == p.caraway.TEMPLATES[0]
