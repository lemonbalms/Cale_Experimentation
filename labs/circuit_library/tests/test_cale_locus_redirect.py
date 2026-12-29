"""Require three distinct targets, preserved originals and two matched controls."""

import numpy as np
import pytest

from experiments.cale import locus_redirect as r


def test_different_wrong_choices_do_not_pass_as_requested_relabeling():
    for j in range(4):
        assert {w[j] for w in r.MAPS} == set("ABCD") - {"ABCD"[j]}
    rows = []
    for x in r.trio_plan.generate(r.SEED)[::4]:
        a, b = x["letters"][:2]
        scores = {}
        for tag in r.TAGS:
            code = tag[:4] if tag.endswith(".write") else "ABCD"
            scores[tag] = {
                k: np.eye(4)[code.index(letter)].tolist()
                for k, letter in zip(
                    r.readmap.CONDITIONS, [a, b, b, a, a, b], strict=True
                )
            }
        rows.append(scores)
    assert r.evaluate(rows)["screen"]
    for item in rows:
        item["BADC.write"] = item["CDAB.write"]
    assert not r.evaluate(rows)["screen"]
    with pytest.raises(ValueError, match="recovery"):
        r.validate(rows[0] | {"DCBA.restore": rows[0]["DCBA.write"]}, rows[0]["clean"])


def test_all_edited_modules_are_distinct_and_restorable():
    torch = pytest.importorskip("torch")
    from experiments.cale import locus_redirect_gpu as g

    rng = torch.Generator().manual_seed(39)
    centers = torch.randn(4, 60, generator=rng, dtype=torch.double)
    delta = torch.stack(
        [centers[j] - centers[i] for i in range(4) for j in range(i + 1, 4)]
    ).repeat(16, 1)
    space = g.gpu.basis(delta, 27)
    z = g.algebra.prototypes(delta)
    with torch.inference_mode():
        orig = torch.nn.Linear(60, 32, bias=False, dtype=torch.bfloat16)
        orig.weight.copy_(torch.randn(32, 60, generator=rng))
        ref = g.algebra.audit(orig.weight, z, space)
        saved = orig.weight.clone()
        edits, hashes = g.construct(orig, z, space, ref["rows"])
        assert len({m.weight.data_ptr() for m in [orig, *edits.values()]}) == 13
        assert len(set(hashes.values())) == 10 and torch.equal(saved, orig.weight)
        assert all(torch.equal(edits[w + ".restore"].weight, saved) for w in r.MAPS)
