import json

import numpy as np
import pytest

from experiments.cale import pivot_pairgap_report as r

p = r.p


def test_interleaving_never_pools_repeated_roles_as_independent_lists():
    ids = np.arange(768).reshape(4, 64, 3)
    batch = np.repeat(ids.transpose(2, 0, 1), 9, axis=1)
    bank = np.stack((batch, batch + 1000), axis=2)
    z = r.v.order(bank)
    assert z.shape == (9, 768, 2)
    assert np.array_equal(z[:, :, 0], r.v.order(batch, rank=True))
    assert (z[:, :, 0] == np.arange(768)).all() and (
        z[:, :, 1] == np.arange(768) + 1000
    ).all()


def test_stagewise_terms_and_readout_precision_close_on_each_individual_item():
    rng = np.random.default_rng(826)
    gap = {k: rng.normal(size=(3, 768)) for k in r.ORDER}
    parts = r.component(gap)
    assert parts.shape == (8, 3, 768)
    assert np.allclose(parts.sum(0), gap["high.p2"] - gap["logits"])
    gap["projection"] = gap["high.p2"]
    assert not r.component(gap)[0].any()


def test_recovery_requires_joint_unique_gold_and_counts_a_tied_single():
    z = np.zeros((3, 768, 49, 14))
    z[:] = [2, 0, 0, 40, 32, 2, 0, 0, 1, 0, 0, 0, 0, 0]
    a, b, c, d = [p.ARMS.index(k) for k in p.CUTS]
    z[0, 0, a] = [0, 0, 0, 32, 40, 2, 0, 1, 3, 2, 0, 0, 0, 0]
    z[0, 0, b] = z[0, 0, a]
    z[0, 0, c] = [2, 0, 0, 40, 32, 2, 2, 0, 2, 2, 0, 0, 0, 0]
    z[0, 0, -1] = z[0, 0, c]
    dot = z[:, :, :-1, :][..., [0, 9]].copy()
    dot[0, 0, c, 0] += 0.25
    distances = np.ones((3, 768, 7, 2))
    active = np.zeros((3, 768, 4, 8), dtype=bool)
    active[0, 0, :2, 7] = True
    group = r.groups(z, dot, distances, active)
    q = group["jointOnly"]
    assert q["n"] == q["lists"] == group["eighth"]["n"] == 1
    assert q["precision"][1] == 0.25 and q["wins"]["logits"] == 0
    assert q["ties"]["logits"] == 1 and q["preciseLead"] == 1
    assert q["misses"]["logits"] == 1 and len(q["FP64"]["steps"]) == 8
    z[0, 0, d] = z[0, 0, c]
    assert not r.flags(z)[2]["jointOnly"].any()


def test_sparse_roles_do_not_pass_by_averaging_other_roles():
    mask = np.ones(768, dtype=bool)
    mask[:183] = False
    values = {"x": np.zeros(768), "y": np.ones(768)}

    def verify():
        return r.contrast(values, [("x", "y")], mask, np.ones((2, 768)), True)["x>y"]

    q = verify()
    assert not q["pass"] and q["interval"] is None
    mask[182] = True
    q = verify()
    assert q["pass"] and q["interval"] == [1.0, 1.0]


def test_all_prospective_contrasts_with_sparse_substitution_support():
    z = np.zeros((768, 49, 14))
    z[:] = [2, 0, 0, 40, 32, 2, 0, 0, 1, 0, 0, 0, 0, 0]
    z[:, p.ARMS.index("exit38"), 0] = 1
    dot = z[:, :-1, :][..., [0, 9]].copy()
    active = np.zeros((768, 4, 8), dtype=bool)
    q = r.analyze(z, dot, active, np.ones((4, 768)))
    assert q["original"]["pass"]
    for fmt in r.FORMATS:
        tests = q["tests"][fmt]
        assert len(tests) == 17
        assert tests["mix38>exit38"]["pass"] and not tests["exit38>mix38"]["pass"]
        assert not tests["term>sumScore"]["eligible"]


def test_independent_recount_of_joint_rescues():
    doc = p.ROOT / "pivot-pairgap.json"
    if not doc.exists():
        pytest.skip("requires six private measurements")
    report = json.loads(doc.read_bytes())
    for i, key in enumerate(("replay", "new")):
        expected = report[key]["summary"]["Korean"]["jointOnly"]
        total = exact = 0
        diffs = []
        for job in range(3):
            raw = json.loads((p.ROOT / f"pivot-826/chain-{i}-{job}.json").read_bytes())
            for (lang, _), row in zip(p.ROWS, raw["rows"], strict=True):
                if lang == "en":
                    continue
                bank = dict(zip(p.ARMS, row["scores"], strict=True))
                for j, (x, a, b, c, d) in enumerate(
                    zip(*(bank[k] for k in ("native", *p.CUTS)), strict=True)
                ):
                    if not (
                        x[0] > x[6]
                        and a[3] == 32
                        and a[5] > a[6]
                        and b[0] <= b[6]
                        and c[0] <= c[6]
                        and d[0] > d[6]
                    ):
                        continue
                    total += 1
                    extra = row["additive"][j]
                    exact += int(extra[0] > extra[6])
                    diffs.append(d[0] - d[9] - extra[0] + extra[9])
        assert total == expected["n"] and (i or total == 6)
        if total:
            assert exact == expected["wins"]["logits"]
            assert np.mean(diffs) == pytest.approx(expected["BF16"]["signed"][1])
