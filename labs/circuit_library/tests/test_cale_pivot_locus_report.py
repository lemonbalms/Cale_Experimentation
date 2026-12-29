import json

import numpy as np
import pytest

from experiments.cale import pivot_locus_report as s

p = s.p


@pytest.fixture(scope="module")
def raw():
    return s.r.read(p.ROOT, study=p, key="locus", width=4)


def test_audit_never_relaxes_324_limits():
    # Use exact thresholds and reject out-of-range leakage.
    m = np.array(
        [
            [1, 1, 0.03, 2, 1],
            [1, 1, 0.029, 2, 1],
            [0.001, 0.003, 0.002, 1, 0],
            [1, 1.04, 0, 2, 0],
        ]
    )
    assert s.control(m).tolist() == [False, True, True, False]
    with pytest.raises(ValueError, match="invalid control"):
        s.control(np.full_like(m, float("nan")))


def test_measurement_and_two_directions(raw):
    rows, hashes, weights, fit, _ = raw
    saved = json.loads((p.ROOT / "pivot-locus.json").read_text())
    assert (
        hashes == saved["hashes"] and fit == saved["fit"] and weights == saved["layers"]
    )
    assert saved["replicated"]["native"] and not saved["replicated"]["all"]
    for i, group in enumerate(p.samples()[1:]):
        items = rows[i * 96 : i * 96 + 96]
        panel = saved["cohorts"][p.GROUPS[i]]
        audit = s.geometry(items)
        assert audit == panel["geometry"]
        assert all(
            w["bad"] == 0
            for arms in audit.values()
            for pair in arms.values()
            for w in pair
        )
        assert audit["control"]["all"][1]["bad_initial"] == [12, 15][i]
        x = s.r.decode(group, [t["scores"] for t in items])
        assert panel["scores"] == s.r.summarized(x, s.ARMS)
        assert panel["paired"] == s.r.joint(x, s.ARMS, p.SITES)
        terms = s.terms(x)
        assert len(terms) == 140
        for k, (v, _) in terms.items():
            assert panel["tests"][k]["mean"] == round(float(v.mean()), 9)
        assert x["donor"][:, p.I["all"], :, 1].sum() == [45, 51][i]
        assert not x["donor"][:, p.I["focus"], :, 1].any()
        assert panel["tests"]["all.1.donor.matched.wins"]["panels"][0] == 0
        assert not panel["tests"]["all.1.donor.matched.wins"]["pass"]
        assert panel["verdict"] == s.verdict(panel["gate"], audit, panel["tests"])
        tests = {k: {"pass": True} for k in terms}
        assert all(s.verdict(panel["gate"], audit, tests).values())
        audit["control"]["all"][1]["bad"] = 1
        assert not s.verdict(panel["gate"], audit, tests)["all"]


def test_corrupt_control_dose_rejected(raw):
    rows = raw[0][:96]
    item = json.loads(json.dumps(rows[0]))
    for z in (2, 3):
        item["reads"][0][z][0][0][0][0] += 2
    with pytest.raises(ValueError, match="wrong control target"):
        s.geometry([item, *rows[1:]])
