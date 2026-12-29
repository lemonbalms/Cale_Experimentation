import json

import numpy as np
import pytest

from experiments.cale import pivot_axis_report as r


@pytest.fixture(scope="module")
def raw():
    return r.read(r.p.ROOT)


def test_unblinding_counts_and_control_failures(raw):
    rows, hashes, weights, fit, _ = raw
    saved = json.loads((r.p.ROOT / "pivot-axis.json").read_text())
    assert (
        saved["hashes"] == hashes and saved["fit"] == fit and weights == saved["layers"]
    )
    assert saved["family"] == 512 and not saved["replicated"]["preset"]
    for i, group in enumerate(r.p.samples()[1:]):
        items = rows[i * 96 : i * 96 + 96]
        record = saved["cohorts"][r.p.GROUPS[i]]
        x = r.decode(group, [t["scores"] for t in items])
        stats, audit = r.geometry(items)
        assert audit == record["controls"] and audit["preset"][1]["bad"] == 10 + 2 * i
        assert record["scores"] == r.summarized(x) and record["paired"] == r.joint(x)
        assert (stats[:, 2, :, 1, 0] > 0).all()
        assert x["own"][:, r.p.I["erase"], :, 1].sum() == 192
        assert not x["donor"][:, r.p.I["minus"], :, 1].any()
        terms = r.terms(x, stats)
        assert 2 * len(terms) == 288 and r.p.FAMILY < 288 <= r.FAMILY
        for k, (v, threshold) in terms.items():
            target = record["tests"][k]
            assert (
                target["mean"] == round(float(v.mean()), 9)
                and target["threshold"] == threshold
            )
        assert record["verdict"] == r.verdict(record["gate"], audit, record["tests"])


def test_reject_forged_length_or_label(raw):
    rows = raw[0][:96]
    t = rows[0]
    with pytest.raises(ValueError, match="batch size"):
        r.validate(t["scores"])
    wrong = json.loads(json.dumps(t))
    wrong["reads"][0][2][1][0][0][0] += 1
    with pytest.raises(ValueError, match="audit dimensions"):
        r.geometry([wrong, *rows[1:]])
    first = t["scores"]["top"][1][0]
    bad = {k: np.copy(v) for k, v in t["scores"].items()}
    bad["letters"][1][first - 32] = -1000
    with pytest.raises(ValueError, match="score mismatch"):
        r.decode(r.p.samples()[1][:1], [bad])
