"""One failed wording and a known signed response in both crossed directions."""

import numpy as np

from experiments.cale import pivot_peach_report as r

p = r.p


def fixture(monkeypatch):
    gram = np.tile([[1.0, 0, 0], [0, 1.0, -1], [0, -1.0, 1]], (96, 2, 1, 1))

    def extract(_, i, g, mat, source):
        context = i % 2
        donor = 1 - context if source == "cross" else context
        values = np.zeros((96, 2, 2))
        values[:, :, 1] = (1 + donor) * np.array([-1.0, 1.0])
        if source == "opposite":
            values = values[:, ::-1]
        step = values[:, :, 1]
        z = np.zeros((96, 2, 9, 2))
        for mask in range(8):
            z[:, :, mask, 1] = (
                4 * step + (mask & 1) * step - ((mask >> 1) & 1) * (1 + context) * step
            )
        null = np.zeros_like(z)
        bad = i == 31 and g == "c116" and source == "own" and mat == "raw"
        return {
            "values": values,
            "prediction": 4 * step,
            "gram": gram,
            "rows": z,
            "precise": z,
            "plus": z if bad else null,
            "minus": null,
        }

    monkeypatch.setattr(r.data, "load", lambda _: (None, {}))
    monkeypatch.setattr(r.data, "extract", extract)
    monkeypatch.setattr(
        r.data.prior,
        "context",
        lambda *a, **kw: (None, {"baseline": {"eligible": True}}),
    )
    return r.main()


def test_both_contexts_and_both_recipients(monkeypatch):
    d = fixture(monkeypatch)
    assert d["count"] == 139776 and len(d["panels"]) == 512
    assert d["counts"]["C.c129.raw.last.own"]["neg"]["gate"] == 8
    assert d["counts"]["B.c116.raw.last.own"]["pos"]["gate"] == 7
    assert d["counts"]["D.c116.original.last.own"]["neg"]["gate"] == 8
    assert d["counts"]["C.c129.raw.cue.context_last"]["neg"]["gate"] == 8
    assert "C.c129.raw.last.foreign" not in d["counts"]

    def mean(k):
        return d["panels"]["AC1.C.c129.raw." + k]["intervals"]["gate"][0]

    assert mean("last.own") == -4 and mean("last.cross") == -2
    assert mean("first.cross") == -2 and mean("first.own") == -1
    assert mean("cue.natural") == -3 and mean("cue.interaction") == -1
    assert mean("cue.scalar_last") == -2 and mean("cue.scalar_first") == -1
    assert mean("first.own_minus_opposite") == -2
    assert d["calibration"]["AC1.C.c129.raw.last.own"]["opposing"] == 384
