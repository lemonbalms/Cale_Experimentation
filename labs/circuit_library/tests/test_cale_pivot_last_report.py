import numpy as np
import pytest

from experiments.cale import pivot_last_report as r
from experiments.cale import preflight

p = r.p


@pytest.mark.parametrize("key", p.GROUPS)
def test_no_rescue_claim_for_a_cut_that_never_changed_the_read(key):
    spec = p.Study(key)
    raw = [
        {
            "geometry": [[[4, 1, 0]] * 4] * 2,
            "reads": [[i, [1, 1], [2, 1]] for i in spec.steps],
        }
        for _ in range(96)
    ]
    for row in raw[0]["reads"]:
        if spec.steps[row[0]] == 1:
            row[1][1] = 0
    counts = r.audit(raw, spec)
    assert counts[0]["pass"] and not counts[1]["pass"]
    assert counts[1]["affected_before_repair"] == [96, 95, 96]
    raw[0]["reads"].pop()
    with pytest.raises(ValueError, match="coverage"):
        r.audit(raw, spec)


@pytest.mark.parametrize("key", p.GROUPS)
def test_saved_shards_and_paired_readouts(key):
    spec = p.Study(key)
    report = preflight.read(p.ROOT / f"pivot-{key}.json")
    assert report == r.main(key)
    raw = [
        preflight.read(p.ROOT / f"pivot-{spec.GROUPS[0]}" / f"{key}-{j}.json")
        for j in range(3)
    ]
    for i, words in enumerate(spec.panels()):
        panel = report["cohorts"][spec.GROUPS[i]]
        for j, label in enumerate("AB"):
            for t in range(2):
                win = np.zeros((32, 96), int)
                gap = np.zeros((32, 96))
                for n, w in enumerate(words):
                    shard = raw[n % 3]
                    z = 64 * i + 32 * j + n // 3
                    rec = shard["scores"][z]
                    assert shard["words"][z] == w
                    # Clean is scored against the instruction, undo against its opposite.
                    # Match the same output fields before choosing a scoring direction.
                    for a, b in spec.REPLAYS:
                        u, v = 2 * spec.I[a] + t, 2 * spec.I[b] + t
                        for name in ("letters", "top", "values"):
                            assert rec[name][u] == rec[name][v], (w, a, b, name)
                    for k in range(32):
                        u = 2 * k + t
                        goal = ord(w[3 * (t if k == 0 or k >= 29 else 1 - t)]) - 33
                        x, y = rec["values"][u]
                        first = rec["top"][u][0]
                        win[k, n] = int(first == goal and x > y)
                        gap[k, n] = rec["letters"][u][goal - 32] - (
                            y if first == goal else x
                        )
                assert (win == (gap > 0)).all()
                for k, name in enumerate(p.ARMS):
                    field = "native" if k == 0 or k >= 29 else "other"
                    assert win[k].sum() == panel["scores"][label][name][field][t]
                ref = panel["joint"][label][t]
                controlled = (
                    (win[0] == 1)
                    & (win[8] == 0)
                    & (win[9] == 1)
                    & (win[11:15].sum(0) == 0)
                )
                assert controlled.sum() == ref["controlled"]
                for n, (solo, drop) in enumerate(((20, 19), (18, 21), (17, 22))):
                    joint = (
                        controlled
                        & (win[23] == 1)
                        & (win[solo] == 1)
                        & (win[drop] == 0)
                        & (win[24 + n] == 1)
                    )
                    assert joint.sum() == ref["within_item"][n]
                    for data, metric in ((win, "wins"), (gap, "margin")):
                        for test, diff in (
                            ("solo", data[solo] - data[8]),
                            ("drop", data[23] - data[drop]),
                        ):
                            saved = panel["tests"][f"{label}.{test}.{n}.{t}.{metric}"]
                            assert abs(diff.mean() - saved["mean"]) < 1e-8
                            assert np.allclose(
                                diff.reshape(4, 24).mean(1), saved["panels"]
                            )


@pytest.mark.parametrize("key", p.GROUPS)
def test_transfer_requires_the_directional_gates_in_both_metrics(key):
    x = {
        l: {
            k: {m: np.zeros((96, 2)) for m in ("native", "other", "gap", "target_gap")}
            for k in p.ARMS
        }
        for l in "AB"
    }
    tests = {name: {"pass": True} for name in p.terms(key, x)}
    gates = {l: {"pass": True} for l in "AB"}
    audit = {l: [{"pass": True}, {"pass": True}] for l in "AB"}

    def answer():
        return r.verdict(gates, tests, audit, key)

    assert all(answer().values())
    tests["A.drop.1.1.margin"]["pass"] = False
    d = answer()
    assert d["A.solo.1.1"] and not d["A.drop.1.1"] and not d["A.both.1.1"]
    assert d["B.both.1.1"] and d["A.both.1.0"]
    tests["A.specific.1.wins"]["pass"] = False
    d = answer()
    assert not any(
        d["A." + k + ".1"] for k in ("source", "sender", "middle", "solo.0", "late")
    )
    assert d["A.native.1"] and d["B.source.1"]
    gates["B"]["pass"] = False
    assert not any(value for name, value in answer().items() if name.startswith("B."))
    audit["A"][0]["pass"] = False
    assert not answer()["A.source.0"] and answer()["A.native.0"]
    if key == "last":
        audit["A"][0]["pass"] = True
        tests["A.early.0.wins"]["pass"] = False
        d = answer()
        assert d["A.late.0"] and not d["A.both.0.0"] and not d["A.middle.0"]
