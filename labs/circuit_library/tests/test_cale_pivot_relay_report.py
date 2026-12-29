"""Independent check of first-token wins and joint chains, including all ties."""

import pytest

from experiments.cale import pivot_relay_report as r


def test_saved_pairs_and_decision_table():
    root = r.p.ROOT
    report = r.p.preflight.read(root / "pivot-relay.json")
    assert r.main() == report
    raw = [r.p.preflight.read(root / "pivot-261" / f"relay-{i}.json") for i in range(3)]
    for j, key in enumerate(r.p.GROUPS):
        data = report["cohorts"][key]
        counts = {t: [0, 0] for t in r.p.TAGS}
        native = {t: [0, 0] for t in r.p.TAGS}
        joint = [0, 0, 0]
        for shard in raw:
            for k in range(32 * j, 32 * (j + 1)):
                endpoints = [ord(t) - 33 for t in shard["words"][k][::3]]
                rec = shard["scores"][k]
                both = [True, True]
                for a, t in enumerate(r.p.TAGS):
                    for u in range(2):
                        v, w = rec["values"][a * 2 + u]
                        tok = rec["top"][a * 2 + u][0]
                        opposite = v > w and tok == endpoints[1 - u]
                        retained = v > w and tok == endpoints[u]
                        counts[t][u] += int(opposite)
                        native[t][u] += int(retained)
                        if t in ("clean", "hold.all"):
                            both[u] &= retained
                        if t in ("prefix", "post27", "send.all"):
                            both[u] &= opposite
                joint[0] += both[0]
                joint[1] += both[1]
                joint[2] += all(both)
        assert (
            joint[:2] == data["joint"]["directions"]
            and joint[2] == data["joint"]["both"]
        )
        assert len(data["tests"]) == 126
        for t, d in data["results"].items():
            assert counts[t] == d["other"] and native[t] == d["native"]


def test_rejects_changed_restore_and_missing_outcome():
    row = {k: list(range(64)) for k in ("top", "values", "letters")}
    with pytest.raises(ValueError):
        r.validate(row, r.p.TAGS, (("post27", "rescue"),))
    with pytest.raises(ValueError):
        r.passed({"pass": True}, {}, "route")
