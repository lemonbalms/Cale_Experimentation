"""Exercise both letter pairs through the report without access to an accelerator."""

import numpy as np

from experiments.cale import pivot_olive_report as report


def test_full_cross_passes_for_ac_but_fails_one_bd_wording(monkeypatch):
    d = report.data
    p = report.p
    pairs = []
    for panel in ["BD", "AC", "AC", "BD", "BD"]:
        for j in range(96):
            pairs.append(["EFGHI" + c for c in panel[:: 1 if j % 2 else -1]])
    monkeypatch.setattr(p, "pairs", lambda: pairs)

    def context(i, worker):
        def logits(delta):
            raw = []
            for pair in pairs[i // 8 * 96 + worker : i // 8 * 96 + 96 : 3]:
                for s in pair:
                    tok = ord(s[-1]) - 33
                    val = [0.0, 0.0, 0.0, 0.0, 0.0]
                    val[tok - 32 if i % 2 else 4] = delta
                    truth = tok if i % 2 else 36
                    raw.append([*val, truth, 90, delta, 0.0])
            return raw

        lo, hi, partial = logits(0.0), logits(4.0), logits(3.0)
        gram = np.broadcast_to(
            np.array([[1.0, 0, 0], [0, 1.0, -1.0], [0, -1.0, 1.0]]), (64, 3, 3)
        )

        values = {key: lo for key in d.SCORES}
        values["end"] = hi
        unit = "AC" if i < 24 else "BD"
        values[unit + ".only"] = partial
        controls = {
            k: {"gram": gram, "plus": values[v[0]], "minus": values[v[0]]}
            for k, v in d.EDGES.items()
        }
        if i == 39:
            controls["BD.open"]["plus"] = hi
        row = {
            "states": [True] * 64,
            "last": [True] * 64,
            "scores": [True] * 64,
            "error": [0.0] * 64,
            "changed": [False] * 64,
        }
        return {
            "native": hi,
            "values": values,
            "controls": controls,
            "mounts": {k: {mode: row for mode in p.MOUNTS} for k in d.UNITS},
        }

    jobs = [[None] * 8 + [context(i, j) for i in range(8, 40)] for j in range(3)]
    monkeypatch.setattr(d, "load", lambda root: (jobs, {}))
    result = report.main()
    assert (
        result["count"] == 61056 and result["mounts"]["AC"]["joint"]["scores"] == 6144
    )
    for c in "ACBD":
        for cue in ("first", "last"):
            positive = result["repeated"][c + "." + cue]["margin"]["pos"]
            assert ("AC.cross.open" in positive) == (c in "AC")
            assert ("BD.cross.open" in positive) == (c in "BD" and cue == "first")
            assert "AC.cross.block" not in positive
    assert result["intervals"]["BD2.D.last"]["BD.open.margin"] == [3.0] * 3
    assert result["behavior"]["AC1.A.first"]["full"]["gained"] == 384
