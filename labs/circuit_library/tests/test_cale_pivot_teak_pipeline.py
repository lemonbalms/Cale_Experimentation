"""Exercise both letter pairs through the report without access to an accelerator."""

import numpy as np

from experiments.cale import pivot_teak_report as report
from experiments.cale import pivot_teak_view as view


def test_known_effect_crosses_native_and_bridge_but_fails_one_bd_wording(monkeypatch):
    d = report.e.data
    p = report.p
    pairs = []
    for panel in ["AC", "AC", "AC", "BD", "BD"]:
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
        scores = {k: lo for k in d.SCORES}
        scores["end"] = hi
        scores["eight.only"] = partial
        controls = {key: {"gram": gram, "plus": lo, "minus": lo} for key in d.CONTROLS}
        if i == 39:
            controls["eight.open"]["plus"] = hi
        weights = {key: {"start": lo, "end": hi} for key in d.VARIANTS}
        core = {"scores": scores, "controls": controls, "weights": weights}
        return {
            "native": hi,
            "step": [[1, 0, 1], [-1, 0, -1]] * 32,
            "gram": gram,
            "contexts": {k: core for k in p.contexts(i)},
        }

    jobs = [[None] * 8 + [context(i, j) for i in range(8, 40)] for j in range(3)]
    meta = {
        "parameters": {k: {"valid": True} for k in d.EDITS},
        "selected": p.select([0] * 512, [1] * 512),
    }
    monkeypatch.setattr(d, "load", lambda root: (jobs, meta))
    result = report.main()
    assert result["count"] == 109728
    compact = view.compact(result)
    for letter in "ACBD":
        for name in ("native", "bridge"):
            key = letter + ".last." + name
            repeated = compact["repeated"][key]
            assert compact["quality"][key]["eight.open"] == 8
            assert ("eight.open" in repeated["margin"]["pos"]) == (letter in "AC")
            assert "full" in repeated["win"]["pos"]
            assert "eight.cut.level" not in repeated["win"]["pos"]
    assert compact["intervals"]["BD1.B.last.native"]["eight.open.margin"] == [
        3.0,
        3.0,
        3.0,
    ]
    assert compact["intervals"]["AC2.C.first.native"]["full.pair"] == [0.0, 0.0, 0.0]
    assert compact["behavior"]["AC2.C.last.axis"]["full"]["gained"] == 384
