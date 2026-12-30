"""Inject a known gate interaction into the complete cross-panel report."""

import numpy as np

from experiments.cale import pivot_plum_report as r


def fixture(monkeypatch):
    p = r.p
    pairs = []
    for panel in p.PANELS:
        for j in range(96):
            pairs.append(["EFGHI" + s for s in panel[:2][:: (-1 if j % 2 else 1)]])
    monkeypatch.setattr(p, "pairs", lambda: pairs)
    gram = np.tile([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, -1.0, 1.0]], (64, 1, 1))
    dist = np.zeros((64, 11, 3))
    geo = {
        mode: {name: dist for name in stages} for mode, stages in r.data.LEVELS.items()
    }

    def make(i, j):
        def logits(level):
            out = []
            start = i // 8 * 96
            for pair in pairs[start + j : start + 96 : 3]:
                for word in pair:
                    truth = ord(word[-1]) - 33 if i % 2 else 36
                    scores = [0.0] * 5
                    scores[truth - 32] = level
                    out.append([*scores, truth, 62, level, 0.0, 0.0])
            return out

        host = logits(8)
        scores = {"host": host}
        for n in range(1, 16):
            scores["m" + str(n)] = logits(8 - n.bit_count() - 2 * ((n & 3) == 3))
        for key in p.ARMS_EXTRA:
            scores[key] = logits(6)
        for k in p.CUTS:
            scores[k] = logits(2 if k in ("low", "silu", "pre") else 4)
        controls = {}
        for key in r.data.EDGES:
            ref = scores[key if key in p.PATHS else "m15"]
            controls[key] = {"gram": gram, "plus": ref, "minus": ref}
        if i == 31:
            controls["gate"]["minus"] = scores["gate"]
        branch = {"scores": scores, "controls": controls, "geometry": geo}
        return {
            "native": [row[:9] for row in host],
            "routes": {k: branch for k in p.GROUPS},
        }

    jobs = [[make(i, j) for i in range(32)] for j in range(3)]
    monkeypatch.setattr(
        r.data,
        "load",
        lambda root: (jobs, {"columns": {"AC": p.columns(0), "BD": p.columns(16)}}),
    )
    return r.main()


def test_control_failure_propagates_through_one_wording(monkeypatch):
    result = fixture(monkeypatch)
    assert result["count"] == 106496
    for letter in "ACBD":
        for group in ("one", "rest"):
            pos = result["repeated"][letter + ".last." + group]["margin"]["pos"]
            assert ("gate" in pos) == (letter in "AC")
            assert "step.gate" in pos and "excess" in pos
            assert "step.silu" not in pos
    assert result["intervals"]["BD1.D.last.rest"]["order2.margin"] == [2] * 3
    assert result["intervals"]["AC1.A.first.one"]["order4.margin"] == [0] * 3
    assert result["intervals"]["AC1.A.last.one"]["remainder.fixed"] == [0] * 3
