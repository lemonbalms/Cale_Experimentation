"""Check direction-specific baselines, held-out signs and failed controls."""

import numpy as np

from experiments.cale import pivot_kiwi_report as r

p = r.p


def fixture(monkeypatch):
    pairs = [
        ["EFGHI" + c for c in panel[:2][:: (-1 if j % 2 else 1)]]
        for panel in p.PANELS
        for j in range(96)
    ]
    monkeypatch.setattr(p, "pairs", lambda: pairs)
    gram = np.tile([[1.0, 0, 0], [0, 1.0, -1.0], [0, -1.0, 1.0]], (64, 1, 1))

    def make(i, j):
        start = i // 8 * 96
        ids = [
            ord(word[-1 if i % 2 else 0]) - 33
            for group in pairs[start + j : start + 96 : 3]
            for word in group
        ]

        def scores(h):
            raw = np.zeros((64, 10))
            raw[np.arange(64), np.array(ids) - 32] = h
            raw[:, 5] = ids
            raw[:, 6] = 54
            raw[:, 7] = h
            return raw

        values = {}
        weights = {}
        predictions = {}
        for ix, k in enumerate(r.data.BRANCHES):
            amp = {
                "original": 8,
                "raw": 4,
                "static": 3,
                "gate": 2,
                "local": 0,
                "foreign": 1,
            }.get(k, 8)
            start = 10 + ix * 5
            values[k + "_source"] = scores(start)
            values[k + "_frozen"] = scores(start + amp)
            values[k + "_live"] = scores(start + 2 * amp)
            if k in p.BASES:
                predictions[k] = np.ones((64, 9)) * amp
            if k in p.EDITS:
                weights[k] = {
                    "gram": gram,
                    "ideal": np.ones(64),
                    "remaining": np.zeros(64),
                    "alignment": np.ones(64),
                }
        values["host"] = values["original_live"]
        turns = {
            k: {"gram": gram, **dict.fromkeys(p.NULLS, values[src])}
            for k, src in p.DIRECT.items()
        }
        if i == 31:
            turns["raw_live"]["plus"] = values["raw_live"]
        route = {
            "scores": values,
            "controls": turns,
            "weights": weights,
            "predictions": predictions,
            "step": np.ones(64),
        }
        return {
            "native": values["host"][:, :9],
            "routes": dict.fromkeys(p.CHANNELS, route),
        }

    jobs = [[make(i, j) for i in range(32)] for j in range(3)]
    monkeypatch.setattr(r.data, "load", lambda root: (jobs, {}))
    return r.main()


def test_contrasts_and_controls_use_arm_specific_sources(monkeypatch):
    rec = fixture(monkeypatch)
    assert rec["count"] == 184320 and len(rec["frames"]) == 128
    for g in p.CHANNELS:
        for c in "ACBD":
            k = c + ".last." + g
            assert ("raw_live" in rec["robust"][k]) == (c in "AC")
            assert rec["robust"][k]["original_live"] == "pos"
            assert rec["robust"][k]["raw_vs_static_live"] == "pos"
            assert rec["robust"][k]["foreign_vs_local_frozen"] == "pos"
            assert "local_live" not in rec["robust"][k]
            pair = "ca" if c in "AC" else "db"
            s = "pos" if c in "CD" else "neg"
            assert "original_live" in rec["repeated"][k][pair][s]
    assert rec["intervals"]["AC1.A.last.c129"]["original_vs_raw_live.fixed"] == [8] * 3
    assert rec["intervals"]["BD2.B.last.c116"]["raw_vs_gate_update.db"] == [-2] * 3
    assert rec["predictions"]["BD1.D.last.c116"]["raw"]["frozen"]["pass"]
    assert not rec["predictions"]["BD1.D.last.c116"]["raw"]["live"]["pass"]
