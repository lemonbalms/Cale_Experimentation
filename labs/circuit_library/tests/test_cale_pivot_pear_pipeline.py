"""Synthetic offset, adjacent, cross-pair and single failed control in 226560 tails."""

import numpy as np

from experiments.cale import pivot_pear_report as r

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

        scalar = {
            k: np.ones(64) * v
            for k, v in zip(
                ("host", "switch", *p.MOVES),
                (4, 0, 1, 2, 3, 4, 6, 4, -6, 10, 4, -2),
                strict=True,
            )
        }
        values = {k: scores(8 + v[0]) for k, v in scalar.items()}
        for m, offset, scale in zip(
            p.MATRICES, (0, 40, 20, 50), (1, 0.25, 1, 1), strict=True
        ):
            for k in ("host", "switch"):
                values[p.arm(m, k, "live")] = scores(8 + offset + scale * scalar[k][0])
            for k in p.FOCUS:
                before = scalar[p.start(k)][0]
                for t, rho in zip(p.ARCS, (0.25, 0.5, 1), strict=True):
                    values[p.arm(m, k, t)] = scores(
                        8 + offset + scale * (before + rho * (scalar[k][0] - before))
                    )
        turns = {
            k: {"gram": gram, **dict.fromkeys(p.NULLS, values[src])}
            for k, src in p.DIRECT.items()
        }
        if i == 31:
            turns["nt_drop"]["plus"] = values["nt_drop"]
        route = {"scores": values, "controls": turns, "scalar": scalar}
        return {
            "native": values["host"][:, :9],
            "routes": dict.fromkeys(p.CHANNELS, route),
        }

    jobs = [[make(i, j) for i in range(32)] for j in range(3)]
    monkeypatch.setattr(
        r.data,
        "load",
        lambda root: (jobs, {"weights": {k: {"valid": True} for k in p.CHANNELS}}),
    )
    return r.main()


def test_both_endings_and_conditions_survive_only_when_all_gates_pass(monkeypatch):
    rec = fixture(monkeypatch)
    assert rec["count"] == 226560 and len(rec["frames"]) == 128
    for g in p.CHANNELS:
        for c in "ACBD":
            k = c + ".last." + g
            assert ("nt_drop" in rec["robust"][k]) == (c in "AC")
            assert rec["robust"][k]["restore"] == "pos"
            assert rec["robust"][k]["loss_restore_live"] == "pos"
            s = "pos" if c in "CD" else "neg"
            pair = "ca" if c in "AC" else "db"
            assert "restore" in rec["repeated"][k][pair][s]
    assert rec["intervals"]["AC1.A.last.c129"]["loss_restore_live.fixed"] == [3] * 3
    assert rec["intervals"]["BD2.B.last.c116"]["sw_vs_clip.db"] == [-2] * 3
    assert rec["coverage"]["AC2.C.last.c116"]["sw_drop"]["past_host"] == 384
    assert rec["coverage"]["BD1.D.first.c129"]["nt_clip"]["changed"] == 0
