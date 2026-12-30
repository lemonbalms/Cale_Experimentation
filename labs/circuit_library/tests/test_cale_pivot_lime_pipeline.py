"""Inject a known gate interaction into the complete cross-panel report."""

import numpy as np

from experiments.cale import pivot_lime_report as r


def fixture(monkeypatch):
    p = r.p
    pairs = []
    for panel in p.PANELS:
        for j in range(96):
            pairs.append(["EFGHI" + s for s in panel[:2][:: (-1 if j % 2 else 1)]])
    monkeypatch.setattr(p, "pairs", lambda: pairs)
    gram = np.tile([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, -1.0, 1.0]], (64, 1, 1))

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

        scores = {"host": host, "switch": logits(2)}
        controls = {}
        for key in p.EDGES:
            native = key.startswith("native_")
            ref = host if native else scores["switch"]
            controls[key] = {"gram": gram, "plus": ref, "minus": ref}
            if key != "restore":
                val = 4 if key.endswith("cross") else 2
                scores[key] = logits(8 - val if native else 2 + val)
        if i == 31:
            controls["native_curve"]["minus"] = scores["native_curve"]
        branch = {"scores": scores, "controls": controls}
        return {
            "native": [row[:9] for row in host],
            "vertices": np.zeros((64, 8, 8, 3)),
            "routes": {k: branch for k in p.GROUPS},
        }

    jobs = [[make(i, j) for i in range(32)] for j in range(3)]
    monkeypatch.setattr(
        r.data,
        "load",
        lambda root: (jobs, {"columns": {"AC": p.columns(0), "BD": p.columns(16)}}),
    )
    return r.main()


def test_endpoints_are_aligned_and_a_single_failed_wording_blocks_replication(
    monkeypatch,
):
    report = fixture(monkeypatch)
    assert report["count"] == 152064 and len(report["frames"]) == 576
    for c in "ACBD":
        for group in r.p.GROUPS:
            tag = f"{c}.last.{group}"
            pos = report["robust"][tag]["pos"]
            assert "restore" in pos["effects"] and "cross" in pos["both"]
            assert ("curve" in pos["both"]) == (c in "AC")
            assert "switch_curve" in pos["effects"]
            # For BD the single failed control ties the curve-minus-cross difference too.
            assert ("contrast" in report["robust"][tag]["neg"]["both"]) == (c in "AC")
    assert report["intervals"]["BD1.D.last.rest"]["native_cross.margin"] == [4] * 3
    assert report["intervals"]["AC1.A.first.c0"]["switch_curve.fixed"] == [2] * 3
