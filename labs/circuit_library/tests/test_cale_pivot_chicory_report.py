"""Independent paired checks on the two readouts, including the controls."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_chicory_report as r


def test_restore_is_swap_minus_hold_and_carry_need_subtracts_relay():
    g = {k: np.zeros(96) for k in p.NAMES}
    geo = {k: {"matched": True} for k in r.KINDS}
    for k in ("swap", "carry", "put22", "cue", "hold21", "hold23", "holdR", "holdL"):
        g[k] = np.full(96, -1.0)
    for k in ("right", "relayR"):
        g[k] = np.full(96, 0.25)
    outcome, d = r.decide(g, geo, True)
    assert outcome["verdict"] == {"bridge": True, "carry": True, "relay": False}
    assert (d["restore"] == -1).all() and not d["interaction"].any()
    assert outcome["contrasts"]["carryNeed"]["controls"] == [0.0, 0.0]
    geo["hold"]["matched"] = False
    assert not r.decide(g, geo, True)[0]["verdict"]["bridge"]
    assert not any(r.decide(g, geo, False)[0]["verdict"].values())


def test_inactive_mediator_is_no_evidence_and_rank_ties_are_not_wins():
    assert not r.geometry(np.zeros((3, 3, 3)))["matched"]
    assert not r.signed(np.zeros(96), [], 1, True)["passed"]
    x = np.array([[2, 0, 1, 0, 2, 2, 0, 0], [5, 3, 0, 1, 5, 3, 0, 0]])
    assert r.transitions(x, x[::-1]) == {"wins": 1, "lost": 1, "gained": 1, "ties": 1}
    assert r.alignment(np.zeros((96, 3)))["projection"] is None
    w = r.weights()
    for x in np.hsplit(w, 2):
        assert np.allclose(x.sum(1), 0.5)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-chicory.json").exists(), reason="local measurements only"
)
def test_raw_outcomes_and_all_paired_decisions():
    jobs, hashes = r.load(p.ROOT)
    report = json.loads((p.ROOT / "pivot-chicory.json").read_bytes())
    assert hashes == report["hashes"]
    assert len(report["rows"]) == 48
    tested = 0
    pooled = {}
    for idx, row in enumerate(report["rows"]):
        i, z = divmod(idx, 2)
        assert (i, z) == (row["row"], row["placement"])
        for read in ("axis", "live"):
            raw = {
                k: np.array(
                    [jobs[n % 3][i][read][k][n // 3 * 2 + z] for n in range(96)]
                )
                for k in p.NAMES
            }

            def win(x):
                return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])

            baseline = win(raw["native"])
            for arm, x in raw.items():
                hit = win(x)
                assert row[read]["events"][arm] == {
                    "wins": hit.sum(),
                    "lost": (baseline & ~hit).sum(),
                    "gained": (~baseline & hit).sum(),
                    "ties": (x[:, 4] == x[:, 5]).sum(),
                }
            for method, pair in (("native", (0, 1)), ("fp64", (6, 7))):
                g = {k: a[:, pair[0]] - a[:, pair[1]] for k, a in raw.items()}
                for k, (x, y) in p.PAIR.items():
                    rec = row[read][method]["contrasts"][k]
                    d = g[x] - g[y]
                    assert rec["mean"] == pytest.approx(d.mean(), abs=1e-10)
                    pooled.setdefault((row["context"], read, method, k), []).append(d)
                    controls = [np.zeros(96)]
                    for j, ctrl in enumerate(p.TESTS[k]):
                        if k == "restore":
                            c = g["swap"] - g[ctrl]
                        elif k.endswith("Need"):
                            other = {"relayNeed": "carry", "carryNeed": "relay"}[k]
                            c = g[ctrl] - g[other + "RL"[j]]
                        else:
                            c = g[ctrl] - g["native"]
                        controls.append(abs(c))
                    for sign, s in ((1, "positive"), (-1, "negative")):
                        eligible = (
                            row["eligible"]
                            and row["geometry"][r.GEOM.get(k, "source")]["matched"]
                        )
                        for t, c in zip(rec[s]["tests"], controls, strict=True):
                            a = sign * d - c
                            n = int(np.count_nonzero(a))
                            pos = int((a > 0).sum())
                            prob = sum(comb(n, j) for j in range(n - pos + 1)) / 2**n
                            quarters = [np.sign(q).sum() for q in np.split(a, 4)]
                            assert (
                                t["quarters"] == quarters
                                and t["positive"] == pos
                                and t["ties"] == 96 - n
                            )
                            assert t["p"] == pytest.approx(prob, abs=0, rel=1e-9)
                            passed = bool(
                                prob < 0.025 / 524288
                                and min(quarters) > 0
                                and a.mean() > 0
                            )
                            assert t["passed"] == passed
                            eligible &= passed
                            tested += 1
                        assert rec[s]["passed"] == eligible
    assert tested == 10752
    w = r.weights()
    for (ctx, read, method, k), values in pooled.items():
        v = np.mean(np.array(values).reshape(2, 8, 96), axis=1).flatten()
        lo, m, hi = report["summary"][ctx]["effects"][f"{read}.{method}.{k}"]["ci"]
        assert m == pytest.approx(v.mean(), abs=1e-10)
        assert np.allclose([lo, hi], np.quantile(w @ v, [0.025, 0.975]), atol=1e-10)
