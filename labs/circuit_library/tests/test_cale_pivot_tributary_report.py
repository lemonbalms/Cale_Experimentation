"""Check all paired tests without relying on a report decision to reconstruct its inputs."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_report as r


def mock():
    g = dict.fromkeys(p.NAMES, 0.0)
    g["whole"] = -3.0
    for size in p.SIZES:
        for suffix in ("R", "L", "Peer", "B", "C"):
            g[f"{size}omit{suffix}"] = -3
        g[f"{size}put"] = -2
        g[f"{size}omit"] = -1
        g[f"{size}block"] = -1.25
        g[f"{size}putB"] = 2.25

    def scores(v):
        a = v + 4
        return np.array([[a, 0, 1, 2, a, 0, a, 0]] * 96)

    return {k: scores(v) for k, v in g.items()}


def geometry():
    return {
        k: {"within": {"matched": True}, "between": {"matched": True}}
        for k in r.audit.KEYS
    }


def test_matched_null_peer_and_active_controls_are_distinct():
    x = mock()
    geo = geometry()
    trial, d = r.describe(x, True, geo)
    assert trial["verdict"]["1"] == {
        "transfer": True,
        "weight": True,
        "majority": True,
        "active": False,
    }
    assert np.array_equal(d["1omit"], d["1put"])
    x["1putPeer"] = x["1put"]
    t = r.describe(x, True, geo)[0]
    assert t["contrasts"]["1put"]["null"]["negative"]["passed"]
    assert not any(t["verdict"]["1"].values())
    assert not any(r.describe(x, False, geo)[0]["verdict"]["4"].values())


def test_ablation_without_reciprocal_transfer_is_insufficient():
    x = mock()
    x["4omit"] = x["whole"]
    geo = geometry()
    geo["1block"]["within"]["matched"] = False
    v = r.describe(x, True, geo)[0]
    assert v["verdict"]["1"]["transfer"]
    assert not v["verdict"]["1"]["weight"]
    assert v["contrasts"]["4block"]["peer"]["negative"]["passed"]
    assert not v["verdict"]["4"]["weight"]


def test_paired_recovery_keeps_new_losses_and_strict_ties_separate():
    def rows(*margins):
        y = np.zeros((len(margins), 8))
        y[:, 0] = margins
        y[:, 4] = np.maximum(0, margins)
        y[:, 5] = np.minimum(0, margins)
        return y

    scores = dict.fromkeys(p.NAMES, rows(1, 1, 1, 1, -1))
    scores["whole"] = rows(-1, 0, -1, 1, 1)
    scores["1put"] = rows(-1, 1, -1, 1, -1)
    scores["1omit"] = rows(1, 1, 0, -1, 1)
    scores["1block"] = rows(1, -1, -1, -1, 1)
    rec = r.recovery(scores)
    assert rec["1"] == {
        "lost": 3,
        "recovered": 2,
        "sameLoss": 2,
        "newLoss": 1,
        "both": 1,
        "cutLoss": 2,
    }
    assert rec["1Peer"]["recovered"] == 3
    assert rec["1Peer"]["newLoss"] == 0


def test_wrong_pack_column_order_is_rejected():
    columns = {}
    for k in (1, 4):
        for suffix, first in [("", 0), ("Peer", k)]:
            name = str(k) + suffix
            columns[name] = "a" * 64
            a = np.arange(first * 256, (first + k) * 256, dtype="<i8")
            columns[name + "Cols"] = r.audit.rank.sha(a.tobytes())
    r.audit.pack(columns, list(range(16)))
    with pytest.raises(ValueError, match="column identities"):
        r.audit.pack(columns, [1, 0, *range(2, 16)])


def test_bootstrap_preserves_whole_stems_and_mlp_contrast():
    obs = []
    for b in (1, 2):
        for _ in range(8):
            row = {"block": b, "eligible": True, "shares": {"1": 0.5, "4": 0.9}}
            row["live"], live = r.describe(mock(), True, geometry())
            x = mock()
            x["1put"] = x["native"]
            row["fixed"], fixed = r.describe(x, True, geometry())
            obs.append((row, {"live": live, "fixed": fixed}))
    q = r.summarize(obs, r.weights())
    assert q["live"]["verdict"]["1"]["weight"] == 16
    assert q["fixed"]["verdict"]["1"]["weight"] == 0
    assert np.allclose(q["ci"]["mlp.1put"], -2)


def evidence(record, raw, penalty, valid):
    for side, sign in (("negative", -1), ("positive", 1)):
        t = record[side]
        d = sign * raw - penalty
        pos = int((d > 0).sum())
        n = int(np.count_nonzero(d))
        prob = sum(comb(n, k) for k in range(n - pos + 1)) / 2**n
        quarters = [np.sign(x).sum() for x in np.split(d, 4)]
        assert (
            t["quarters"] == quarters and t["positive"] == pos and t["ties"] == 96 - n
        )
        assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
        assert t["mean"] == pytest.approx(d.mean(), abs=1e-10)
        assert t["passed"] == bool(
            valid and prob < 0.025 / 524288 and min(quarters) > 0 and d.mean() > 0
        )


def check_effects(y, record, paired, geo):
    def hit(a):
        return (a[:, 4] == a[:, 0]) & (a[:, 4] > a[:, 5])

    orig = hit(y["native"])
    effects = {k: v[:, 0] - v[:, 1] for k, v in y.items()}
    full = effects["whole"] - effects["native"]
    for k, v in y.items():
        a = hit(v)
        assert record["events"][k] == {
            "wins": a.sum(),
            "gained": (a & ~orig).sum(),
            "lost": (orig & ~a).sum(),
            "ties": (v[:, 4] == v[:, 5]).sum(),
        }
    delta = {"whole": full}
    for k in r.audit.KEYS:
        a = {s: effects[k + s] for s in ("", "R", "L", "B", "C", "Peer")}
        if "omit" in k:
            d = {s: effects["whole"] - v for s, v in a.items()}
        else:
            d = {s: v - effects["native"] for s, v in a.items()}
        rec = record["contrasts"][k]
        assert rec["mean"] == pytest.approx(d[""].mean(), abs=1e-10)
        null = np.maximum(abs(d["R"]), abs(d["L"]))
        peer = np.maximum(null, abs(d["Peer"]))
        valid = paired and geo[k]["within"]["matched"]
        evidence(rec["null"], d[""], null, valid)
        evidence(rec["peer"], d[""], peer, valid)
        evidence(rec["half"], d[""], np.maximum(peer, abs(full) / 2), valid)
        active = np.maximum.reduce([peer, abs(d["B"]), abs(d["C"])])
        evidence(rec["active"], d[""], active, valid and geo[k]["between"]["matched"])
        delta[k] = d[""]
    return delta


@pytest.mark.skipif(
    not (p.ROOT / "pivot-tributary.json").exists(), reason="local measurements"
)
def test_independent_heldout_outcomes_all_signed_tests_and_internal_pairs():
    doc = json.loads((p.ROOT / "pivot-tributary.json").read_bytes())
    jobs, identity = r.audit.load(p.ROOT)
    assert doc["hashes"] == identity["hashes"] and doc["packs"] == identity["packs"]
    assert len(doc["rows"]) == 96

    def get(i, z, read, arm):
        return np.array(
            [jobs[n % 3][i][read][arm][2 * (n // 3) + z] for n in range(96)]
        )

    def ready(x):
        m = x[:, 0] - np.where(x[:, 0] == x[:, 4], x[:, 5], x[:, 4])
        return (m > 0).sum() >= 80 and all(
            (t > 0).sum() >= 17 and t.mean() > 0 for t in np.split(m, 4)
        )

    pairs = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        assert (row["row"], row["placement"]) == (i, z)
        paired = all(ready(get(t, z, "live", "native")) for t in (i, i ^ 1))
        assert paired == row["eligible"]
        for read in p.READS:
            y = {arm: get(i, z, read, arm) for arm in p.NAMES}
            delta = check_effects(y, row[read], paired, row["geometry"])

            def strict(k, y=y):
                a = y[k]
                return set(
                    np.nonzero(
                        a[:, 0] > np.where(a[:, 0] == a[:, 4], a[:, 5], a[:, 4])
                    )[0]
                )

            base, swap = strict("native"), strict("whole")
            lost = base - swap
            for k, rec in row[read]["recovery"].items():
                put, omit, cut = (strict(k[0] + a + k[1:]) for a in p.ACTIONS)
                assert rec == {
                    "lost": len(lost),
                    "recovered": len(lost & omit),
                    "sameLoss": len(lost - put),
                    "newLoss": len((base & swap) - omit),
                    "both": len((lost - put) & omit),
                    "cutLoss": len(lost - cut),
                }
            for scope in ("all", "original" if i // 2 % 4 in (0, 3) else "mixed"):
                for k, d in delta.items():
                    pairs.setdefault((i // 8 % 3, scope, read, k), []).append(d)
    assert len(doc["rows"]) * 2 * 6 * 4 * 2 == p.TAILS == 9216
    w = r.weights()
    for (c, scope, read, k), v in pairs.items():
        a = np.array(v).reshape(2, -1, 96).mean(1).flatten()
        lo, m, hi = doc["summary"][c][scope]["ci"][read + "." + k]
        assert m == pytest.approx(a.mean(), abs=1e-10)
        assert np.allclose([lo, hi], np.quantile(w @ a, [0.025, 0.975]), atol=1e-10)
