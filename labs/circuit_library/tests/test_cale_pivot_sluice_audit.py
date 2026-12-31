"""Rebuild all 1,140 contrasts from raw row pairs without the analysis reshape."""

import json
from math import comb, isclose

import numpy as np
import pytest

from experiments.cale import pivot_sluice as p


def assess(row, groups, allowed):
    tests = row["tests"]
    assert set(tests) == set(groups)
    n = 0
    passed = []
    for k, values in groups.items():
        assert set(tests[k]) == set(values)
        failed = []
        for label, x in values.items():
            n += 1
            obs = tests[k][label]
            pos, neg = int((x > 0).sum()), int((x < 0).sum())
            assert [pos, neg] == [obs["positive"], obs["negative"]]
            total = pos + neg
            prob = sum(comb(total, i) for i in range(neg + 1)) / (2**total)
            means = [x[:96].mean(), x[96:].mean()]
            assert isclose(prob, obs["p"], rel_tol=1e-9)
            assert np.allclose(means, obs["means"], rtol=1e-9, atol=1e-10)
            ok = bool(prob < 0.025 / 4096 and min(means) > 0)
            assert ok == obs["pass"]
            if not ok:
                failed.append(label)
        assert set(failed) == set(row["failed"][k])
        if allowed and not failed:
            passed.append(k)
    assert set(passed) == set(row["passed"])
    return n


def subsets(data):
    def entry(i):
        return data["mix" + str(i)]

    full = entry(31)
    return {
        "mix" + str(i): {
            "positive": full,
            "only": 2 * entry(i) - full,
            "stop": full - 2 * entry(31 - i),
            "greater": entry(i) - entry(31 - i),
        }
        for i in range(1, 31)
    }


def unpack(jobs, ctx):
    # Explicit coordinates: outgoing arrays indexed by arm, independent list,
    # panel, question, placement, and wording.
    blocks = np.empty((87, 192, 2, 2, 2, 2, 11))
    signal = np.empty((32, 192, 2, 2, 2, 2))
    cos = np.empty(signal.shape[1:])
    for j, job in enumerate(jobs):
        rows = job["rows"]
        for b, u, q, w in np.ndindex(2, 2, 2, 2):
            loc = 16 * ctx + 8 * b + 4 * u + 2 * w + q
            pair = rows[16 * (1 - ctx) + 8 * (1 - b) + 4 * (1 - u) + 2 * w + 1 - q][
                "signal"
            ]
            dst = (slice(96 * b + j, 96 * (b + 1), 3), u, q, slice(None), w)
            row = rows[loc]
            blocks[(slice(None), *dst)] = np.reshape(row["scores"], (87, 32, 2, 11))
            a = np.asarray(row["signal"]["delta"])
            avg = np.sum(pair["delta"], axis=0)
            power = (a * a).sum(1)
            dot = a @ avg
            norm = np.sqrt((avg @ avg) * power)
            cos[dst] = np.divide(
                dot, norm, out=np.zeros_like(norm, dtype=float), where=norm > 0
            ).reshape(32, 2)
            signal[(slice(None), *dst)] = np.reshape(
                row["signal"]["errors"], (32, 32, 2)
            )
    return blocks, signal, cos


def outcome(c, y):
    codes = np.array(
        [
            [ord(word[5 * q]) - 33 for word in pair]
            for panel in (0, 8)
            for q in range(2)
            for block in (0, 12)
            for pair in p.Panel(0).words(panel + q + block)
        ]
    )
    gold = codes.reshape(2, 2, 192, 2).transpose(2, 0, 1, 3)[..., None]
    ids = y[..., 3]
    ties = y[..., 5] == y[..., 6]
    hits = (gold == ids) & ~ties
    asym = hits[0].sum(-1) == 1
    changes = (hits != hits[0]).sum(-1)
    flipped = (changes == 2) & asym
    joint = p.ARMS.index("joint")
    joint_hits = flipped[joint]
    blocks = [int(joint_hits[:96].sum()), int(joint_hits[96:].sum())]
    assert c["decisions"]["joint"]["byBlock"] == blocks
    for i, k in enumerate(p.ARMS):
        d = c["decisions"][k]
        same = (ids[i] == ids[joint]) & ~ties[i] & ~ties[joint]
        exact = (ids[i] == ids[0, ..., ::-1]).all(-1) & ~(ties[i] | ties[0]).any(-1)
        z = flipped[i]
        assert [
            d[m]
            for m in (
                "won",
                "gained",
                "lost",
                "ties",
                "reverse",
                "oneChange",
                "shared",
                "new",
                "same",
                "bothSame",
                "exact",
            )
        ] == [
            hits[i].sum(),
            (hits[i] & ~hits[0]).sum(),
            (hits[0] & ~hits[i]).sum(),
            ties[i].sum(),
            z.sum(),
            ((changes[i] == 1) & asym).sum(),
            (joint_hits & z).sum(),
            (z & ~joint_hits).sum(),
            same.sum(),
            (same.all(-1) & joint_hits).sum(),
            (exact & z).sum(),
        ]
    assert c["replication"] == bool(
        min(blocks) > 0 and sum(blocks) == c["decisions"]["fullSum"]["bothSame"]
    )
    records = {tuple(t["indices"]): t for t in c["cases"]}
    for s, u, q, r in np.argwhere(joint_hits):
        rec = records.pop((s, u, q, r))
        assert (
            rec["letters"]
            == p.Panel(0).words(int(12 * (s // 96) + 8 * u + q))[s % 96][r]
        )
        idx = (slice(None), s, u, q, r)
        assert np.array_equal(rec["ties"], ties[idx])
        assert np.array_equal(rec["wins"], hits[idx])
        assert np.array_equal(rec["winners"], ids[idx])
        a = y[idx]
        margins = a[..., 0] - np.where(
            a[..., 3] == gold[s, u, q, r], a[..., 6], a[..., 5]
        )
        assert np.allclose(rec["leads"], margins)
    assert not records


def reduce_stems(x):
    return x.sum(axis=(1, 2, 3, 4))


def check_ratio(table, values, den):
    assert set(table) == set(values)
    for key, x in values.items():
        assert isclose(
            x.sum() / den.sum(), table[key]["value"], rel_tol=1e-9, abs_tol=1e-12
        ), key


def contrasts(t, y, metric, allowed):
    if metric == "rival":
        # For each direction use that recipient's frozen competitor in both
        # wordings, including the donor's original margin.
        ref = np.stack((y[..., 0, 9], y[..., 1, 10]), axis=-1)
        target = np.stack(
            (y[0, ..., 1, 0] - y[0, ..., 1, 9], y[0, ..., 0, 0] - y[0, ..., 0, 10]),
            axis=-1,
        )
    else:
        ref = y[..., 1 if metric == "near" else 2]
        target = np.flip(y[0, ..., 0] - ref[0], -1)
    vals = dict(zip(p.ARMS, y[..., 0] - ref, strict=True))
    n, j = vals["native"], vals["joint"]
    d = target - n
    den = reduce_stems(d * d)
    power = reduce_stems((j - n) ** 2)

    def gain(z):
        return reduce_stems(z * (2 * d - z))

    a = {k: gain(v - n) for k, v in vals.items()}
    check_ratio(t["values"], a, den)
    cut = {k: gain(vals[k + "J"] - vals[k + "N"]) for k in p.WEIGHTS}
    check_ratio(t["weights"], cut, den)
    harm = {k: reduce_stems(n - vals[k + "N"]) for k in p.WEIGHTS}
    err = {"native": power}
    for name in p.MASKS:
        for end in ("", "Off", "Sum"):
            key = name + end
            err[key] = reduce_stems((j - vals[key]) ** 2)
        err[name + "Logit"] = reduce_stems(
            (j + n - vals[name] - vals[name + "Off"]) ** 2
        )
    check_ratio(t["errors"], err, power)
    for block, entry in enumerate(t["cross"]):
        sl = slice(block * 96, block * 96 + 96)
        v = {k: a[k][sl].sum() / den[sl].sum() for k in ("tip", *p.CROSS)}
        for k, z in v.items():
            assert isclose(entry["values"][k], z, rel_tol=1e-9, abs_tol=1e-12)
        assert entry["pass"] == bool(
            v["tip"] > 0
            and v["rest"] < v["tip"] / 2
            and all(
                v[k] > max(v["roll"], v["reverse"], v["tip"] / 2)
                for k in ("axis", "mean")
            )
        )
    if metric == "rival":
        return 0
    tests = subsets(a)
    v = a["tip"]
    tests["site"] = {
        "positive": a["bank"],
        "half": 2 * v - a["bank"],
        **{k: v - a[k] for k in ("h6", "h15", "p59", "p62")},
    }
    tests["dominant"] = {
        "positive": a["joint"],
        "send": 2 * v - a["joint"],
        "stop": a["joint"] - 2 * a["tipOff"],
    }
    for i in (1, 2, 3, 4, 8, 12, 15, 16, 28):
        k = f"stop{i}"
        tests[k] = {"positive": a["joint"], "half": a["joint"] - 2 * a[k]}
    for k in p.MASKS:
        u, v, z = err[k], err[k + "Off"], err[k + "Sum"]
        tests[k + "Sum"] = {
            "only": u - z,
            "off": v - z,
            "tenth": power - 10 * z,
            "logit": err[k + "Logit"] - z,
            "onlyUseful": power - u,
            "offUseful": power - v,
            "onlyIncomplete": u,
            "offIncomplete": v,
        }
    for kind in "GQ":
        ctrl, other, v = (kind + k for k in ("6", "15", "7"))
        tests[kind + "lead"] = {
            "positive": harm[v],
            "six": harm[v] - harm[ctrl],
            "fifteen": harm[v] - harm[other],
        }
        tests[kind + "transfer"] = {
            "positive": a["joint"],
            "half": a["joint"] - 2 * cut[v],
            "six": cut[ctrl] - cut[v],
            "fifteen": cut[other] - cut[v],
        }
    return assess(t, tests, allowed)


def audit(root):
    doc = json.loads((root / "pivot-sluice.json").read_bytes())
    jobs = [
        json.loads((root / f"pivot-726/chain-{j}.json").read_bytes()) for j in range(3)
    ]
    count = 0
    for i, c in enumerate(doc["contexts"]):
        y, err, cos = unpack(jobs, i)
        geo = c["geometry"]
        power = err[0]
        assert geo["changed"] == int((power > 0).sum())
        assert isclose(
            geo["fraction"], np.sum(power * cos**2) / power.sum(), rel_tol=1e-9
        )
        assert isclose(geo["cosine"], cos[power > 0].mean(), rel_tol=1e-9)
        energy = {k: reduce_stems(power - v) for k, v in zip(p.CUBE, err, strict=True)}
        check_ratio(geo["values"], energy, power)
        count += assess(geo, subsets(energy), c["eligible"])
        outcome(c, y)
        for m in ("near", "far", "rival"):
            count += contrasts(c[m], y, m, c["eligible"])
    assert count == doc["results"]["tests"] == 1140


def test_independent_counts_signed_tests_and_geometry():
    if not (p.ROOT / "pivot-sluice.json").is_file():
        pytest.skip("private results not available")
    audit(p.ROOT)
