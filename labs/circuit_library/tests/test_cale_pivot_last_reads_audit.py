"""Rebuild all 2,152 contrasts from raw row pairs without the analysis reshape."""

import json
from math import comb, isclose

import numpy as np
import pytest

from experiments.cale import pivot_last_reads as p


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


def layout(jobs, context):
    y = np.empty((198, 192, 2, 2, 2, 2, 11))
    targets = np.empty(y.shape[1:-1], int)
    for block, panel, q, word, j in np.ndindex(2, 2, 2, 2, 3):
        loc = 16 * context + 8 * block + 4 * panel + 2 * word + q
        row = jobs[j]["rows"][loc]
        key = (slice(96 * block + j, 96 * (block + 1), 3), panel, q, slice(None), word)
        y[(slice(None), *key)] = np.reshape(row["scores"], (198, 32, 2, 11))
        targets[key] = np.asarray(row["ids"])[:, 0].reshape(32, 2)
    return y, targets


def outcomes(c, y, gold):
    pos = {k: i for i, k in enumerate(p.ARMS)}
    ids = y[..., 3]
    ties = y[..., 5] == y[..., 6]
    won = (ids == gold) & ~ties
    cases = {}
    for bg, lo, hi in [
        ("n", "native", "second"),
        ("f", "first", "joint"),
        ("j", "native", "joint"),
    ]:
        a, d = pos[lo], pos[hi]
        first = won[a]
        asym = first.sum(-1) == 1
        changes = (won != first).sum(-1)
        flipped = asym & (changes == 2)
        target = flipped[d]
        both = target[:96].any() and target[96:].any()
        for coord in np.argwhere(target).tolist():
            cases.setdefault(tuple(coord), []).append(bg)
        for k, counts in c["decisions"][bg].items():
            i = pos[k]
            same = (ids[i] == ids[d]) & ~ties[i] & ~ties[d]
            shared = target & flipped[i]
            keep = same.all(-1) & target
            exact = (ids[i] == ids[a, ..., ::-1]).all(-1) & ~(ties[a] | ties[i]).any(-1)
            expected = {
                "won": won[i].sum(),
                "lost": (first & ~won[i]).sum(),
                "gained": (won[i] & ~first).sum(),
                "asymmetric": asym.sum(),
                "oneChange": (asym & (changes[i] == 1)).sum(),
                "reverse": flipped[i].sum(),
                "shared": shared.sum(),
                "new": (flipped[i] & ~target).sum(),
                "exact": (exact & flipped[i]).sum(),
                "matched": keep.sum(),
                "same": same.sum(),
                "ties": ties[i].sum(),
                "stems": flipped[i].reshape(192, -1).any(-1).sum(),
                "byBlock": [flipped[i, :96].sum(), flipped[i, 96:].sum()],
                "matchedBlocks": [keep[:96].sum(), keep[96:].sum()],
                "reproduced": bool(
                    both
                    and np.array_equal(target, flipped[i])
                    and np.array_equal(target, keep)
                ),
            }
            for z, v in expected.items():
                assert counts[z] == v, (bg, k, z)
    for row in c["cases"]:
        ix = tuple(row["indices"])
        assert ord(row["target"]) - 33 == gold[ix][0] == gold[ix][1]
        assert cases.pop(ix) == row["which"]
        where = (slice(None), *ix)
        assert np.array_equal(ids[where], row["winners"])
        assert np.array_equal(ties[where], row["ties"])
        assert np.array_equal(won[where], row["wins"])
        scores = y[where]
        leads = scores[..., 0] - np.where(
            scores[..., 0] < scores[..., 5], scores[..., 5], scores[..., 6]
        )
        assert np.allclose(leads, row["lead"])
    assert not cases


def totals(x):
    return x.sum(axis=(1, 2, 3, 4))


def compare(row, values, den):
    assert row.keys() == values.keys()
    for key, value in values.items():
        assert isclose(
            value.sum() / den.sum(), row[key]["value"], rel_tol=1e-9, abs_tol=1e-10
        ), key


def contrasts(c, y, m):
    item = c[m]
    if m == "rival":
        rivals = y[..., 0, 9].copy()
        f = y[..., 0] - np.stack((rivals, y[..., 1, 10]), axis=-1)
        goal = y[0, ..., ::-1, 0] - np.stack(
            (y[0, ..., 1, 9], y[0, ..., 0, 10]), axis=-1
        )
    else:
        f = y[..., 0] - y[..., 1 if m == "near" else 2]
        goal = f[0, ..., ::-1]
    tab = dict(zip(p.ARMS, f, strict=True))
    n = tab["native"]
    j = tab["joint"]

    def drop(a, b):
        return totals(np.square(a - b))

    norm = drop(goal, n)
    travel = {k: norm - drop(goal, v) for k, v in tab.items() if "." not in k}
    dist = {
        k: drop(tab[k], j) for k in ("native", "H", "T", "Ju", "Jh", "sumH", "sumJ")
    }
    weight = {}
    for k in ("bank0", "bank1", "rescue7", "rescue6"):
        u = tab[k + "J"] - tab[k + "N"]
        dist[k] = drop(j - n, u)
        weight[k] = norm - drop(goal - n, u)
    for k, left, right in (("sumJ", "Ju", "T"), ("sumH", "Jh", "H")):
        dist[k + "Logit"] = drop(tab[left] + tab[right] - n, j)
    compare(item["values"], travel, norm)
    compare(item["weights"], weight, norm)
    compare(item["errors"], dist, dist["native"])
    count = 0
    for bg, a, b in (("n", n, tab["second"]), ("f", tab["first"], j)):
        full = drop(a, b)
        energy = {k: full - drop(tab[bg + "." + k], b) for k in p.ROUTES}
        series = item["paths"][bg]
        compare(series["values"], energy, full)
        if m == "rival":
            continue
        test = {}
        for k, v in energy.items():
            if k in ("m0", "m63"):
                continue
            if k.startswith("m"):
                opp = "m" + str(63 - int(k[1:]))
            elif k == "relay":
                opp = "direct"
            elif k == "direct":
                opp = "relay"
            elif k.startswith("off"):
                opp = "at" + k[3:]
            else:
                opp = "off" + k[2:]
            z = energy[opp]
            test[k] = {"half": v + v - full, "closed": full - z - z, "greater": v - z}
        count += assess(series, test, c["eligible"])
    if m == "rival":
        return 0
    h, t, l, s, st, u = [travel[k] for k in ("H", "T", "joint", "second", "ST", "Ju")]
    cut = weight["bank0"]
    saved = weight["rescue7"]
    groups = {
        "T": {
            "positive": h,
            "half": t + t - h,
            "key": t - travel["K"],
            "value": t - travel["V"],
        },
        "ST": {
            "positive": l,
            "half": st + st - l,
            "second": st - s,
            "tip": st - t,
            "stop": l - u - u,
            "larger": st - u,
        },
        "bank": {"positive": l, "half": l - cut - cut, "other": weight["bank1"] - cut},
        "rescue": {
            "deficit": l - cut,
            "half": saved + saved - l - cut,
            "other": saved - weight["rescue6"],
            "bankError": dist["bank0"] - dist["rescue7"],
            "otherError": dist["rescue6"] - dist["rescue7"],
        },
    }
    for k, left, right in (("sumJ", "Ju", "T"), ("sumH", "Jh", "H")):
        x, z, v = dist[left], dist[right], dist[k]
        w = dist["native"]
        groups[k] = {
            "lo": x - v,
            "hi": z - v,
            "tenth": w - 10 * v,
            "logit": dist[k + "Logit"] - v,
            "loUseful": w - x,
            "hiUseful": w - z,
            "loIncomplete": x,
            "hiIncomplete": z,
        }
    return count + assess(item, groups, c["eligible"])


def audit(root):
    report = json.loads((root / "pivot-last-reads.json").read_bytes())
    jobs = [
        json.loads((root / f"pivot-732/chain-{j}.json").read_bytes()) for j in range(3)
    ]
    count = 0
    for i, c in enumerate(report["contexts"]):
        y, targets = layout(jobs, i)
        outcomes(c, y, targets)
        for m in ("near", "far", "rival"):
            count += contrasts(c, y, m)
    assert count == report["results"]["tests"] == 2152


def test_validate_all_paths_independently():
    if not (p.ROOT / "pivot-last-reads.json").is_file():
        pytest.skip("private runs")
    audit(p.ROOT)
