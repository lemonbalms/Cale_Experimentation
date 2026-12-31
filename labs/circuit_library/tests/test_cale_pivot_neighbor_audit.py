"""Independent row-order and arithmetic audit, including all originally wrong rows."""

import json
import math

import numpy as np
import pytest

from experiments.cale import pivot_neighbor as p


def intersection(joint, only, closed):
    assert joint.shape == only.shape == closed.shape == (192, 2, 2, 2)
    return (joint & only & ~closed).sum((1, 2, 3))


def test_intersection_reduces_panel_cue_placement_and_keeps_each_stem():
    v = np.zeros((192, 2, 2, 2), bool)
    v[42, :, :, :] = True
    closed = v.copy()
    closed[42, 1, 0, :] = False
    actual = intersection(v, v, closed)
    assert actual.shape == (192,) and actual[42] == actual.sum() == 2


def verify_sign(vector, entry):
    pos = int(sum(z > 0 for z in vector))
    neg = int(sum(z < 0 for z in vector))
    prob = sum(math.comb(pos + neg, k) for k in range(neg + 1)) / 2 ** (pos + neg)
    halves = [sum(vector[:96]) / 96, sum(vector[96:]) / 96]
    assert (pos, neg) == (entry["positive"], entry["negative"])
    assert math.isclose(entry["p"], prob, rel_tol=1e-9)
    assert np.allclose(halves, entry["means"], rtol=1e-9, atol=1e-11)
    assert entry["pass"] == bool(min(halves) > 0 and prob < 0.025 / 4096)


def audit(root, ctx, result, paths):
    names = p.DIRECT + (p.PATHS[2:] if paths else ())
    totals = np.zeros((2, len(names), 192))
    bits = np.zeros((len(names), 192, 2, 2, 2), bool)
    correct = np.zeros((len(names), 192, 2, 2, 2, 2), bool)
    power = np.zeros(2)
    exact = np.zeros(len(names), int)
    ids = []
    for job in range(3):
        folder = root / f"pivot-{706 + ctx}"
        clean = json.loads((folder / f"prefix-{job}.json").read_bytes())["rows"]
        if paths:
            edit = json.loads((folder / f"trace-{job}.json").read_bytes())["rows"]
        for block in (0, 1):
            for panel, code in enumerate((0, 2)):
                for q in (0, 1):
                    first = block * 12 + code * 4 + q
                    for z in range(64):
                        k = 96 * block + 3 * (z // 2) + job
                        rows = []
                        for w in range(2):
                            i = first + 2 * w
                            values = [record[z] for record in clean[i]["scores"]]
                            if paths:
                                values.extend(row[z] for row in edit[i]["scores"][2:])
                            rows.append(values)
                        y = np.array(rows)
                        target = clean[first]["ids"][z][0]
                        ok = (y[..., 3] == target) & (y[..., 5] > y[..., 6])
                        correct[:, k, panel, q, z % 2] = ok.T
                        exchanged = (
                            (ok[0] != ok[1]) & (ok[0] != ok[0, 0]) & (ok[1] != ok[1, 0])
                        )
                        bits[:, k, panel, q, z % 2] = exchanged
                        if ok[0, 0] != ok[1, 0]:
                            ids.append((k, code, q, z % 2))
                        unique = (y[..., 5] > y[..., 6]).all(0)
                        swapped = (y[..., 3] == y[::-1, :1, 3]).all(0)
                        exact += exchanged & unique & unique[0] & swapped
                        for col in (1, 2):
                            m = y[..., 0] - y[..., col]
                            delta = m[1, 0] - m[0, 0]
                            u = m[0] - m[0, 0]
                            v = m[1] - m[1, 0]
                            power[col - 1] += 2 * delta**2
                            totals[col - 1, :, k] += 2 * delta * (u - v) - u * u - v * v
    assert sorted(ids) == [tuple(case["indices"]) for case in result["examples"]]
    orig = correct[0]
    main = result["main"]
    flips = bits.sum((2, 3, 4))
    joint = names.index("late")
    for n, label in enumerate(names):
        a = main["arms"][label]
        assert a["reverse"] == int(flips[n].sum()) and a["exact"] == int(exact[n])
        assert a["won"] == int(correct[n].sum())
        assert a["lost"] == int((orig & ~correct[n]).sum())
        assert a["gained"] == int((~orig & correct[n]).sum())
        for i, key in enumerate(("near", "far")):
            assert math.isclose(
                totals[i, n].sum() / power[i],
                a[key]["transfer"]["value"],
                rel_tol=1e-9,
                abs_tol=1e-10,
            )
        if label in main["controls"]:
            verify_sign(flips[joint] - flips[n], main["controls"][label])
    for key, cut in main["cuts"].items():
        a = names.index(key + ".only")
        b = names.index(key + ".closed")
        both = intersection(bits[joint], bits[a], bits[b])
        assert both.sum() == cut["both"]
        test = cut["decision"]["tests"]
        verify_sign(2 * both - flips[joint], test["jointMajority"])
        verify_sign(2 * (flips[a] - flips[b]) - flips[joint], test["netMajority"])
        for i, kind in enumerate(("near", "far")):
            test = cut[kind]["tests"]
            u, v, e = totals[i, [a, b, joint]]
            for term, x in (
                ("late", e),
                ("only", u + u - e),
                ("closed", e - v - v),
                ("contrast", u - v),
            ):
                verify_sign(x, test[term])


def test_zero_and_negative_blocks_cannot_count_as_a_pass():
    sample = [0] * 192
    assert (
        verify_sign(
            sample, dict(positive=0, negative=0, p=1, means=[0, 0], **{"pass": False})
        )
        is None
    )
    with pytest.raises(AssertionError):
        verify_sign(
            sample, dict(positive=0, negative=0, p=1, means=[0, 0], **{"pass": True})
        )


@pytest.mark.parametrize("context", [0, 1])
def test_independently_recount_every_unrestricted_and_interrupted_pair(context):
    final = p.ROOT / "pivot-neighbor.json"
    interim = p.ROOT / f"pivot-neighbor-{context}-direct.json"
    if final.exists():
        report = json.loads(final.read_bytes())["contexts"][context]
        audit(p.ROOT, context, report, True)
    elif interim.exists():
        audit(p.ROOT, context, json.loads(interim.read_bytes()), False)
    else:
        pytest.skip("private scores not present")


def test_sign_denominator_does_not_wrap_with_192_numpy_integers():
    verify_sign(
        np.ones(192, dtype=np.int64),
        {"positive": 192, "negative": 0, "p": 2**-192, "means": [1, 1], "pass": True},
    )
