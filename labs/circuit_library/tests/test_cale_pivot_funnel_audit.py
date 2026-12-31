"""Recount all 920 directional tests independently from raw job/row order."""

import json
from math import comb, isclose

import numpy as np
import pytest

from experiments.cale import pivot_funnel as p


def compare_sign(x, entry):
    assert len(x) == 192
    positive = sum(int(a > 0) for a in x)
    negative = sum(int(a < 0) for a in x)
    n = positive + negative
    prob = sum(comb(n, z) for z in range(negative + 1)) / (2**n)
    blocks = [sum(x[:96]) / 96, sum(x[96:]) / 96]
    assert (positive, negative) == (entry["positive"], entry["negative"])
    assert isclose(entry["p"], prob, rel_tol=1e-9)
    assert np.allclose(blocks, entry["means"], rtol=1e-9, atol=1e-11)
    assert entry["pass"] == bool(prob < 0.025 / 4096 and min(blocks) > 0)


def equations(energy, err, tests):
    verified = set()

    def check(k, **data):
        assert set(tests[k]) == set(data)
        for j, x in data.items():
            compare_sign(x, tests[k][j])
            verified.add((k, j))

    l, r = energy["source"], energy["rest"]
    for k, other in (
        ("1", "23"),
        ("2", "13"),
        ("3", "12"),
        ("12", "3"),
        ("13", "2"),
        ("23", "1"),
        ("123", ""),
    ):
        v = energy["p" + k]
        check(
            "p" + k,
            positive=r,
            half=v + v - r,
            complement=v - energy["p" + other] if other else v,
            control=v - energy["c" + k],
            **({"leaveOut": r - 2 * energy["residue"]} if not other else {}),
        )
    for k in ("1", "2", "3", "123"):
        x, z = energy["a" + k], energy["b" + k]
        check(
            "a" + k,
            positive=r,
            half=2 * x - r,
            other=x - z,
            control=x - energy["u" + k],
        )
        check(
            "b" + k,
            positive=r,
            half=2 * z - r,
            other=z - x,
            control=z - energy["v" + k],
        )
    h = energy["p123"]
    close = {"positive": l, "half": 2 * h - l, "stop": l - 2 * energy["pOff"]}
    check("closure", **close)
    a, z = energy["pairOnly"], energy["pairStop"]
    check("serial", **close, send=2 * a - h, interrupt=h - 2 * z, above=a - z)
    select = {}
    for i in (37, 38, 39):
        for m in ("Att", "Mlp"):
            k = str(i) + m
            a, z = energy[k + "Only"], energy[k + "Stop"]
            parts = {"positive": l, "only": 2 * a - l, "stop": l - 2 * z, "more": a - z}
            check(k, **parts)
            if k == "38Att":
                select.update(parts)
            else:
                select["over" + k] = energy["38AttOnly"] - a
                select["under" + k] = z - energy["38AttStop"]
    check("selective", **select)
    for i in (38, 39):
        x = err[f"sum{i}"] - err[f"sum{i - 1}"]
        check("more" + str(i), delta=x)
        check("less" + str(i), delta=-x)
    assert verified == {(k, j) for k, row in tests.items() for j in row}
    return len(verified)


def decisions(labels, flags, ctx):
    for s in ("late", "markers"):

        def flip(key, s=s):
            return flags[labels.index(s + "." + key)]

        common = flip("source")
        mass = common.sum(1)
        v = {}
        for k in ("37Att", "37Mlp", "38Att", "38Mlp", "39Att", "39Mlp", "pair"):
            passed = common & flip(k + "Only") & ~flip(k + "Stop")
            row = ctx["decisions"][s + "." + k + "Only"]
            assert row["mediated"] == int(passed.sum())
            assert row["blocks"] == [int(passed[:96].sum()), int(passed[96:].sum())]
            v[k] = passed.sum(1)
        conditions = {"majority": 2 * v["38Att"] - mass}
        for k, other in v.items():
            if k not in ("38Att", "pair"):
                conditions["over" + k] = v["38Att"] - other
        obs = ctx["overlap"][s]
        for k, x in conditions.items():
            compare_sign(x, obs["tests"]["38Att"][k])
        both = mass[:96].sum() > 0 and mass[96:].sum() > 0
        missed = common & (flip("38AttStop") | ~flip("38MlpStop"))
        assert obs["bothBlocks"] == bool(both)
        assert obs["pattern"] == bool(ctx["eligible"] and both and not missed.any())
    return 12


def record(c, y, names, expected):
    s = c["source"]
    assert c["letters"] == expected and c["target"] == expected[c["indices"][2] * 5]
    n = y[0]
    source = y[names.index(s + ".source")]
    correct = ord(c["target"]) - 33
    exact = bool(
        (n[:, 5] > n[:, 6]).all()
        and (source[:, 5] > source[:, 6]).all()
        and (n[:, 3] == source[::-1, 3]).all()
    )
    assert c["exact"] == exact
    rival = int(n[0, 3] == correct and n[0, 5] > n[0, 6])
    if exact:
        assert c["competitor"] == n[rival, 3]
    for k in c["winners"]:
        a = y[names.index("native" if k == "native" else s + "." + k)]
        assert c["winners"][k] == a[:, 3].tolist()
        assert c["wins"][k] == ((a[:, 3] == correct) & (a[:, 5] > a[:, 6])).tolist()
        assert c["ties"][k] == (a[:, 5] == a[:, 6]).tolist()
        if exact:
            assert c["nativeGap"][k] == (a[:, 0] - a[:, 9 + rival]).tolist()
            assert np.allclose(
                c["highGap"][k], a[:, 11] - a[:, 14 + rival], rtol=1e-9, atol=1e-10
            )
    if exact:
        for key in ("nativeGap", "highGap"):
            a = c[key]
            assert np.allclose(
                a["arithmetic"],
                np.add(a["all"], a["allOff"]) - a["native"],
                rtol=1e-9,
                atol=1e-8,
            )
    else:
        assert "nativeGap" not in c and "highGap" not in c


def add_row(y, label):
    # y has all conditions x 2 wordings x 16 scores.
    win = (y[..., 3] == label) & (y[..., 5] > y[..., 6])
    flips = (win != win[0]).all(1) & (win[0].sum() == 1)
    strict = (
        flips
        & (y[..., 3] == y[0, ::-1, 3]).all(1)
        & (y[..., 5] > y[..., 6]).all(1)
        & (y[0, :, 5] > y[0, :, 6]).all()
    )
    meta = np.stack(
        [
            win.sum(1),
            (win & ~win[0]).sum(1),
            (~win & win[0]).sum(1),
            flips,
            strict,
            (y[..., 5] == y[..., 6]).sum(1),
        ],
        axis=1,
    )
    return meta, flips


def test_tie_is_neither_single_winner_nor_strict_transfer():
    z = np.zeros((2, 2, 16))
    z[:, :, 5] = 1
    z[0, :, 3] = [42, 47]
    z[1, :, 3] = [47, 42]
    assert add_row(z, 42)[0][1, 4] == 1
    z[1, 0, 6] = 1
    assert add_row(z, 42)[0][1, 3:].tolist() == [1, 0, 1]


def audit(root):
    doc = json.loads((root / "pivot-funnel.json").read_bytes())
    names = doc["arms"]
    assert names == list(p.ARMS)
    n = len(names)
    records = {
        (idx, c["source"], *c["indices"]): c
        for idx, cases in enumerate(
            [doc["contexts"][0]["cases"], doc["contexts"][1]["cases"], doc["replay"]]
        )
        for c in cases
    }
    den = np.zeros((2, 3, 192))
    sums = np.zeros((2, 3, n, 192))
    errors = np.zeros_like(sums)
    baseline = np.zeros((2, 3, 2, 192))
    output_err = np.zeros_like(baseline)
    totals = np.zeros((2, n, 6), int)
    switches = np.zeros((2, n, 192, 8), bool)
    for j in range(3):
        rows = json.loads((root / f"pivot-720/chain-{j}.json").read_bytes())["rows"]
        for ctx in range(3):
            old = ctx == 2
            lookup = list(p.OLD) if old else names
            part = p.prev.Panel(1) if old else p.Panel(ctx)
            for block, panel, q in np.ndindex(2, 2, 1 if old else 2):
                cue = 1 if old else q
                u = (
                    32 + 4 * block + 2 * panel
                    if old
                    else ctx * 16 + block * 8 + panel * 4 + q
                )
                words = part.words(12 * block + panel * 8 + cue)
                v = np.stack(
                    [rows[u]["scores"], rows[u + (1 if old else 2)]["scores"]], axis=2
                )
                for col in range(64):
                    y = v[:, col]
                    st = 3 * (col // 2) + j
                    number = block * 96 + st
                    place = col % 2
                    target = rows[u]["ids"][col][0]
                    data, flip = add_row(y, target)
                    for s in ("late",) if old else ("late", "markers"):
                        if flip[lookup.index(s + ".source")]:
                            c = records.pop((ctx, s, number, panel, cue, place))
                            record(c, y, lookup, words[st][place])
                    if old:
                        continue
                    totals[ctx] += data
                    switches[ctx, :, number, 4 * panel + cue * 2 + place] = flip
                    for m, k in enumerate((1, 2, 9)):
                        for w in range(2):
                            pos = k + w if m == 2 else k
                            z = y[:, w, 0] - y[:, w, pos]
                            goal = y[0, 1 - w, 0] - y[0, 1 - w, pos]
                            d = (goal - z[0]) ** 2
                            den[ctx, m, number] += d
                            sums[ctx, m, :, number] += d - (z - goal) ** 2
                            for si, s in enumerate(("late.", "markers.")):
                                i = lookup.index(s + "source")
                                last = i + (n - 1) // 2
                                baseline[ctx, m, si, number] += (z[i] - z[0]) ** 2
                                errors[ctx, m, i:last, number] += (
                                    z[i:last] - z[i]
                                ) ** 2
                                output_err[ctx, m, si, number] += (
                                    z[lookup.index(s + "all")]
                                    + z[lookup.index(s + "allOff")]
                                    - z[0]
                                    - z[i]
                                ) ** 2
    assert not records
    checked = 0
    for idx, ctx in enumerate(doc["contexts"]):
        for i, key in enumerate(names):
            d = ctx["decisions"][key]
            assert totals[idx, i].tolist() == [
                d[k] for k in ("won", "gained", "lost", "reverse", "exact", "ties")
            ]
            if i:
                sidx = names.index(key.split(".")[0] + ".source")
                assert d["shared"] == int(
                    (switches[idx, i] & switches[idx, sidx]).sum()
                )
        checked += decisions(names, switches[idx], ctx)
        for m, metric in enumerate(("near", "far", "rival")):
            for si, s in enumerate(("late", "markers")):
                v = ctx[metric]["bySource"][s]
                raw = {k: sums[idx, m, names.index(s + "." + k)] for k in v["values"]}
                err = {
                    k: (
                        output_err[idx, m, si]
                        if k == "arithmetic"
                        else errors[idx, m, names.index(s + "." + k)]
                    )
                    for k in v["errors"]
                }
                for k, x in raw.items():
                    assert isclose(
                        x.sum() / den[idx, m].sum(),
                        v["values"][k]["value"],
                        rel_tol=1e-9,
                    )
                for k, x in err.items():
                    assert isclose(
                        x.sum() / baseline[idx, m, si].sum(),
                        v["errors"][k]["value"],
                        rel_tol=1e-9,
                    )
                if m < 2:
                    checked += equations(raw, err, v["tests"])
    assert checked == doc["count"] == 920


def test_independent_signs_ranks_and_selected_margins():
    if not (p.ROOT / "pivot-funnel.json").is_file():
        pytest.skip("private scores absent")
    audit(p.ROOT)
