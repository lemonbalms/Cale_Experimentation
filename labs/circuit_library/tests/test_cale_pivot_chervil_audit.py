"""Independent sign, product, flip and post-round dose checks."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_chervil as p


def reconstruct(rows, i, z):
    answers = np.array(
        [ord(pair[z][-1 if i % 2 else 0]) - 33 for pair in p.words(i // 8, i // 4 % 2)]
    )

    def get(*path):
        worker = []
        for row in rows:
            x = row
            for k in path:
                x = x[k]
            worker.append(x[z::2])
        a = np.asarray([worker[n % 3][n // 3] for n in range(96)])
        b, d = a[:, 1], a[:, 3]
        top = a[:, 5] == answers
        return np.column_stack(
            [
                b,
                d - b,
                top & (a[:, 7] > a[:, 8]),
                a[:, 4] - np.where(top, a[:, 8], a[:, 7]),
            ]
        )

    return get


def passes(rows, z, rot):
    ok = {}
    for key, names in (("host", ["D", "B"]), ("peer", ["D", "B"])):
        for j, k in enumerate(names):
            good = True
            for r in rows:
                grams = r[key][z]["gram"]
                g = np.array(grams[j])
                ref = grams[0][0][0]
                a, _, _, b, c = g.diagonal()
                good &= ref > 0 and a > 0 and 0.95**2 * ref <= a <= 1.05**2 * ref
                if rot:
                    good &= rotation_passes([g[:3, :3]])
                else:
                    good &= min(b, c) >= 0.95**2 * a and max(b, c) <= 1.05**2 * a
            ok[key + k] = bool(good)
    for k in p.CELLS:
        ok[k] = ok["hostD"] and ok["hostB"]
        if k not in ("HH", "HZ", "ZH", "cutA_H", "cutB_H"):
            ok[k] &= ok["peerD"] and ok["peerB"]
    for k, (a, b) in p.DIFS.items():
        ok[k] = ok[a] and ok[b]
    return ok


def bf(x):
    # IEEE ties-to-even for normal-range values without using GPU arithmetic.
    frac, exp = np.frexp(x)
    return np.ldexp(np.rint(frac * 256), exp - 8)


def products(row, letter):
    recorded = row["products"][letter]
    h, o = np.asarray(row["base"])
    x, y = np.asarray(recorded["operands"])

    def prod(f):
        return bf(f[0] * f[1])

    a, b, c, d = [prod(f) for f in (h, o, x, y)]
    ch, co = c - a, d - b
    expected = {"abs": d, "base": bf(b + ch)}
    diff = {"H": ch, "O": co, "Z": np.zeros_like(ch)}
    for k in ("HH", "OH", "HO", "OO", "HZ", "ZH", "OZ", "ZO"):
        expected[k] = bf(a + np.column_stack([diff[k[0]][:, 0], diff[k[1]][:, 1]]))
    for tag, mask in [("g", [True, False]), ("u", [False, True]), ("gu", [True, True])]:
        m = np.array(mask)[:, None, None]
        level = np.where(m, o, h)
        inc = np.where(m, y - o, x - h)
        expected[tag + "Base"] = bf(a + (prod(bf(level + (x - h))) - prod(level)))
        expected[tag + "Step"] = prod(bf(h + inc))
    for k, val in expected.items():
        assert np.array_equal(recorded["mid"][k], val), k
    return expected


def calc(post):
    v = {k: post[k + "D"] - post[k + "B"] for k in p.CELLS}
    for k, (a, b) in p.DIFS.items():
        v[k] = (post[a + "D"] - post[b + "D"]) - (post[a + "B"] - post[b + "B"])
    return v


def reader_check(rows, f, z, contrast, i):
    delta = []
    for row in rows:
        x, y = products(row, "D"), products(row, "B")
        delta.append({k: x[k] - y[k] for k in x})
    for name, value in f["products"].items():
        assert np.array_equal(value, np.vstack([r[name][z::2] for r in delta]).mean(0))
    labels = [seq[z][(i % 2) * 5] for seq in p.words(i // 8, i // 4 % 2)]
    for j, key in enumerate(("reader", "gate", "up", "pair223", "constant")):
        counts = [0] * 4
        for t in range(96):
            worker, k = t % 3, 2 * (t // 3) + z
            y = 1 if j == 4 else rows[worker]["prediction"][k][j]
            positive = y > 0 if j == 3 else y < 0
            counts[0] += int(y * delta[worker]["HH"][k, int(j != 3)] > 0)
            counts[1] += int(
                y != 0 and contrast[t] != 0 and positive == (contrast[t] > 0)
            )
            counts[2] += int(y != 0 and positive == (labels[t] == "B"))
            counts[3] += int(y == 0)
        assert counts == [
            f["reader"][key][a] for a in ("product", "logit", "label", "zero")
        ]


def rebuild(jobs, logs, d, key, i):
    e, g = {}, {}
    rows = [v["rows"][i] for v in jobs]
    for z, c in enumerate(p.GROUPING[i // 4 % 2]):
        get = reconstruct(rows, i, z)
        f = d["frames"][key][c]
        base = get("baseline")
        original = base[:, 2].sum() >= 80 and all(
            t[:, 2].sum() >= 17 and t[:, 3].sum() > 0 for t in np.split(base, 4)
        )
        geom = all(
            rotation_passes([gram])
            for j in logs
            for gram in j["rows"][i]["geometry"][z]
        )
        assert f["eligible"] == original and f["U"]["matched"] == geom
        assert sum(f["wins"]) == base[:, 2].sum()
        assert np.array_equal(f["live"], (base - get("liveR")).mean(0))
        matrix = []
        for arm in range(5):
            post = {k: get("arms", arm, k) for k in p.ARMS}
            for name, edited in post.items():
                change = base[:, 2] - edited[:, 2]
                assert f["moves"][name][arm] == [sum(change > 0), sum(change < 0)]
            matrix.append(calc(post))
        reader_check(rows, f, z, matrix[0]["HH"][:, 0], i)
        for fam, j1, j2 in (("rot", 1, 2), ("peer", 3, 4)):
            test = passes(rows, z, fam == "rot")
            for name, arr in matrix[0].items():
                tag = f"{c}_{fam}_{name}"
                g[tag] = bool(original and geom and test[name])
                for l, field in enumerate(("B", "gap", "strict", "margin")):
                    e[tag + "." + field] = np.column_stack(
                        [arr[:, l], matrix[j1][name][:, l], matrix[j2][name][:, l]]
                    )
        assert {k: v for k, v in g.items() if k.startswith(c + "_")} == f["gates"]
    return e, g


@pytest.mark.skipif(
    not (p.ROOT / "pivot-chervil.json").exists()
    and not any((p.ROOT / "pivot-585").glob("chervil-*.json")),
    reason="private measurements",
)
def test_all_crossed_trials():
    d = json.loads((p.ROOT / "pivot-chervil.json").read_bytes())
    for k, v in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == v
    logs, jobs = [
        [
            json.loads((p.ROOT / f"pivot-585/{k}-{j}.json").read_bytes())
            for j in range(3)
        ]
        for k in ("trace", "chervil")
    ]
    n = 0
    samples = np.random.default_rng(778585).multinomial(96, [1 / 96] * 96, 10000)
    for panel in (0, 1):
        for j, label in enumerate(
            ("first.copy", "last.copy", "first.report", "last.report")
        ):
            key = f"{panel + 1}.{label}"
            e, g = {}, {}
            for b in (0, 1):
                data, allowed = rebuild(jobs, logs, d, key, 8 * panel + 4 * b + j)
                e.update(data)
                g.update(allowed)
            trial = d["trials"][key]
            n += audit(e, g, trial)
            intervals(e, trial, samples)
    assert n == d["tails"] == 70656
    for cue, table in d["words"].items():
        for k, val in table.items():
            votes = {
                t["verdict"][k]
                for label, t in d["trials"].items()
                if label.split(".")[1] == cue
            }
            assert val == (votes.pop() if len(votes) == 1 else 0)
