"""Independent sign, factorial, flip and post-round dose checks."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_dill as p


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


def passes(rows, z, op, rot):
    names = (
        "xx",
        "xy",
        "yx",
        "yy",
        "Dfirst",
        "Bfirst",
        "Dlast",
        "Blast",
        "libD",
        "libB",
    )
    ok = {}
    for j, k in enumerate(names):
        good = True
        for r in rows:
            grams = r[op]["diagnostics"][z]["gram"]
            g = np.array(grams[j])
            ref = grams[(0, 3, 0, 3, 8, 8, 8, 8, 8, 8)[j]][0][0]
            a, _, _, b, c = g.diagonal()
            good &= ref > 0 and a > 0 and 0.95**2 * ref <= a <= 1.05**2 * ref
            if rot:
                good &= rotation_passes([g[:3, :3]])
            else:
                good &= min(b, c) >= 0.95**2 * a and max(b, c) <= 1.05**2 * a
        ok[k] = bool(good)
    for key, parts in {
        "bank": ["libD", "libB"],
        "first": ["Dfirst", "Bfirst"],
        "last": ["Dlast", "Blast"],
        "dirX": ["xx", "yx"],
        "dirY": ["xy", "yy"],
        "lenX": ["xx", "xy"],
        "lenY": ["yx", "yy"],
        "diag": ["xx", "yy"],
        "interaction": names[:4],
    }.items():
        ok[key] = all(ok[v] for v in parts)
    ok["bypass"] = ok["through"] = ok["bank"]
    return ok


def calc(post, base, sign):
    v = {k: (x - base) * sign for k, x in post.items() if not k.startswith("fix")}
    x, y, u, w = [post[c] for c in ("xx", "xy", "yx", "yy")]
    v.update(
        dirX=sign * (x - u),
        dirY=sign * (y - w),
        lenX=sign * (x - y),
        lenY=sign * (u - w),
        diag=sign * (x - w),
        interaction=sign * (x + w - u - y),
    )
    for cue in ("first", "last"):
        v[cue] = sign * (post["D" + cue] - post["B" + cue])
    v["bank"] = sign * (post["libD"] - post["libB"])
    v["bypass"] = sign * (post["fixD"] - post["fixB"])
    v["through"] = sign * (
        (post["libD"] - post["fixD"]) - (post["libB"] - post["fixB"])
    )
    return v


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
        assert np.array_equal(f["value"], (base - get("start")).mean(0))
        for op in ("add", "cut", "native"):
            checks = [passes(rows, z, op, t) for t in (True, False)]
            matrix = []
            for arm in range(5):
                post = {k: get(op, "arms", arm, k) for k in p.ARMS}
                for name, edited in post.items():
                    change = base[:, 2] - edited[:, 2]
                    assert f["moves"][op + "_" + name][arm] == [
                        sum(change > 0),
                        sum(change < 0),
                    ]
                matrix.append(
                    calc(
                        post,
                        get("start") if op == "add" else base,
                        -1 if op == "cut" else 1,
                    )
                )
            for fam, test, j1, j2 in (
                ("rot", checks[0], 1, 2),
                ("peer", checks[1], 3, 4),
            ):
                for name, arr in matrix[0].items():
                    tag = f"{c}_{fam}_{op}_{name}"
                    g[tag] = bool(original and geom and test[name])
                    for l, field in enumerate(("B", "gap", "strict", "margin")):
                        e[tag + "." + field] = np.column_stack(
                            [arr[:, l], matrix[j1][name][:, l], matrix[j2][name][:, l]]
                        )
            for side in "XY":
                tag = f"{c}_length_{op}_dom{side}"
                g[tag] = bool(
                    original and geom and all(x["interaction"] for x in checks)
                )
                for l, field in enumerate(("B", "gap")):
                    e[tag + "." + field] = np.column_stack(
                        [matrix[0][k][:, l] for k in ("dir" + side, "lenX", "lenY")]
                    )
        assert {k: v for k, v in g.items() if k.startswith(c + "_")} == f["gates"]
    return e, g


@pytest.mark.skipif(
    not (p.ROOT / "pivot-dill.json").exists()
    and not any((p.ROOT / "pivot-577").glob("dill-*.json")),
    reason="private measurements",
)
def test_all_crossed_trials():
    d = json.loads((p.ROOT / "pivot-dill.json").read_bytes())
    for k, v in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == v
    logs, jobs = [
        [
            json.loads((p.ROOT / f"pivot-577/{k}-{j}.json").read_bytes())
            for j in range(3)
        ]
        for k in ("trace", "dill")
    ]
    n = 0
    samples = np.random.default_rng(778577).multinomial(96, [1 / 96] * 96, 10000)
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
    assert n == d["tails"] == 99072
    for cue, table in d["words"].items():
        for k, val in table.items():
            votes = {
                t["verdict"][k]
                for label, t in d["trials"].items()
                if label.split(".")[1] == cue
            }
            assert val == (votes.pop() if len(votes) == 1 else 0)
