"""Independent sign, Shapley, flip and post-round dose checks."""

import hashlib
import itertools
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_caper as p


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
    for key, names in (("paths", p.WRITES), ("host", ["D", "B"]), ("peer", ["D", "B"])):
        for j, k in enumerate(names):
            good = True
            for r in rows:
                grams = r[key][z]["gram"]
                g = np.array(grams[j])
                ref = grams[j if key == "paths" else 0][0][0]
                a, _, _, b, c = g.diagonal()
                good &= ref > 0 and a > 0 and 0.95**2 * ref <= a <= 1.05**2 * ref
                if rot:
                    good &= rotation_passes([g[:3, :3]])
                else:
                    good &= min(b, c) >= 0.95**2 * a and max(b, c) <= 1.05**2 * a
            ok[k if key == "paths" else key + k] = bool(good)
    for k in p.SWAPS:
        ok[k] = ok["hostD"] and ok["hostB"]
        if k in ("gate", "up", "both"):
            ok[k] &= ok["peerD"] and ok["peerB"]
    for k, (a, b) in p.DIFS.items():
        ok[k] = ok[a] and ok[b]
    return ok


def audit_shares(rows, z, expected):
    x = (
        np.stack([r["coords"] for r in rows])[:, :, z::2]
        .transpose(1, 0, 2, 3)
        .reshape(7, -1)
    )
    x = np.vstack([np.zeros_like(x[0]), x])
    phi = np.zeros_like(x[:3])
    for order in itertools.permutations(range(3)):
        i = 0
        for j in order:
            n = i + 2 ** (2 - j)
            phi[j] += (x[n] - x[i]) / 6
            i = n
    assert np.allclose(phi.sum(0), x[-1], atol=1e-12, rtol=1e-12)
    assert np.allclose(
        phi @ x[-1] / (x[-1] @ x[-1]),
        [expected[k] for k in "AMT"],
        rtol=1e-10,
        atol=1e-12,
    )


def calc(post, base):
    v = {k: post[k] - base for k in p.WRITES}
    for key in p.SWAPS:
        v[key] = post[key + "D"] - post[key + "B"]
    for key, mask in zip("AMT", ("011", "101", "110"), strict=True):
        v["need" + key] = post["111"] - post[mask]
    for key in ("gate", "up", "both", "scale", "gain", "outer", "late"):
        v[key + "Only"] = v[key] - v["own"]
    v["extraGate"] = v["both"] - v["up"]
    v["extraUp"] = v["both"] - v["gate"]
    v["other"] = v["full"] - v["own"]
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
        audit_shares(rows, z, f["shares"])
        matrix = []
        for arm in range(5):
            post = {k: get("arms", arm, k) for k in p.ARMS}
            for name, edited in post.items():
                change = base[:, 2] - edited[:, 2]
                assert f["moves"][name][arm] == [sum(change > 0), sum(change < 0)]
            matrix.append(calc(post, get("start")))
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
    not (p.ROOT / "pivot-caper.json").exists()
    and not any((p.ROOT / "pivot-581").glob("caper-*.json")),
    reason="private measurements",
)
def test_all_crossed_trials():
    d = json.loads((p.ROOT / "pivot-caper.json").read_bytes())
    for k, v in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == v
    logs, jobs = [
        [
            json.loads((p.ROOT / f"pivot-581/{k}-{j}.json").read_bytes())
            for j in range(3)
        ]
        for k in ("trace", "caper")
    ]
    n = 0
    samples = np.random.default_rng(778581).multinomial(96, [1 / 96] * 96, 10000)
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
    assert n == d["tails"] == 44544
    for cue, table in d["words"].items():
        for k, val in table.items():
            votes = {
                t["verdict"][k]
                for label, t in d["trials"].items()
                if label.split(".")[1] == cue
            }
            assert val == (votes.pop() if len(votes) == 1 else 0)
