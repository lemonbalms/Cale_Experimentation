"""Independently restore worker order, verify masks and recompute every tail."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_anise as p


def endpoint(rows, i, z):
    truth = np.array(
        [ord(pair[z][-1 if i % 2 else 0]) - 33 for pair in p.words(i // 12, i // 4 % 3)]
    )

    def get(*path):
        values = []
        for row in rows:
            x = row
            for k in path:
                x = x[k]
            values.append(x[z::2])
        a = np.array([values[n % 3][n // 3] for n in range(96)])
        b, d = a[:, 1], a[:, 3]
        top = a[:, 5] == truth
        return np.column_stack(
            [
                b,
                d - b,
                top & (a[:, 7] > a[:, 8]),
                a[:, 4] - np.where(top, a[:, 8], a[:, 7]),
            ]
        )

    return get


def qualifies(rows, z, op, part, rot):
    j = ("ga", "ua", "gb", "ub", "a", "b", "span", "other").index(part)
    for row in rows:
        g = np.array(row[op]["diagnostics"][z]["gram"][j])
        if rot:
            if not rotation_passes([g[:3, :3]]):
                return False
        else:
            a, _, _, b, c = g.diagonal()
            if a <= 0 or min(b, c) < 0.95**2 * a or max(b, c) > 1.05**2 * a:
                return False
    return True


def numbers(get, arm, op):
    post = {
        k: get(op, "arms", arm, k)
        for k in ("ga", "ua", "gb", "ub", "a", "b", "span", "other", "clamp")
    }
    origin = get("native") if op == "cut" else get("start")
    sign = -1 if op == "cut" else 1
    d = {k: (v - origin) * sign for k, v in post.items() if k != "clamp"}
    d["half"] = d["span"] - (get("native") - get("start")) / 2 if not arm else d["span"]
    d["cue"] = sign * (post["span"] - post["other"])
    d["bypass"] = sign * (post["clamp"] - origin)
    d["through"] = sign * (post["span"] - post["clamp"])
    for k in "ab":
        d["pref" + k] = sign * (post["g" + k] - post["u" + k])
    return d, post


def movement(selected, native, test):
    x = native[:, 2] - test[:, 2]
    return {
        k: [int(sum(t == 1)), int(sum(t == -1))]
        for k, t in (("all", x), ("stress", x[selected]))
    }


def gather(d, log, jobs, lock, key, i):
    rows = [v["rows"][i] for v in jobs]
    data, gates = {}, {}
    for z, code in enumerate(p.GROUPING[i // 4 % 3]):
        get = endpoint(rows, i, z)
        native = get("native")
        f = d["frames"][key][code]
        picked = sorted(range(96), key=lambda t: native[t, 3])[:12]
        assert picked == lock["selected"][i][z]
        assert (
            f["stressWins"] == native[picked, 2].sum()
            and f["maxStressLead"] == native[picked[-1], 3]
        )
        ok = native[:, 2].sum() >= 80 and all(
            a[:, 2].sum() >= 17 and a[:, 3].sum() > 0 for a in np.split(native, 4)
        )
        assert f["eligible"] == ok and sum(f["wins"]) == native[:, 2].sum()
        geom = all(
            rotation_passes([g]) for t in log for g in t["rows"][i]["geometry"][z]
        )
        assert geom == f["U"]["matched"]
        e = sum(np.asarray(row["energy"])[z::2].sum(0) for row in rows)
        assert np.allclose(e, f["energy"]) and np.isclose(e[1] / e[0], f["share"])
        assert np.array_equal(f["value"], (native - get("start")).mean(0))
        for k in ("start", "liveR"):
            assert f["moves"][k] == movement(picked, native, get(k))
        for op in ("add", "cut"):
            estimates = []
            for j in range(5):
                est, post = numbers(get, j, op)
                estimates.append(est)
                for k, a in post.items():
                    assert f["moves"][op + "_" + k][j] == movement(picked, native, a)
            for k, v in estimates[0].items():
                assert np.array_equal(v.mean(0), f["stats"][op + "_" + k])
                needs = {
                    "half": ["span"],
                    "cue": ["span", "other"],
                    "bypass": ["span"],
                    "through": ["span"],
                    "prefa": ["ua", "ga"],
                    "prefb": ["ub", "gb"],
                }.get(k, [k])
                for h, j1, j2 in (("rot", 1, 2), ("peer", 3, 4)):
                    name = f"{code}_{h}_{op}_{k}"
                    allowed = bool(
                        ok
                        and geom
                        and all(qualifies(rows, z, op, x, h == "rot") for x in needs)
                    )
                    assert allowed == f["gates"][name]
                    gates[name] = allowed
                    for idx, label in enumerate(("B", "gap", "strict", "margin")):
                        data[name + "." + label] = np.column_stack(
                            [
                                v[:, idx],
                                estimates[j1][k][:, idx],
                                estimates[j2][k][:, idx],
                            ]
                        )
    return data, gates


@pytest.mark.skipif(
    not (p.ROOT / "pivot-anise.json").exists()
    and not any((p.ROOT / "pivot-573").glob("anise-*.json")),
    reason="private scores",
)
def test_paired_replay_scores():
    d = json.loads((p.ROOT / "pivot-anise.json").read_bytes())
    for path, h in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / path).read_bytes()).hexdigest() == h
    log, jobs = [
        [
            json.loads((p.ROOT / f"pivot-573/{k}-{j}.json").read_bytes())
            for j in range(3)
        ]
        for k in ("trace", "anise")
    ]
    lock = json.loads((p.ROOT / "pivot-573/strata.json").read_bytes())
    count = 0
    draws = np.random.default_rng(778573).multinomial(96, [1 / 96] * 96, 10000)
    for panel in (0, 1):
        for w, word in enumerate(("copy", "report")):
            pair = []
            for h, cue in enumerate(("first", "last")):
                key = f"{panel + 1}.{cue}.{word}"
                data, gates = {}, {}
                for bound in range(3):
                    e, m = gather(
                        d, log, jobs, lock, key, 12 * panel + 4 * bound + 2 * w + h
                    )
                    data.update(e)
                    gates.update(m)
                t = d["trials"][key]
                count += audit(data, gates, t)
                intervals(data, t, draws)
                pair.append((data, gates))
            t = d["trials"][f"{panel + 1}.diff.{word}"]
            names = [
                k
                for k in pair[0][0]
                if k.split(".")[0].split("_")[-1] in ("a", "b", "span")
                and k.split(".")[1] in ("B", "gap")
            ]
            e = {k: pair[1][0][k] - pair[0][0][k] for k in names}
            g = {k: v and pair[1][1][k] for k, v in pair[0][1].items()}
            count += audit(e, g, t)
            intervals(e, t, draws)
    assert count == d["tails"] == 67968
    for cue, table in d["words"].items():
        for k, val in table.items():
            votes = {
                t["verdict"][k]
                for label, t in d["trials"].items()
                if label.split(".")[1] == cue
            }
            assert val == (votes.pop() if len(votes) == 1 else 0)
    for cue, result in d["majority"].items():
        for code, passed in result.items():
            assert passed == all(
                d["words"][cue][f"{code}_{h}_{op}_{k}" + ".B"] < 0
                for h in ("rot", "peer")
                for op in ("add", "cut")
                for k in ("span", "through", "half")
            )
