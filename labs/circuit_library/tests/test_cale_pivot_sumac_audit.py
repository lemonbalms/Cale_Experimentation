"""Rebuild all signs and paired intervals directly from interleaved worker rows."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_sumac as p


def unpack(rows, i, z):
    ids = np.array(
        [ord(pair[z][-1 if i % 2 else 0]) - 33 for pair in p.words(i // 12, i // 4 % 3)]
    )

    def get(*path):
        values = []
        for row in rows:
            v = row
            for k in path:
                v = v[k]
            values.append(v[z::2])
        raw = np.empty((96, 9))
        for j, v in enumerate(values):
            raw[j::3] = v
        b, d = raw[:, 1], raw[:, 3]
        top = raw[:, 5] == ids
        return np.array(
            [
                b,
                d,
                d - b,
                top & (raw[:, 7] > raw[:, 8]),
                raw[:, 4] - raw[np.arange(96), 7 + top.astype(int)],
            ]
        )

    return get


def direct(get, g):
    k = ["ref", "U.plus", "U.minus", "ref", "ref"][g]
    src = get("start", k)
    ref = get("live", k)
    d = {"live": ref - get("live", "rest"), "value": ref - src}
    both = get("arms", g, "ab")
    for s, t in ("ab", "ba"):
        a, b = get("arms", g, s), get("arms", g, t)
        gate, up = get("arms", g, "g" + s), get("arms", g, "u" + s)
        d[s] = a - src
        d[s + "After"] = both - b
        d["g" + s] = gate - src
        d["u" + s] = up - src
        d["gateAfter" + s] = a - up
        d["upAfter" + s] = a - gate
        d["product" + s] = a + src - up - gate
        d["pref" + s] = gate - up
    d["ab"] = both - src
    d["aMinusB"] = get("arms", g, "a") - get("arms", g, "b")
    d["interact"] = src + both - a - b
    for s in ("a", "b", "ab"):
        d["hold" + s] = ref - get("arms", g, "hold" + s)
    for op in p.ALTER:
        d["native_" + op] = ref - get("arms", g, op, 1)
        d[op] = d["native_" + op] + get("arms", g, op, 0) - src
    d["offInteraction"] = d["offab"] - d["offa"] - d["offb"]
    return d


def build(d, logs, jobs, name, i):
    rows = [j["rows"][i] for j in jobs]
    data = {}
    for z, code in enumerate(p.GROUPING[i // 4 % 3]):
        get = unpack(rows, i, z)
        base = get("live", "ref")
        raw = base[4]
        ok = bool(
            (raw > 0).sum() >= 80
            and all((v > 0).sum() >= 17 and v.sum() > 0 for v in np.split(raw, 4))
        )
        geo = all(
            rotation_passes([m]) for log in logs for m in log["rows"][i]["geometry"][z]
        )
        f = d["frames"][name][code]
        assert ok == f["eligible"] and geo == f["geometry"]["matched"]
        assert np.array_equal(base.mean(1), f["live"]["ref"])
        for op in p.ALTER:
            diff = base[3] - get("arms", 0, op, 1)[3]
            assert f["flips"][op] == [sum(diff > 0), sum(diff < 0)]
        results = [direct(get, g) for g in range(5)]
        data[code] = {}
        for effect in results[0]:
            native = effect.startswith("native_")
            for family, ids in [("peer", (0, 3, 4)), ("rot", (0, 1, 2))]:
                if (native and family == "rot") or (
                    family == "peer" and effect in ("live", "value")
                ):
                    continue
                allow = geo and ok
                if native:
                    k = effect.removeprefix("native_")
                    a, b, c = (row[k] for row in rows[0]["norms"])
                    assert d["ratios"][k] == [b / a, c / a]
                    allow &= min(b, c) >= 0.95 * a and max(b, c) <= 1.05 * a
                label = family + "_" + effect
                assert f["gates"][code + "_" + label] == allow
                for j, t in enumerate(("B", "D", "gap", "strict", "margin")):
                    data[code][(label, t)] = (
                        allow,
                        np.column_stack([results[g][effect][j] for g in ids]),
                    )
    return data


def verify(trial, data, pairs, samples):
    effects, gates = {}, {}
    for code, group in data.items():
        for (label, field), (ok, v) in group.items():
            gates[code + "_" + label] = ok
            effects[code + "_" + label + "." + field] = v
    for code, a, b in pairs:
        for (label, field), (ok, v) in a.items():
            if label.split("_", 1)[1] not in p.COMPARE or field not in ("B", "gap"):
                continue
            allowed, w = b[label, field]
            gates[code + "_" + label] = ok and allowed
            effects[code + "_" + label + "." + field] = v - w
    n = audit(effects, gates, trial)
    intervals(effects, trial, samples)
    return n


@pytest.mark.skipif(
    not (p.ROOT / "pivot-sumac.json").exists()
    and not any((p.ROOT / "pivot-569").glob("sumac-*.json")),
    reason="requires private measurements",
)
def test_all_predeclared_comparisons_and_gates():
    d = json.loads((p.ROOT / "pivot-sumac.json").read_bytes())
    for k, v in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == v
    logs, jobs = [
        [
            json.loads((p.ROOT / f"pivot-569/{k}-{i}.json").read_bytes())
            for i in range(3)
        ]
        for k in ("trace", "sumac")
    ]
    samples = np.random.default_rng(778569).multinomial(96, [1 / 96] * 96, 10000)
    count = 0
    for panel in range(2):
        for w, word in enumerate(("copy", "report")):
            cues = []
            for h, cue in enumerate(("first", "last")):
                key = f"{panel + 1}.{cue}.{word}"
                data = {}
                for bound in range(3):
                    data.update(
                        build(d, logs, jobs, key, 12 * panel + 4 * bound + 2 * w + h)
                    )
                count += verify(
                    d["trials"][key],
                    data,
                    [(a + "-" + b, data[a], data[b]) for a, b in p.PAIRS],
                    samples,
                )
                cues.append(data)
            count += verify(
                d["trials"][f"{panel + 1}.diff.{word}"],
                {},
                [(k, cues[1][k], cues[0][k]) for k in p.CODES],
                samples,
            )
    assert count == d["tails"] == 120000
    for cue, results in d["words"].items():
        for k, sign in results.items():
            votes = {
                trial["verdict"][k]
                for name, trial in d["trials"].items()
                if name.split(".")[1] == cue
            }
            assert sign == (votes.pop() if len(votes) == 1 else 0)
