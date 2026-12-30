"""Independent path and exact-sign reconstruction directly from interleaved raw rows."""

import hashlib
import itertools
import json
from functools import lru_cache
from math import comb, factorial

import numpy as np

from experiments.cale import pivot_larch as p

TOKENS = [
    "6fd194413cdb8a9e9e06567e4f8904a66d52360b91e63974f4008af7a66ada0e",
    "45cee8161a92a002fa86e2b2b2d7cde6e625cd060f11a4ef675b1115c1ca3769",
    "627dd9adb6457a207935bd89131fb674e515afc4cea95b56ac94a6fb9c11329f",
]


@lru_cache(maxsize=500)
def exact(n, s):
    return sum(comb(n, k) for k in range(s, n + 1)) / 2**n


def recalc(v):
    change = (v > 0).astype(int) - (v < 0)
    pos, neg = int((change == 1).sum()), int((change == -1).sum())
    prob = exact(pos + neg, pos)
    blocks = [int(sum(change[i : i + 24])) for i in (0, 24, 48, 72)]
    return {
        "for": pos,
        "against": neg,
        "p": prob,
        "blocks": blocks,
        "pass": min(blocks) > 0 and prob < 0.025 / 32768,
    }


def orders(cells, names):
    total = {k: np.zeros_like(cells[0]) for k in names}
    for order in itertools.permutations(names):
        pos = 0
        for key in order:
            end = pos + 2 ** names.index(key)
            total[key] += cells[end] - cells[pos]
            pos = end
    assert np.array_equal(
        sum(total.values()), factorial(len(names)) * (cells[-1] - cells[0])
    )
    return total


def compute(vals, control):
    x = vals["z0.m0"]
    out = {}
    scale = {}
    for z in (0, 3):
        cells = [vals[f"z{z}.m{m}"] for m in range(16)]
        # Index 5 transfers both content and gain for the direct connection.
        for label, a, b in (
            ("total", 15, 0),
            ("direct.alone", 5, 0),
            ("direct.last", 15, 10),
            ("attention.alone", 10, 0),
            ("attention.last", 15, 5),
            ("direct.attention", 5, 10),
            ("value.alone", 3, 0),
            ("value.last", 15, 12),
            ("gain.alone", 12, 0),
            ("gain.last", 15, 3),
            ("value.gain", 3, 12),
        ):
            out[f"z{z}.{label}"] = cells[a] - cells[b]
        out[f"z{z}.interaction"] = cells[15] + cells[0] - cells[5] - cells[10]
        terms = orders(
            cells, ("value.direct", "value.attention", "gain.direct", "gain.attention")
        )
        for k, v in terms.items():
            key = f"z{z}.share.{k}"
            out[key] = v
            scale[key] = 24
        for q in (3,) if z else (1, 2, 3):
            prefix = f"z{z}.q{q}"
            experts = [
                cells[4 * z],
                *[vals[f"{prefix}.e{j}"] for j in range(1, 7)],
                cells[4 * z + q],
            ]
            phi = orders(experts, ("input", "router", "shared"))
            for a, b in (
                ("input", "router"),
                ("input", "shared"),
                ("router", "shared"),
            ):
                phi[a + "." + b] = phi[a] - phi[b]
            for key, y in phi.items():
                out[prefix + "." + key] = y
                scale[prefix + "." + key] = 6
    out["skip0"] = vals["z3.m0"] - x
    out["skip3"] = vals["z3.m15"] - vals["z0.m15"]
    for q in (1, 2):
        out[f"actual{q}"] = vals[f"z{q}.m{5 * q}"] - x
        out[f"skip{q}"] = vals[f"z{q}.m0"] - x
    out["carry"] = vals["z3.m15"] - x
    out["clamp"] = control["drop"] - x
    out["live"] = control["live"] - x
    out["through404"] = control["live"] - control["drop"]
    return out, scale


def audit(raw, out, k, target, cells):
    sources = []
    for current in (k, k + ".plus", k + ".minus"):
        y = {}
        for i, label in enumerate(cells):
            v = np.asarray(
                [row["edges"][current]["scores"][label][n] for row, n in raw]
            )
            y[label] = v[:, 2:3] - v[:, 9:12]
            if current != k:
                continue
            for edit, col in (
                ("original", 2),
                ("protected", 9),
                ("plus", 10),
                ("minus", 11),
            ):
                baseline = out["grid"][edit]
                high, low, c = v[:, 7], v[:, 8], v[:, col]
                winner = np.where(
                    c > high, 34, np.where((c < high) & (high > low), v[:, 5], -1)
                )
                own = v[np.arange(96), np.minimum(4, target - 32)]
                margin = np.where(
                    target == 34,
                    c - high,
                    own - np.maximum(c, np.where(v[:, 5] == target, low, high)),
                )
                assert baseline["wins"][1][i] == int((winner == target).sum())
                assert baseline["lead"][1][i] == float(margin.mean())
                assert baseline["C"][1][i] == float(c.mean())
                assert baseline["ties"][1][i] == int((winner == -1).sum())
        extra = {}
        for state in ("drop", "live"):
            vals = []
            for row, n in raw:
                bank = row["readout"][current][state]
                vals.append(
                    [
                        bank["original"][n][2] - bank[e][n][2]
                        for e in (
                            ("protected", "plus", "minus")
                            if current == k
                            else ("protected",)
                        )
                    ]
                )
            extra[state] = np.asarray(vals)
        if current != k:
            y = {label: a[:, :1] for label, a in y.items()}
        effects, scale = compute(y, extra)
        sources.append((y, effects))

    replay = {}
    for label, v in sources[0][1].items():
        values = [*v.T, sources[1][1][label][:, 0], sources[2][1][label][:, 0]]
        assert np.allclose(
            out["estimates"][label][1],
            np.asarray(values).mean(1) / scale.get(label, 1),
            atol=1e-12,
            rtol=0,
        )
        for direction, sign in (("positive", 1), ("negative", -1)):
            checks = []
            for other, null in zip(
                ("zero", "row.plus", "row.minus", "up.plus", "up.minus"),
                [0, *values[1:]],
                strict=True,
            ):
                rec = recalc(sign * values[0] - abs(null))
                replay[f"{label}.{direction}.{other}"] = rec
                checks.append(rec["pass"])
            assert out["verdict"][label][direction] == (out["valid"] and all(checks))
            if label in ("z0.direct.alone", "z0.attention.alone", "z0.total"):
                q = {"z0.direct.alone": 1, "z0.attention.alone": 2, "z0.total": 3}[
                    label
                ]
                geom = out["control_geometry"][str(q)]["group"]["matched"]
                passed = checks[0] and geom and out["valid"]
                for side in ("plus", "minus"):
                    h = sources[0][0]
                    delta = h[f"q{q}.{side}"][:, 0] - h["z0.m0"][:, 0]
                    rec = recalc(sign * values[0] - abs(delta))
                    replay[f"{label}.{direction}.down.{side}"] = rec
                    passed = passed and rec["pass"]
                assert out["verdict"][label]["down." + direction] == passed
    assert replay == out["tests"]
    return len(replay)


def test_all_signs_routes_and_vocabulary():
    report = json.loads((p.ROOT / "pivot-larch.json").read_bytes())
    assert report["tokens"] == TOKENS
    assert report["spec"] == p.spec()
    jobs = []
    for j, h in enumerate(TOKENS):
        name = f"pivot-461/larch-{j}.json"
        data = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == report["hashes"][name]
        job = json.loads(data)
        assert job["tokens"] == h
        jobs.append(job["rows"])
    total = 0
    for g, panel in enumerate(("BD", "AC", "AC_BD")):
        letter = "DCC"[g]
        for i in range(8):
            tag = ".".join((panel, *p.FRAMES[i]))
            f = report["frames"][tag]
            raw = []
            target = []
            for n, pair in enumerate(p.pairs()[g * 96 : g * 96 + 96]):
                j = int(pair[0][-1] != letter)
                w = pair[j]
                assert w[-1] == letter
                target.append(ord(w[-1 if i % 2 else 0]) - 33)
                raw.append((jobs[n % 3][g * 8 + i], n // 3 * 2 + j))
            target = np.array(target)
            for k in ("core", "pulse"):
                total += audit(raw, f["arms"][k], k, target, report["cells"])
    assert total == 32256 == report["count"]
