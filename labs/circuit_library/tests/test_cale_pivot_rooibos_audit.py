"""Independently rebuild the mixer effects, eligibility and directional tests in stem order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes, tail
from test_cale_pivot_lovage_audit import displaced

from experiments.cale import pivot_rooibos as p


def audit(items, gates, t):
    assert sorted(items) == t["labels"]
    z = np.stack([items[k] for k in t["labels"]], 1)
    assert np.array_equal(t["mean"], z.mean(0))
    allowed = np.array([gates[k.split(".")[0]] for k in t["labels"]])
    signs = np.zeros(len(items), int)
    for sign, record in zip((1, -1), t["tests"], strict=True):
        ok = allowed.copy()
        for j in range(3):
            diff = z[:, :, 0] * sign
            if j:
                diff -= abs(z[:, :, j])
            up = np.count_nonzero(diff > 0, axis=0)
            down = np.count_nonzero(diff < 0, axis=0)
            blocks = np.min(
                [np.sign(part).sum(0) for part in np.split(diff, 4)], axis=0
            )
            probs = np.array(
                [tail(int(a + b), int(a)) for a, b in zip(up, down, strict=True)]
            )
            for label, arr in [
                ("yes", up),
                ("no", down),
                ("min", blocks),
                ("p", probs),
            ]:
                assert np.array_equal(np.array(record[label])[:, j], arr)
            ok &= (probs < 0.025 / 524288) & (blocks > 0)
        assert ok.tolist() == record["pass"]
        signs += sign * ok
    assert t["verdict"] == dict(zip(t["labels"], signs.tolist(), strict=True))
    return 6 * len(items)


def cell(jobs, i, z, frame, edits):
    def fetch(j, *keys):
        out = []
        for n in range(96):
            v = jobs[n % 3][j]
            for key in keys:
                v = v[key]
            out.append(v[2 * (n // 3) + z])
        return np.array(out)

    gold = np.array([ord(row[z][5 * (i % 2)]) - 33 for row in p.words(i)])

    def metric(a, truth=gold):
        top = a[:, 4] == truth
        margin = a[:, 0] - np.where(top, a[:, 7], a[:, 6])
        return np.column_stack(
            [a[:, 0] - a[:, 1], a[:, 0] - a[:, 2], margin, top & (a[:, 6] > a[:, 7])]
        )

    def valid(m):
        return bool(
            sum(m[:, 3]) >= 80
            and all(sum(q[:, 3]) >= 17 and sum(q[:, 2]) > 0 for q in np.split(m, 4))
        )

    y = fetch(i, "baseline")
    native = metric(y)
    donor = metric(
        fetch(i ^ 1, "baseline"),
        np.array([ord(pair[z][5 * (1 - i % 2)]) - 33 for pair in p.words(i)]),
    )
    paired = valid(native) and valid(donor)
    assert frame["qualified"] == valid(native) and frame["paired"] == paired
    assert frame["wins"] == [sum(v[:, 3]) for v in np.split(native, 4)]
    assert frame["ties"] == sum(y[:, 6] == y[:, 7])

    def groups(y):
        return np.where(y[:, 6] == y[:, 7], 1, np.where(y[:, 4] == gold, 0, 2))

    raw = []
    for j, arm in enumerate(["axis", "right", "left", "peer386", "peer119"]):

        def get(*keys, arm=arm):
            return fetch(i, "arms", arm, *keys)

        states = {"p0": native}
        for code in p.SCORES:
            x = get("scores", code)
            states[code] = metric(x)
            if j:
                continue
            matrix = np.zeros((3, 3), dtype=int)
            np.add.at(matrix, (groups(y), groups(x)), 1)
            assert frame["matrix"][code] == matrix.tolist()
            assert frame["delta"][code] == (states[code] - native).mean(0).tolist()
            assert frame["levels"][code] == x[:, :4].mean(0).tolist()
            if code in ("p7", "d0", "d7", "u31", "u1"):
                assert frame["strata"][code] == displaced(
                    y, x, gold, fetch(i, "second_count")
                )
        raw.append(states)

    flags = {}
    checks = {}
    for name, geom in frame["geometry"].items():
        gram = [job[i]["geo"][name][z]["gram"] for job in jobs]
        rotation = all(rotation_passes([np.array(g)[:3, :3]]) for g in gram)
        peer = all(
            g[0][0] > 0
            and all(0.95**2 * g[0][0] <= g[k][k] <= 1.05**2 * g[0][0] for k in (3, 4))
            for g in gram
        )
        assert geom["rotate"]["matched"] == rotation and geom["peer"]["matched"] == peer
        checks[name] = {"rotate": rotation, "peer": peer}
    values = {k: np.stack([s[k] for s in raw], 1) for k in raw[0]}
    effects = {}

    def record(key, tag, x):
        for j, field in enumerate(("gap", "frozen", "margin", "strict")):
            effects[f"{z}_{tag}.{key}.{field}"] = x[:, :, j]

    def put(key, a, b, geometry):
        x = values[a] - values[b]
        assert frame["means"][key] == x[:, 0].mean(0).tolist()
        for family, ids in [("rotate", [0, 1, 2]), ("peer", [0, 3, 4])]:
            tag = family + "_" + key
            flags[f"{z}_{tag}"] = paired and all(checks[k][family] for k in geometry)
            record(key, tag, x[:, ids])

    put("total", "d7", "p0", ["d7"])
    ops = {
        "input": 1,
        "attention": 2,
        "routed": 4,
        "shared": 8,
        "gain": 16,
        "mlp": 28,
        "carry": 31,
        "h21": 32,
        "h22": 33,
        "h23": 34,
    }

    def stream(key, a, b, geometry):
        put(key + "Only14", key + "14", a, geometry)
        put(key + "Need14", b, key + "23", geometry)

    for name, k in ops.items():
        other = 60 if k == 31 else (k + 10 if k >= 32 else 31 - k)
        top = "p7" if k == 31 else "u31"
        for op, a, b, keys in [
            ("put", "p0", f"u{k}", [f"u{k}"]),
            ("drop", f"u{other}", top, [f"u{other}", top]),
        ]:
            put(op + name, b, a, keys)
            stream(op + name, a, b, keys)
    for mode in "pd":
        lo, hi = mode + "0", mode + "7"
        geo = [hi] if mode == "p" else [lo, hi]
        a, b = values[lo], values[hi]
        put(mode + "A", hi, lo, geo)
        stream(mode, lo, hi, geo)
        put(mode + "Only23", mode + "23", lo, geo)
        put(mode + "Need23", hi, mode + "14", geo)
        for action, base, end, sign in [("Only", a, "14", 1), ("Need", b, "23", -1)]:
            op = mode + action
            tag = "length_" + op
            sizes = fetch(i, "match", op, "norms")
            ok = True
            for col in (1, 2):
                pairs = list(zip(sizes[:, 0], sizes[:, col], strict=True))
                assert frame["match"][op]["good"][col - 1] == sum(
                    0.95 * x <= y <= 1.05 * x for x, y in pairs
                )
                ok &= (
                    all(x == 0 or y > 0 for x, y in pairs)
                    and sum(0.95 * x <= y <= 1.05 * x for x, y in pairs) >= 92
                )
                for j in range(3):
                    aa, bb = (sum(t[k] ** 2 for t in pairs[j::3]) for k in (0, 1))
                    ok &= aa > 0 and 0.95**2 * aa <= bb <= 1.05**2 * aa
            assert frame["match"][op]["matched"] == ok
            flags[f"{z}_" + tag] = paired and ok
            ctrl = [metric(fetch(i, "match", op, "scores", k)) for k in (0, 1)]
            x = sign * (np.stack([values[mode + end][:, 0], *ctrl], 1) - base[:, :1])
            assert frame["match"][op]["means"] == x[:, 1:].mean(0).tolist()
            record(op + "14", tag, x)

    for op in ("put", "drop"):
        key = op + "h22"
        flags[f"{z}_neighbor_{key}"] = paired
        changes = []
        for j in (33, 32, 34):
            a, b = (f"u{j}", "p0") if op == "put" else ("u31", f"u{j + 10}")
            changes.append(values[a][:, 0] - values[b][:, 0])
        record(key, "neighbor_" + key, np.stack(changes, axis=1))
    for name in ("attention", "routed", "shared", "h22"):
        g = edits[name]["geometry"]
        length, leak, cos = g["remove"]
        ok = (
            length > 0
            and 0 <= leak <= 0.1
            and cos > 0.95
            and all(
                0.95 <= g[w][0] / length <= 1.05
                and abs(g[w][2]) <= 0.05
                and abs(g[w][1] - 1) <= 0.0500000001
                for w in ("plus", "minus")
            )
        )
        for op, base in (("cut", "u31"), ("solo", f"u{ops[name]}")):
            key = op + name
            flags[f"{z}_weight_{key}"] = paired and ok
            dif = values[base][:, :1] - np.stack(
                [metric(fetch(i, "weighted", key, j)) for j in range(3)], axis=1
            )
            assert frame["weights"][key]["contrasts"] == dif.mean(0).tolist()
            record(key, "weight_" + key, dif)
    return effects, flags


@pytest.mark.skipif(
    not (p.ROOT / "pivot-rooibos.json").exists()
    and not any((p.ROOT / "pivot-621").glob("trace-*.json")),
    reason="requires private worker scores",
)
def test_all_stream_and_source_contrasts():
    d = json.loads((p.ROOT / "pivot-rooibos.json").read_bytes())
    for file, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / file).read_bytes()).hexdigest() == sha
    jobs = [
        json.loads((p.ROOT / f"pivot-621/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    samples = np.random.default_rng(778621).multinomial(96, [1 / 96] * 96, 10000)
    n = 0
    for i in range(48):
        key = f"{1 + i // 12}.{('change', 'same', 'absent')[i // 4 % 3]}.{('state', 'print')[i // 2 % 2]}.{i % 2}"
        values, flags = {}, {}
        for z in range(2):
            data, g = cell(jobs, i, z, d["frames"][key][str(z)], d["edits"])
            values.update(data)
            flags.update(g)
        n += audit(values, flags, d["trials"][key])
        intervals(values, d["trials"][key], samples)
    assert n == d["tails"] == 359424
    for c, decision in d["passing"].items():
        votes = decision["votes"]
        for label, vote in votes.items():
            group = [
                v
                for key, t in d["trials"].items()
                if key.split(".")[1] == c
                for k, v in t["verdict"].items()
                if k.split(".", 1)[1] == label
            ]

            op = label.split(".")[0]
            assert len(group) == (
                32
                if op.startswith(("cut", "solo"))
                else 96
                if op
                in ("pOnly14", "dOnly14", "pNeed14", "dNeed14", "puth22", "droph22")
                else 64
            )
            assert vote == (group[0] if len(set(group)) == 1 else 0)
        rows = [
            f["means"]
            for key, pair in d["frames"].items()
            if key.split(".")[1] == c
            for f in pair.values()
        ]
        ok = all(
            votes[k + ".gap"] < 0
            for k in ("total", "pA", "dA", "pOnly14", "dOnly14", "pNeed14", "dNeed14")
        )
        assert decision["stream"] == ok
        upstream = ok and all(
            votes[op + "carry" + tag + ".gap"] == -1
            for op in ("put", "drop")
            for tag in ("", "Only14", "Need14")
        )
        for k in (
            "input",
            "attention",
            "routed",
            "shared",
            "gain",
            "mlp",
            "carry",
            "h21",
            "h22",
            "h23",
        ):
            paths = [
                op + k + t for op in ("put", "drop") for t in ("", "Only14", "Need14")
            ]
            serial = upstream and all(votes[key + ".gap"] < 0 for key in paths)
            assert (k in decision["serial"]) == serial
            assert (k in decision["strong"]) == (
                serial
                and all(
                    r[denom][0] < 0 and 2 * r[op + k][0] <= r[denom][0]
                    for r in rows
                    for op in ("put", "drop")
                    for denom in (("pA" if k == "carry" else op + "carry"),)
                )
            )
            if k in ("attention", "shared", "routed", "h22"):
                assert (k in decision["weights"]) == (
                    serial
                    and votes["cut" + k + ".gap"] == -1
                    and votes["solo" + k + ".gap"] == -1
                )
        assert decision["majority"] == (
            ok
            and all(
                row[m + "A"][0] < 0 and row[m + t + "14"][0] <= row[m + "A"][0] / 2
                for row in rows
                for m in "pd"
                for t in ("Only", "Need")
            )
        )
