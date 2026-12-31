"""Independently rebuild the mixer effects, eligibility and directional tests in stem order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_lovage_audit import displaced
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_hyssop as p


def cell(jobs, i, z, frame):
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
    grams = [job[i]["geo"][z]["gram"] for job in jobs]
    rot = all(rotation_passes([np.asarray(g)[:3, :3]]) for g in grams)
    peer = all(
        g[0][0] > 0
        and all(0.95**2 * g[0][0] <= g[h][h] <= 1.05**2 * g[0][0] for h in (3, 4))
        for g in grams
    )
    assert (
        rot == frame["geometry"]["rotate"]["matched"]
        and peer == frame["geometry"]["peer"]["matched"]
    )
    expected = np.sum([job[i]["geo"][z]["energy"] for job in jobs], 0)
    assert np.array_equal(expected, frame["energy"])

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
            if code in ("p7", "d0", "d7"):
                assert frame["strata"][code] == displaced(
                    y, x, gold, fetch(i, "second_count")
                )
        raw.append(states)
    flags = {f"{z}_peer": paired and peer, f"{z}_rotate": paired and rot}
    for u in range(1, 7):
        gram = [job[i]["up_geo"][str(u)][z]["gram"] for job in jobs]
        rotation = all(rotation_passes([np.array(g)[:3, :3]]) for g in gram)
        peer_ok = all(
            g[0][0] > 0
            and all(0.95**2 * g[0][0] <= g[k][k] <= 1.05**2 * g[0][0] for k in (3, 4))
            for g in gram
        )
        for family, valid in (("peer", peer_ok), ("rotate", rotation)):
            assert frame["upstream"][str(u)][family]["matched"] == valid
            flags[f"{z}_{family}_u{u}"] = valid and flags[f"{z}_{family}"]
    values = {k: np.stack([s[k] for s in raw], 1) for k in raw[0]}
    effects = {}

    def record(key, tag, x):
        for j, metric_name in enumerate(("gap", "frozen", "margin", "strict")):
            effects[f"{z}_{tag}.{key}.{metric_name}"] = x[:, :, j]

    def put(key, x, up=""):
        assert frame["means"][key] == x[:, 0].mean(0).tolist()
        record(key, "rotate" + up, x[:, :3])
        record(key, "peer" + up, x[:, [0, 3, 4]])

    put("total", values["d7"] - values["p0"])
    for k, src in [(1, "carry"), (2, "content"), (4, "gain"), (6, "attention")]:
        put("put" + src, values[f"u{k}"] - values["p0"], f"_u{k}")
        put("drop" + src, values["p7"] - values[f"u{7 - k}"], f"_u{7 - k}")
    for mode in "pd":
        all_states = (
            [values[mode + "0"]]
            + [values[f"{mode}m{k}"] for k in range(1, 15)]
            + [values[mode + "7"]]
        )
        a, b = all_states[0], all_states[-1]
        put(mode + "A", b - a)
        for name, mask in [
            ("1", 1),
            ("2", 2),
            ("3", 4),
            ("4", 8),
            ("14", 9),
            ("23", 6),
        ]:
            put(mode + "Only" + name, all_states[mask] - a)
            put(mode + "Need" + name, b - all_states[15 - mask])
        for pair, lo, hi in [("14", 1, 8), ("23", 2, 4)]:
            for corner, off in [("Low", 0), ("High", 15 - lo - hi)]:
                x = (
                    all_states[off + hi + lo]
                    - all_states[off + hi]
                    - (all_states[off + lo] - all_states[off])
                )
                put(mode + corner + pair, x)
        for action, base, end, sign in [("Only", a, 9, 1), ("Need", b, 6, -1)]:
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
            x = sign * (np.stack([all_states[end][:, 0], *ctrl], 1) - base[:, :1])
            assert frame["match"][op]["means"] == x[:, 1:].mean(0).tolist()
            record(op + "14", tag, x)
    return effects, flags


@pytest.mark.skipif(
    not (p.ROOT / "pivot-hyssop.json").exists()
    and not any((p.ROOT / "pivot-613").glob("trace-*.json")),
    reason="requires private worker scores",
)
def test_all_stream_and_source_contrasts():
    d = json.loads((p.ROOT / "pivot-hyssop.json").read_bytes())
    for file, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / file).read_bytes()).hexdigest() == sha
    jobs = [
        json.loads((p.ROOT / f"pivot-613/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    samples = np.random.default_rng(778613).multinomial(96, [1 / 96] * 96, 10000)
    n = 0
    for i in range(24):
        key = f"{1 + i // 12}.{('change', 'same', 'absent')[i // 4 % 3]}.{('state', 'print')[i // 2 % 2]}.{i % 2}"
        values, flags = {}, {}
        for z in range(2):
            data, g = cell(jobs, i, z, d["frames"][key][str(z)])
            values.update(data)
            flags.update(g)
        n += audit(values, flags, d["trials"][key])
        intervals(values, d["trials"][key], samples)
    assert n == d["tails"] == 103680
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
            assert len(group) == (
                48
                if label.split(".")[0] in ("pOnly14", "dOnly14", "pNeed14", "dNeed14")
                else 32
            )
            assert vote == (group[0] if len(set(group)) == 1 else 0)
        assert decision["negative"] == all(
            votes[k + ".gap"] == -1 for k in ("total", "pA", "dA")
        )
        for term in ["14", "23", "1", "2", "3", "4"]:
            for field in ("gap", "frozen", "margin"):
                assert (term in decision[field]) == all(
                    votes[m + op + term + "." + field] < 0
                    for m in "pd"
                    for op in ("Only", "Need")
                )
        rows = [
            f["means"]
            for name, pair in d["frames"].items()
            if name.split(".")[1] == c
            for f in pair.values()
        ]
        for term in ("14", "23"):
            ratios = [
                r[m + op + term][0] / r[m + "A"][0]
                for r in rows
                for m in "pd"
                for op in ("Only", "Need")
                if r[m + "A"][0] < 0
            ]
            ok = decision["negative"] and term in decision["gap"] and len(ratios) == 64
            assert (term in decision["majority"]) == (ok and min(ratios) >= 0.5)
            assert (term in decision["covered"]) == (
                ok and min(ratios) >= 0.85 and max(ratios) <= 1.15
            )
        for term in ("carry", "content", "gain", "attention"):
            good = all(votes[k + term + ".gap"] == -1 for k in ("put", "drop"))
            assert (term in decision["sources"]) == good
            assert (term in decision["strong"]) == (
                good
                and votes["pA.gap"] < 0
                and all(
                    r["pA"][0] < 0
                    and 2 * max(r[k + term][0] for k in ("put", "drop")) <= r["pA"][0]
                    for r in rows
                )
            )
