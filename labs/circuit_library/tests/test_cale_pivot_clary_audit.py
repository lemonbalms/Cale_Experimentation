"""Independently rebuild the cube, eligibility and directional tests in stem order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_clary as p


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
    sign = np.where(gold == 33, 1, -1)

    def metric(a, truth=gold):
        top = a[:, 9] == truth
        hit = top & (a[:, 11] > a[:, 12])
        m = a[:, 0] - np.where(top, a[:, 12], a[:, 11])
        return np.column_stack(
            [
                a[:, 0] - a[:, 1],
                a[:, 0],
                a[:, 0] - np.max(a[:, 3:7], 1),
                a[:, 0] - a[:, 7],
                m,
                hit,
                sign * a[:, 2],
            ]
        )

    def valid(m):
        return bool(
            sum(m[:, 5]) >= 80
            and all(sum(q[:, 5]) >= 17 and sum(q[:, 4]) > 0 for q in np.split(m, 4))
        )

    y = fetch(i, "baseline")
    native = metric(y)
    donor = metric(
        fetch(i ^ 1, "baseline"),
        np.array([ord(pair[z][5 * (1 - i % 2)]) - 33 for pair in p.words(i)]),
    )
    paired = valid(native) and valid(donor)
    assert frame["qualified"] == valid(native) and frame["paired"] == paired
    assert frame["wins"] == [sum(v[:, 5]) for v in np.split(native, 4)]
    assert frame["ties"] == sum(y[:, 11] == y[:, 12])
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
        return np.where(y[:, 11] == y[:, 12], 1, np.where(y[:, 9] == gold, 0, 2))

    raw = []
    for j, arm in enumerate(["axis", "right", "left", "peer386", "peer119"]):

        def get(*keys, arm=arm):
            return fetch(i, "arms", arm, *keys)

        states = {"0000": native}
        for code in [
            *(f"{k:04b}" for k in range(16)),
            "PA",
            "PM",
            "PT",
            "NT",
            *(f"{d}{r}" for d in (38, 39) for r in ("set", "weight", "output")),
        ]:
            x = y if code == "0000" else get("scores", code)
            states[code] = metric(x)
            if j == 0:
                matrix = np.zeros((3, 3), dtype=int)
                np.add.at(matrix, (groups(y), groups(x)), 1)
                assert frame["matrix"][code] == matrix.tolist()
                assert frame["delta"][code] == (states[code] - native).mean(0).tolist()
                counts = [0] * 4
                for n in np.flatnonzero((groups(y) == 0) & (groups(x) != 0)):
                    w = p.words(i)[n][z]
                    tok = int(x[n, 9]) + 33
                    category = (
                        3
                        if x[n, 11] == x[n, 12]
                        else 2
                        if tok > 127 or chr(tok) not in w
                        else 1
                        if chr(tok) in w[1:5]
                        else 0
                    )
                    counts[category] += 1
                assert frame["losses"][code] == counts

        def vertex(k, states=states):
            return states[f"{k:04b}"]

        parts = {"total": vertex(15) - native}
        for bit, letter, partner in [
            (1, "L", None),
            (2, "T", "NT"),
            (4, "M", "PA"),
            (8, "A", "PM"),
        ]:
            parts["put" + letter] = vertex(bit) - native
            parts["need" + letter] = vertex(15) - vertex(15 ^ bit)
            if partner:
                parts["flow" + letter] = states["P" + letter] - native
                parts["stop" + letter] = vertex(15) - states[partner]
                parts["extra" + letter] = parts["flow" + letter] - parts["put" + letter]
                parts["missing" + letter] = (
                    parts["stop" + letter] - parts["need" + letter]
                )
        for d in ("38", "39"):
            a, b, c = [states[d + k] for k in ("set", "weight", "output")]
            (
                parts[d + "set"],
                parts[d + "weight"],
                parts[d + "output"],
                parts[d + "routed"],
            ) = vertex(15) - a, a - b, b - c, vertex(15) - c
            for mode in ("swap", "order"):
                assert get("r" + d, mode).sum() == frame["routes"]["r" + d][mode][j]
        if j == 0:
            for k in range(16):
                value = sum(
                    (-1) ** ((k ^ s).bit_count()) * vertex(s)[:, 0]
                    for s in range(16)
                    if k & s == s
                )
                assert frame["interaction"][f"{k:04b}"] == value.mean()
        values = {}
        for op, value in parts.items():
            if j == 0:
                assert frame["means"][op] == value.mean(0).tolist()
            for k, name in enumerate(
                ("gap", "target", "inside", "outside", "margin", "strict", "B")
            ):
                values[op + "." + name] = value[:, k]
        raw.append(values)
    flags = {f"{z}_peer": paired and peer, f"{z}_rotate": paired and rot}
    effects = {}
    for key in raw[0]:
        x = np.stack([a[key] for a in raw], axis=1)
        effects[f"{z}_rotate." + key] = x[:, :3]
        effects[f"{z}_peer." + key] = x[:, [0, 3, 4]]
    return effects, flags


@pytest.mark.skipif(
    not (p.ROOT / "pivot-clary.json").exists()
    and not any((p.ROOT / "pivot-605").glob("trace-*.json")),
    reason="requires private worker scores",
)
def test_four_write_and_router_contrasts():
    d = json.loads((p.ROOT / "pivot-clary.json").read_bytes())
    for file, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / file).read_bytes()).hexdigest() == sha
    jobs = [
        json.loads((p.ROOT / f"pivot-605/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    samples = np.random.default_rng(778605).multinomial(96, [1 / 96] * 96, 10000)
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
    assert n == d["tails"] == 116928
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
            assert len(group) == 32
            assert vote == (group[0] if len(set(group)) == 1 else 0)
        assert decision["negative"] == (votes["total.gap"] == -1)
        selected = [
            name
            for name in "AMTL"
            if votes["put" + name + ".gap"] == votes["need" + name + ".gap"] == -1
        ]
        assert decision["direct"] == selected
        assert decision["flows"] == [
            name
            for name in "AMT"
            if votes["flow" + name + ".gap"] == votes["stop" + name + ".gap"] == -1
        ]

        def qualifies(name, c=c, votes=votes):
            for key, cells in d["frames"].items():
                if key.split(".")[1] != c:
                    continue
                for row in cells.values():
                    f = row["means"]
                    if (
                        votes["total.gap"] != -1
                        or f["total"][0] >= 0
                        or max(f["put" + name][0], f["need" + name][0])
                        > f["total"][0] / 2
                    ):
                        return False
            return True

        assert decision["majority"] == [k for k in selected if qualifies(k)]
