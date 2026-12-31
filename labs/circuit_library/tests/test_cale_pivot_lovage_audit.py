"""Independently rebuild the mixer effects, eligibility and directional tests in stem order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_lovage as p


def displaced(first, second, truth, counts):
    v = dict.fromkeys(
        [
            "narrow",
            "wide",
            "lostN",
            "lostW",
            "newTies",
            "multiple",
            "same",
            "different",
            "gained",
            "tieBefore",
            "uniqueN",
            "sameN",
        ],
        0,
    )
    for x, y, answer, n in zip(first, second, truth, counts, strict=True):
        before = x[4] == answer and x[6] != x[7]
        after = y[4] == answer and y[6] != y[7]
        if not before:
            v["gained"] += int(after)
            continue
        small = x[6] - x[7] <= 2
        v["narrow" if small else "wide"] += 1
        v["tieBefore"] += int(n > 1)
        if after:
            continue
        v["lostN" if small else "lostW"] += 1
        if y[6] == y[7]:
            v["newTies"] += 1
        elif n > 1:
            v["multiple"] += 1
        else:
            v["same" if y[4] == x[5] else "different"] += 1
            v["uniqueN"] += int(small)
            v["sameN"] += int(small and y[4] == x[5])
    return v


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
        for prefix in ("p", "d"):
            keys = [str(k) for k in range(8)]
            keys.extend(
                s + t
                for s in "+-"
                for t in (
                    "raw1",
                    "raw2",
                    "raw3",
                    "raw4",
                    "mix1",
                    "mix2",
                    "mix3",
                    "mix4",
                    "axis",
                    "Brow",
                )
            )
            for tail in keys:
                code = prefix + tail
                x = y if code == "p0" else get("scores", code)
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
            if not j:
                assert np.array_equal(
                    frame["projection"][prefix], get("stats", prefix).sum(0)
                )
        parts = {"total": states["d7"] - native}
        for prefix in ("p", "d"):
            a, b = states[prefix + "0"], states[prefix + "7"]
            parts[prefix + "A"] = b - a
            for title, low, high in [
                ("value", "1", "6"),
                ("rms", "2", "5"),
                ("gate", "4", "3"),
            ]:
                parts[prefix + "Only" + title] = states[prefix + low] - a
                parts[prefix + "Need" + title] = b - states[prefix + high]
            for kind in (
                "raw1",
                "raw2",
                "raw3",
                "raw4",
                "mix1",
                "mix2",
                "mix3",
                "mix4",
                "axis",
                "Brow",
            ):
                parts[prefix + "Only" + kind] = states[prefix + "+" + kind] - a
                parts[prefix + "Need" + kind] = (
                    b if not kind.startswith("raw") else states[prefix + "1"]
                ) - states[prefix + "-" + kind]
        values = {}
        for op, value in parts.items():
            if not j:
                assert frame["means"][op] == value.mean(0).tolist()
            for k, name in enumerate(("gap", "frozen", "margin", "strict")):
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
    not (p.ROOT / "pivot-lovage.json").exists()
    and not any((p.ROOT / "pivot-609").glob("trace-*.json")),
    reason="requires private worker scores",
)
def test_real_mixer_and_vocabulary_contrasts():
    d = json.loads((p.ROOT / "pivot-lovage.json").read_bytes())
    for file, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / file).read_bytes()).hexdigest() == sha
    jobs = [
        json.loads((p.ROOT / f"pivot-609/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    samples = np.random.default_rng(778609).multinomial(96, [1 / 96] * 96, 10000)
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
    assert n == d["tails"] == 126720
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
        assert decision["negative"] == all(
            votes[k + ".gap"] == -1 for k in ("total", "pA", "dA")
        )
        terms = (
            "value",
            "rms",
            "gate",
            "raw1",
            "raw2",
            "raw3",
            "raw4",
            "mix1",
            "mix2",
            "mix3",
            "mix4",
            "axis",
            "Brow",
        )
        for field in ("gap", "frozen"):
            assert decision[field] == [
                name
                for name in terms
                if all(
                    votes[k + name + "." + field] == -1
                    for k in ("pOnly", "pNeed", "dOnly", "dNeed")
                )
            ]
        strong = []
        for name in decision["gap"]:
            ok = decision["negative"]
            for prefix in ("p", "d"):
                base = prefix + ("Onlyvalue" if name[:3] == "raw" else "A")
                ok = ok and votes[base + ".gap"] == -1
                for key, pair in d["frames"].items():
                    if key.split(".")[1] != c:
                        continue
                    for x in pair.values():
                        m = x["means"]
                        ok = (
                            ok
                            and m[base][0] < 0
                            and all(
                                2 * m[prefix + op + name][0] <= m[base][0]
                                for op in ("Only", "Need")
                            )
                        )
            if ok:
                strong.append(name)
        assert decision["majority"] == strong
    for panel, states in d["transfer"].items():
        for state, row in states.items():
            for name in ("B", "X"):
                cells = panel_cells(d["frames"], panel, state, name)
                assert row[name] == {k: sum(x[k] for x in cells) for k in cells[0]}
            b, x = row["B"], row["X"]
            n, w = b["narrow"], b["wide"]
            unique = b["same"] + b["different"]
            assert row["pass"] == (
                min(n, w, unique) >= 10
                and b["lostN"] / n > b["lostW"] / w
                and b["same"] / unique >= 0.8
                and (b["lostN"] + b["lostW"]) / (n + w)
                > (x["lostN"] + x["lostW"]) / (x["narrow"] + x["wide"])
            )


def panel_cells(frames, panel, state, name):
    # Each cue has two placements, but exactly one has the requested target.
    cells = {
        (key.split(".")[2], key[-1]): f["strata"][state]
        for key, pair in frames.items()
        if key.startswith(panel + ".change.")
        for z, f in pair.items()
        if ("BX", "XB")[int(z)][int(key[-1])] == name
    }
    assert set(cells) == {(w, h) for w in ("print", "state") for h in "01"}
    return list(cells.values())


def test_panel_stratification_counts_only_the_placement_with_the_requested_target():
    frames = {
        f"{j}.change.{w}.{h}": {
            z: {"strata": {"d7": (j, "B" if z == h else "X")}} for z in "01"
        }
        for j in ("1", "2")
        for h in "01"
        for w in ("state", "print")
    }
    for j in ("1", "2"):
        for name in "BX":
            assert panel_cells(frames, j, "d7", name) == [(j, name)] * 4
    del frames["2.change.state.0"]
    with pytest.raises(AssertionError):
        panel_cells(frames, "2", "d7", "B")
