"""Independently rebuild the cube, eligibility and directional tests in stem order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_mace as p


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
        top = a[:, 5] == truth
        hit = top & (a[:, 7] > a[:, 8])
        margin = a[:, 4] - np.where(top, a[:, 8], a[:, 7])
        return np.column_stack([sign * a[:, 1], a[:, 4] - a[:, 9], margin, hit])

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
    assert frame["ties"] == sum(y[:, 7] == y[:, 8])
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
        return np.where(y[:, 7] == y[:, 8], 1, np.where(y[:, 5] == gold, 0, 2))

    raw = []
    for j, arm in enumerate(["axis", "right", "left", "peer386", "peer119"]):

        def get(*keys, arm=arm):
            return fetch(i, "arms", arm, *keys)

        def v(code, j=j, get=get):
            x = y if code == "000" else get("scores", code)
            if j == 0:
                matrix = [
                    [int(sum((groups(y) == a) & (groups(x) == b))) for b in range(3)]
                    for a in range(3)
                ]
                assert frame["matrix"][code] == matrix
            return metric(x)

        base, g, u, ug, h, hg, hu, all_open = [v(f"{k:03b}") for k in range(8)]
        parts = {
            "up": u - base,
            "gate": g - base,
            "joint": ug - base,
            "other": h - base,
            "live": all_open - base,
            "need_joint": all_open - h,
            "need_up": all_open - hg,
            "need_gate": all_open - hu,
            "fixed": v("fixed") - base,
        }
        if j == 0:
            assert frame["attenuated"] == all(
                2 * abs(parts[s + "joint"][:, 1].mean())
                < abs(parts[s + "up"][:, 1].mean())
                for s in ("", "need_")
            )
            interaction = [
                base,
                g - base,
                u - base,
                ug - g - u + base,
                h - base,
                hg - h - g + base,
                hu - h - u + base,
                all_open - hu - hg - ug + h + u + g - base,
            ]
            assert frame["interaction"] == {
                f"{k:03b}": a[:, 1].mean() for k, a in enumerate(interaction)
            }
        values = {}
        for op, value in parts.items():
            if j == 0:
                assert frame["means"][op] == value.mean(0).tolist()
            for k, name in enumerate(["B", "gap", "margin", "strict"]):
                values[op + "." + name] = value[:, k]
        for name, key in [("old_up", "fixed"), ("new_up", "u")]:
            values[name] = sign * (fetch(i, "u") - get(key))
            if j == 0:
                assert frame["means"][name] == values[name].mean()
        for key in ("r38", "r39"):
            assert get(key).sum() == frame["routes"][key][j]
        raw.append(values)
    flags = {f"{z}_peer": paired and peer, f"{z}_rotate": paired and rot}
    effects = {}
    for key in raw[0]:
        x = np.stack([a[key] for a in raw], axis=1)
        effects[f"{z}_rotate." + key] = x[:, :3]
        effects[f"{z}_peer." + key] = x[:, [0, 3, 4]]
    return effects, flags


@pytest.mark.skipif(
    not (p.ROOT / "pivot-mace.json").exists()
    and not any((p.ROOT / "pivot-601").glob("trace-*.json")),
    reason="requires private worker scores",
)
def test_full_model_and_physical_clamp_contrasts():
    d = json.loads((p.ROOT / "pivot-mace.json").read_bytes())
    for file, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / file).read_bytes()).hexdigest() == sha
    jobs = [
        json.loads((p.ROOT / f"pivot-601/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    samples = np.random.default_rng(778601).multinomial(96, [1 / 96] * 96, 10000)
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
    assert n == d["tails"] == 21888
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
        assert decision["fixed"] == (votes["fixed.gap"] == votes["old_up"] == 1)
        assert decision["transmission"] == (
            votes["new_up"] == votes["up.gap"] == votes["need_up.gap"] == 1
        )
        assert decision["reinforcing"] == (
            votes["joint.gap"] == votes["need_joint.gap"] == votes["live.gap"] == 1
        )
        assert decision["attenuated"] == all(
            r["attenuated"]
            for k, t in d["frames"].items()
            if k.split(".")[1] == c
            for r in t.values()
        )
