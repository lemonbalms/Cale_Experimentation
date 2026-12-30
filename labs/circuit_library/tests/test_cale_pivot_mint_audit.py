"""Reconstruct comparisons from original worker order without importing report functions."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_lime_audit import rotation_passes, tail

from experiments.cale import pivot_mint as p


def metrics(z, c, truth):
    pos = ord(c) - 65
    peer = pos ^ 2
    own = z[:, pos]
    alt = z[:, peer]
    chosen = z[:, 5] == truth
    best = z[:, 7] > z[:, 8]
    answer = z[range(len(z)), np.where(truth >= 36, 4, truth - 32)]
    return {
        "strict": (chosen & best).astype(float),
        "margin": answer - np.where(chosen, z[:, 8], z[:, 7]),
        "peer": ((z[:, 5] == 32 + peer) & best).astype(float),
        "gap": own - alt,
        "target": own,
        "partner": alt,
    }


def direct(jobs, i, fr):
    group = i // 4
    pair = "AC" if group < 2 else "BD"
    rows = [j["rows"][i] for j in jobs]
    stems = p.pairs()[96 * group : 96 * (group + 1)]
    raw = {k: {} for k in rows[0]["scores"]}
    valid = True
    for c in pair:
        order = [
            (rows[n % 3], 2 * (n // 3) + int(a[-1] != c))
            for n, (a, b) in enumerate(stems)
        ]
        truth = np.array([ord(c if i % 2 else a[0]) - 33 for a, b in stems])
        for arm, values in raw.items():
            for route in ("P", "T", "PT", "local", "live", "joint"):
                z = np.array([r["scores"][arm][route][j] for r, j in order])
                for field, v in metrics(z, c, truth).items():
                    recorded = fr["results"][arm][c + "." + route][field]
                    assert recorded == (
                        v.sum() if field in ("peer", "strict") else v.mean()
                    )
                    values[c + "." + route + "." + field] = v
        m = raw["ref"][c + ".live.margin"]
        valid &= sum(m > 0) >= 80 and all(
            sum(g > 0) >= 17 and sum(g) > 0 for g in np.split(m, 4)
        )
    assert bool(valid) == fr["baseline"]["eligible"]
    for arm, comparisons in fr["paired_counts"].items():
        for k, counts in comparisons.items():

            def wins(which, k=k):
                return {
                    (j, c)
                    for c in pair
                    for j, v in enumerate(raw[which][c + "." + k])
                    if v
                }

            current = wins(arm)
            orig = wins("ref")
            assert counts == {
                "pairs": sum(all((j, c) in current for c in pair) for j in range(96)),
                "lost": len(orig - current),
                "gained": len(current - orig),
            }
    for j, s in enumerate("PT"):
        for arm, values in raw.items():
            a = np.array([rows[n % 3]["signals"][arm][n // 3][j] for n in range(96)])
            values["signal." + s] = a[:, 1]
            assert np.allclose(
                fr["signal"][arm][s],
                [a[:, 1].sum() / a[:, 0].sum(), np.sqrt(a[:, 2].sum() / a[:, 0].sum())],
            )
        for layer in ("36", "38"):
            summed = (
                np.array([row["screen"][layer][j] for row in rows])
                .reshape(-1, 34)
                .sum(0)
            )
            assert np.allclose(
                summed[1:] / summed[0], fr["screen"][layer][s], rtol=1e-10, atol=1e-12
            )
    eligible = {"near": bool(valid)}
    for name in ("h4", "h5", "h6", "drop", "keep", "matrix"):
        ok = all(
            rotation_passes([g])
            for row in rows
            for side in row["geometry"][name]
            for g in side
        )
        assert ok == fr["geometry"][name]["matched"]
        if name == "matrix":
            ok &= rotation_passes([jobs[0]["blocks"]["matrix"]])
        eligible[name] = bool(valid and ok)
    assert eligible == fr["gates"]
    y = {}
    for k in eligible:
        base = raw["h5" if k == "keep" else "ref"]
        target = "h5" if k in ("near", "matrix") else k
        turns = ("h4", "h6") if k == "near" else (k + ".plus", k + ".minus")
        for name in base:
            y[k + "." + name] = np.stack(
                [raw[arm][name] - base[name] for arm in (target, *turns)], 1
            )
    return y, eligible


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
            ok &= (probs < 0.025 / 131072) & (blocks > 0)
        assert ok.tolist() == record["pass"]
        signs += sign * ok
    assert t["verdict"] == dict(zip(t["labels"], signs.tolist(), strict=True))
    return 6 * len(items)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-mint.json").exists()
    and not any((p.ROOT / "pivot-553").glob("mint-*.json")),
    reason="requires private Qwen4 measurements",
)
def test_all_raw_rows_controls_and_held_out_effects():
    report = json.loads((p.ROOT / "pivot-mint.json").read_bytes())
    assert report["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-553/mint-{j}.json"
        buf = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == report["hashes"][name]
        jobs.append(json.loads(buf))
    count = 0
    for i, group in enumerate(("AC1", "AC2", "BD1", "BD2")):
        for m, cue in enumerate(("first", "last")):
            tag = group + "." + cue + "."
            a, s = direct(jobs, i * 4 + m, report["frames"][tag + "copy"])
            b, t = direct(jobs, i * 4 + m + 2, report["frames"][tag + "report"])
            count += audit(a, s, report["trials"][tag + "copy"])
            count += audit(b, t, report["trials"][tag + "report"])
            count += audit(
                {name: b[name] - a[name] for name in a},
                {k: s[k] and t[k] for k in t},
                report["trials"][tag + "difference"],
            )
    assert count == report["tails"] == 74592
    for tag, items in report["panels"].items():
        for name, val in items.items():
            sides = {
                report["trials"][tag[:2] + n + tag[2:]]["verdict"][name]
                for n in ("1", "2")
            }
            assert val == (sides.pop() if len(sides) == 1 else 0)
    for tag, items in report["words"].items():
        for name, val in items.items():
            sides = {report["panels"][tag + "." + n][name] for n in ("copy", "report")}
            assert val == (sides.pop() if len(sides) == 1 else 0)
