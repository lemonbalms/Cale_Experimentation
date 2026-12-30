"""Rebuild all effects from ordered worker rows, including the held-out channel comparisons."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit, metrics

from experiments.cale import pivot_fennel as p


def direct(jobs, screens, i, fr, ratios):
    rows = [job["rows"][i] for job in jobs]
    group = i // 4
    word_pairs = p.pairs()[group * 96 : group * 96 + 96]
    letters = "AC" if group < 2 else "BD"
    fields = ("gap", "target", "partner", "strict", "margin")

    def reach(keys):
        z = rows
        for key in keys:
            z = [v[key] for v in z]
        return z

    def read(*keys):
        values = reach(keys)
        out = []
        for c in letters:
            t = np.array([ord(c if i % 2 else a[0]) - 33 for a, b in word_pairs])
            raw = np.array(
                [
                    values[n % 3][2 * (n // 3) + int(a[-1] != c)]
                    for n, (a, _) in enumerate(word_pairs)
                ]
            )
            s = metrics(raw, c, t)
            out.append(np.stack([s[k] for k in fields], 1))
        return np.stack(out, 1)

    base = read("live", "ref")
    valid = True
    for margin in base[:, :, 4].T:
        valid &= sum(margin > 0) >= 80 and all(
            sum(g > 0) >= 17 and sum(g) > 0 for g in np.split(margin, 4)
        )
    assert bool(valid) == fr["baseline"]["eligible"]

    def verify(z, stats):
        for j, c in enumerate(letters):
            for ix, k in enumerate(fields):
                v = z[:, j, ix]
                assert stats[c][k] == (v.sum() if k == "strict" else v.mean())
        s = base[:, :, 3].astype(bool)
        t = z[:, :, 3].astype(bool)
        assert stats["lost"] == (s & ~t).sum() and stats["gained"] == (t & ~s).sum()
        assert stats["pairs"] == t.all(1).sum()
        return z

    live = {k: verify(read("live", k), row) for k, row in fr["live"].items()}
    items, gates = {}, {}

    def add(prefix, z, gate, half=False):
        gates[prefix] = bool(gate)
        for j, c in enumerate(letters):
            for ix, k in enumerate(fields):
                if not half or ix in (0, 2):
                    items[prefix + "." + c + "." + k] = np.stack(
                        [a[:, j, ix] for a in z], 1
                    )

    for e, s in [("U1", "rest"), ("R1", "only")]:
        geo = all(
            rotation_passes([g])
            for job in screens
            for side in job["rows"][i + 2]["geometry"][e]
            for g in side
        )
        assert geo == fr["geometry"][e]["matched"]
        ok = geo and valid
        dest = ["ref", e + ".plus", e + ".minus"]
        start = [read("start", e, k) for k in dest]
        add(e + "_total", [live[k] - live[s] for k in dest], ok)
        add(e + "_value", [live[k] - a for k, a in zip(dest, start, strict=True)], ok)
        y = verify(start[0], fr["stats"][e]["base"])
        for n in ("1", "2", "4", "8", "16", "32"):
            prefix = e + "_" + n + "_"
            matched = {}
            for k in ("ref", "insert", "block", "erase"):
                path = [k] if k == "ref" else [e, k]
                gram = reach(["sizes", n, 0, *path, "grams"])
                matched[k] = all(rotation_passes([g]) for array in gram for g in array)
                assert matched[k] == fr["diagnostics"][e][n][k]["matched"]
            target = fr["stats"][e][n]
            all_changes = []
            for control in range(5):
                j, d = (0, control) if control < 3 else (control - 2, 0)
                a = read("sizes", n, j, e, "insert", "scores", d)
                b = read("sizes", n, j, e, "block", "scores", d)
                before = read("sizes", n, j, e, "erase", "scores", d)
                after = read("sizes", n, j, "ref", "scores", d)
                if not control:
                    for k, z in zip(
                        ("insert", "block", "eraseStart", "eraseEnd"),
                        (a, b, before, after),
                        strict=True,
                    ):
                        verify(z, target[k])
                all_changes.append(
                    (a - y, base - b, (base - after) + (before - y), base - after)
                )
            for k, eff in zip(
                ("insert", "block", "delete", "natural"),
                zip(*all_changes, strict=True),
                strict=True,
            ):
                gate = ok and (
                    matched[k]
                    if k in ["insert", "block"]
                    else matched["ref"] and (k == "natural" or matched["erase"])
                )
                add(prefix + k, eff[:3], gate)
                add(
                    prefix + "peer" + k.capitalize(),
                    (eff[0], eff[3], eff[4]),
                    ok and min(ratios[n]) >= 0.95 and max(ratios[n]) <= 1.05,
                )
                if k != "natural":
                    add(
                        prefix + "half" + k.capitalize(),
                        (eff[0] + (y - base) * 0.5, *eff[1:3]),
                        gate,
                        True,
                    )
    assert gates == fr["gates"]
    return items, gates


@pytest.mark.skipif(
    not (p.ROOT / "pivot-fennel.json").exists(), reason="private report"
)
def test_complete_results_rebuilt_in_prompt_order():
    report = json.loads((p.ROOT / "pivot-fennel.json").read_bytes())
    for name, h in report["hashes"].items():
        assert hashlib.sha256((p.ROOT / name).read_bytes()).hexdigest() == h
    assert report["spec"] == p.spec()
    jobs = [
        json.loads((p.ROOT / f"pivot-565/fennel-{j}.json").read_bytes())
        for j in range(3)
    ]
    screens = [
        json.loads((p.ROOT / f"pivot-565/screen-{j}.json").read_bytes())
        for j in range(3)
    ]
    rank = report["rank"]
    total = np.array([[v["screen"] for v in r["rows"][:2]] for r in screens]).sum(
        (0, 1, 2)
    )
    means = (
        np.array([[v["screen"] for v in r["rows"][:2]] for r in screens]).sum((0, 2))
        / 96
    )
    assert np.array_equal(means, rank["means"])
    assert rank["rank"] == sorted(range(512), key=lambda k: (-sum(means[:, k]), k))
    exact = sorted(range(512), key=lambda k: (-total[k], k))
    assert np.array_equal(total[exact], total[rank["rank"]])
    groups = rank["groups"]
    assert groups[0] == rank["rank"][:32] and len(set(np.ravel(groups))) == 96
    norm = np.array(screens[0]["norm"])
    # Independently match peer columns, including all exact ties and prefixes.
    for ranking in (rank["rank"], exact):
        pool = set(ranking[32:])
        peers = [ranking[:32], [], []]
        for ch in peers[0]:
            for g in peers[1:]:
                pick = min(pool, key=lambda k: (abs(norm[k] - norm[ch]), k))
                pool.remove(pick)
                g.append(pick)
        for n in p.SIZES:
            assert all(
                sorted(a[:n]) == sorted(b[:n])
                for a, b in zip(peers, groups, strict=True)
            )
    for n in p.SIZES:
        weights = [np.sqrt(sum(norm[g[:n]] ** 2)) for g in groups]
        assert np.allclose(rank["ratios"][str(n)], weights[1:] / weights[0])
    count = 0
    samples = (
        np.random.default_rng(p.SEED)
        .multinomial(96, [1 / 96] * 96, 10000)
        .astype(float)
    )
    for i, group in enumerate(("AC1", "AC2", "BD1", "BD2")):
        for m, cue in enumerate(("first", "last")):
            tag = group + "." + cue + "."
            a, s = direct(
                jobs, screens, i * 4 + m, report["frames"][tag + "copy"], rank["ratios"]
            )
            b, t = direct(
                jobs,
                screens,
                i * 4 + m + 2,
                report["frames"][tag + "report"],
                rank["ratios"],
            )
            count += audit(a, s, report["trials"][tag + "copy"])
            count += audit(b, t, report["trials"][tag + "report"])
            intervals(a, report["trials"][tag + "copy"], samples)
            intervals(b, report["trials"][tag + "report"], samples)
    assert count == report["tails"] == 109824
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
