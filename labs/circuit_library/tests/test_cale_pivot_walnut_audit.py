"""Audit the trial from unsorted native top tokens, never from report utilities."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, groups, rotation_passes, tail

from experiments.cale import pivot_walnut as p


def fetch(jobs, i, c):
    rows = []
    offset = i // 8 * 96
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        idx = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[idx % 2][-1] == c
        rows.append((jobs[j % 3][i], idx, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def geometry(groups_by_end, observed):
    decision = {}
    for k, stats in observed.items():
        valid = True
        for group in groups(groups_by_end):
            if "." in k:
                valid &= rotation_passes(
                    [r["routes"]["cube"]["mixed"][k][n] for r, n, _ in group]
                )
            else:
                g = np.array(
                    [r["routes"]["cube"]["streams"][k][n] for r, n, _ in group]
                )
                valid &= rotation_passes(g.sum(1))
                a, b = k.split("_")
                moves02 = (("R" in a) != ("R" in b)) or (("P" in a) != ("P" in b))
                for j in range(4):
                    if j in ((0, 2) if moves02 else (3,)):
                        valid &= rotation_passes(g[:, j])
                    else:
                        assert not g[:, j].any()
        assert valid == stats["matched"]
        decision[k] = valid
    for k, (a, b) in p.INTERACTIONS.items():
        decision[k] = decision[a] and decision[b]
    return decision


def read(rows, c):
    values = [(r["routes"]["cube"]["scores"], n, t) for r, n, t in rows]
    positions = np.array([min(4, t - 32) for _, _, t in values])
    truth = np.array([t for _, _, t in values])
    tables = {}
    idx = ord(c) - 65
    for k in values[0][0]:
        y = np.array([s[k][n] for s, n, _ in values])
        target = y[np.arange(96), positions]
        win = y[:, 5] == truth
        unique = y[:, 7] > y[:, 8]
        margin = target - np.where(win, y[:, 8], y[:, 7])
        tables[k] = np.column_stack(
            (
                win & unique,
                margin,
                (y[:, 5] == 32 + (idx ^ 2)) & unique,
                y[:, idx] - y[:, idx ^ 2],
                np.zeros(96),
                win,
                ~unique,
                y[:, 5],
            )
        )
    return tables


def outcomes(tables, key, last):
    dest = 2 if last else 0
    return (
        tables["host"][:, 0]
        * tables[key + ".skip"][:, dest]
        * tables[key + ".joint"][:, dest]
        * tables[key + ".write"][:, 0]
    )


def replicate(t, last, names):
    effects = {}
    signals = {}
    for k in p.EDGES:
        x, y = k.split("_")
        for key in (x, y, k + ".plus", k + ".minus"):
            if key not in signals:
                z = np.zeros((96, 5))
                z[:, 4] = outcomes(t, key, last)
                signals[key] = z
        for part in ("write", "joint", "skip", "follow"):

            def val(v, part=part):
                return signals[v] if part == "follow" else t[v + "." + part][:, :5]

            effects[k + "." + part] = np.stack(
                [val(b) - val(x) for b in (y, k + ".plus", k + ".minus")], axis=1
            )
    for k, (a, b) in p.INTERACTIONS.items():
        for suffix in (".write", ".joint", ".skip", ".follow"):
            effects[k + suffix] = effects[a + suffix] - effects[b + suffix]
    for path in ("P", "PT", "PR", "PTR"):
        for start in (1, 3, 5, 7):
            for change in (2, 4):
                pre = path + ".m" + str(start)
                post = path + ".m" + str(start ^ change)
                k = pre + str(start ^ change)
                effects[k] = np.stack(
                    [
                        t[v][:, :5] - t[pre][:, :5]
                        for v in (post, k + ".plus", k + ".minus")
                    ],
                    axis=1,
                )
    for k in ("host", "P", "PT", "PR", "PTR"):
        ref = t["host" if k == "host" else k + ".skip"]
        edits = np.stack(
            [
                t["reader." + v + "." + k][:, :5] - ref[:, :5]
                for v in ("actual", "plus", "minus")
            ],
            axis=1,
        )
        effects["erase." + k] = edits
        if k != "host":
            effects["delta." + k] = edits - effects["erase.host"]
    assert set(effects) == set(names)
    return np.stack([effects[key] for key in names], 1)


def votes(record, x, valid):
    for sign, stats in zip((1, -1), record, strict=True):
        required = np.ones((x.shape[1], 5), bool)
        for variant in range(3):
            v = sign * x[:, :, 0, :5]
            if variant:
                v -= np.abs(x[:, :, variant, :5])
            a, b = (v > 0).sum(0), (v < 0).sum(0)
            w = np.min([np.sign(chunk).sum(0) for chunk in np.split(v, 4)], axis=0)
            prob = np.array(
                [
                    [tail(int(y + n), int(y)) for y, n in zip(ar, br, strict=True)]
                    for ar, br in zip(a, b, strict=True)
                ]
            )
            for key, obs in (("yes", a), ("no", b), ("weak", w), ("p", prob)):
                assert np.array_equal(np.array(stats[key])[:, variant], obs)
            required &= (prob < 0.025 / 524288) & (w > 0)
        assert np.array_equal(stats["pass"], required & valid[:, None])
    return 2 * 3 * x.shape[1] * 5


def panel_check(items, record, last, changes):
    def join(k):
        return np.concatenate([r[k] for r in items])

    for k, summary in record["scores"].items():
        a = join(k)
        base = join("host")
        assert summary == {
            "strict": sum(a[:, 0]),
            "margin": a[:, 1].mean(),
            "peer": sum(a[:, 2]),
            "gap": a[:, 3].mean(),
            "top": sum(a[:, 5]),
            "ties": sum(a[:, 6]),
            "flips": sum(a[:, 7] != base[:, 7]),
            "transfers": sum(a[:, 2] * base[:, 0]),
        }

    def pattern(k):
        return np.array([outcomes(t, k, last) for t in items])

    for key, got in record["patterns"].items():
        a = pattern(key)
        assert got == {
            "count": int(a.sum()),
            "ends": [int(a[::2].sum()), int(a[1::2].sum())],
            "stems": int(a.all(0).sum()),
        }
    for key, out in record["destinations"].items():
        labels = (key.split("_")[1], key + ".plus", key + ".minus")
        assert out["peer"] == [join(k + ".skip")[:, 2].sum() for k in labels]
        assert out["follow"] == [pattern(k).sum() for k in labels]
    for path, q in record["disagreement"].items():
        counts = {
            k: 0
            for k in (
                "gain",
                "loss",
                "same_peer",
                "offset",
                "different",
                "scale",
                "gate",
                "either",
                "both",
            )
        }
        for v, s, g, f in zip(
            *(join(path + ".m" + n)[:, 2] for n in "1357"), strict=True
        ):
            if v == f:
                counts["same_peer"] += int(f)
                counts["offset"] += int(s != v or g != v)
            else:
                counts["different"] += 1
                counts["gain" if f else "loss"] += 1
                counts[
                    {
                        (True, True): "either",
                        (False, False): "both",
                        (True, False): "scale",
                        (False, True): "gate",
                    }[s == f, g == f]
                ] += 1
        assert q == counts
    for k, n in record["reader_flips"].items():
        top = join("host" if k == "host" else k + ".skip")[:, 7]
        assert n == [
            sum(join("reader." + v + "." + k)[:, 7] != top)
            for v in ("actual", "plus", "minus")
        ]
    assert np.allclose(
        record["mean"], np.concatenate(changes).mean(0), rtol=0, atol=1e-12
    )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-walnut.json").exists()
    and not any((p.ROOT / "pivot-537").glob("walnut-*.json")),
    reason="requires local measurements",
)
def test_rebuild_rotations_mixer_reader_top_tokens_and_every_signed_test():
    d = json.loads((p.ROOT / "pivot-walnut.json").read_bytes())
    assert d["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-537/walnut-{j}.json"
        buf = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == d["hashes"][name]
        item = json.loads(buf)
        assert (
            item["job"] == j
            and item["spec"] == p.spec()
            and item["tokens"] == d["tokens"][j]
        )
        jobs.append(item["rows"])
    tally = defaultdict(list)
    names = d["effects"]
    n = 0
    for g, panel in enumerate(("AC1", "AC2", "BD1", "BD2")):
        param = rotation_passes([d["readers"][panel[:2]]["gram"]])
        for cue in ("first", "last"):
            last = cue == "last"
            frames, changes = [], []
            for f in range(4):
                i = g * 8 + 2 * f + int(last)
                both = [fetch(jobs, i, c) for c in panel[:2]]
                eligible = blocks(both)
                checks = d["checks"][str(i)]
                assert (
                    eligible == checks["baseline"]["eligible"]
                    and param == checks["reader"]
                )
                geo = geometry(both, checks["geometry"])
                valid = np.array(
                    [
                        eligible
                        and (
                            param
                            if name.startswith(("erase.", "delta."))
                            else geo[name]
                            if name in geo
                            else geo[name.split(".")[0]]
                        )
                        for name in names
                    ]
                )
                for c, rows in zip(panel[:2], both, strict=True):
                    tab = read(rows, c)
                    frames.append(tab)
                    x = replicate(tab, last, names)
                    changes.append(x)
                    record = d["frames"][f"{i}.{c}"]
                    n += votes(record, x, valid)
                    tally[c + "." + cue].append([s["pass"] for s in record])
            panel_check(frames, d["panels"][panel + "." + cue], last, changes)
    assert n == 370560 == d["tails"]
    for key, vals in tally.items():
        assert len(vals) == 8 and np.array_equal(np.sum(vals, 0), d["votes"][key])
