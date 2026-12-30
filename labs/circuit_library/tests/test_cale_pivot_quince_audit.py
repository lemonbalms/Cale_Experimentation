"""Audit the trial from unsorted native top tokens, never from report utilities."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, groups, rotation_passes, tail

from experiments.cale import pivot_quince as p


def fetch(jobs, i, c):
    rows = []
    offset = i // 8 * 96
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        idx = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[idx % 2][-1] == c
        rows.append((jobs[j % 3][i], idx, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def measure(raw, t, c):
    truth = raw[t - 32 if t < 36 else 4]
    win = t == raw[5]
    margin = truth - raw[8 if win else 7]
    choice = ord(c) - 65
    return [
        truth - raw[9],
        margin,
        win,
        margin > 0,
        raw[choice] - raw[choice ^ 2],
        raw[5],
    ]


def read(rows, path, c):
    def vector(k):
        return np.array(
            [measure(r["routes"][path]["scores"][k][n], t, c) for r, n, t in rows]
        )

    source = vector("source")
    endpoints = []
    for key in ("actual", "plus", "minus"):
        last = vector(key + ".full")
        pairs = [(last, source)]
        for group in ("0", "3", "03"):
            x, y, z = (
                vector(key + "." + k + group) for k in ("direct", "gate", "both")
            )
            pairs.extend([(last, x), (last, y), (last, z), (y, z), (x, z)])
        endpoints.append(pairs)
    return np.array(endpoints).transpose(3, 1, 0, 2, 4)


def matched(both, path):
    for part in groups(both):
        m = np.array([r["routes"][path]["streams"][n] for r, n, _ in part])
        if not rotation_passes(m.sum(1)):
            return False
        for j in range(4):
            if j == 1 and path == "skip":
                assert not m[:, j].any()
            elif not rotation_passes(m[:, j]):
                return False
    return True


def votes(record, x, keep, valid):
    assert valid == record["eligible"] and record["n"] == int(sum(keep))
    for sign, stats in zip((1, -1), record["stats"], strict=True):
        required = np.ones((16, 5), bool)
        for variant in range(3):
            v = sign * x[:, :, 0, :5]
            if variant:
                v -= np.abs(x[:, :, variant, :5])
            v[~keep] = 0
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
        assert np.array_equal(stats["pass"], required & (valid and sum(keep) >= 24))
    return 2 * 3 * 16 * 5


def audit_panel(panel, a, b):
    assert panel["n"] == len(a)
    if not len(a):
        return
    d = a - b
    assert np.allclose(d[:, :, :, :5].mean(0), panel["mean"], rtol=0, atol=1e-12)
    for name, z in (
        ("flips", a[..., 5] != b[..., 5]),
        ("gains", d[..., 2] > 0),
        ("losses", d[..., 2] < 0),
        ("strict_gain", d[..., 3] > 0),
        ("strict_loss", d[..., 3] < 0),
    ):
        assert np.array_equal(panel[name], z.sum(0))
    for name, z in (("before", b[:, :, 0]), ("after", a[:, :, 0])):
        m = panel[name]
        for key, values in (
            ("correct", z[..., 2]),
            ("strict", z[..., 3]),
            ("ties", z[..., 1] == 0),
        ):
            assert np.array_equal(m[key], values.sum(0))
        assert np.allclose(m["margin"], z[..., 1].mean(0))


@pytest.mark.skipif(
    not (p.ROOT / "pivot-quince.json").exists()
    and not any((p.ROOT / "pivot-529").glob("quince-*.json")),
    reason="requires local measurements",
)
def test_rebuild_rotations_bands_top_tokens_and_every_signed_test():
    d = json.loads((p.ROOT / "pivot-quince.json").read_bytes())
    assert d["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-529/quince-{j}.json"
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
    n = 0
    for group, panel in enumerate(("AC1", "AC2", "BD1", "BD2")):
        for cue in ("first", "last"):
            for path in ("scalar", "shared", "write", "skip", "joint"):
                collected = []
                for frame in range(4):
                    i = group * 8 + 2 * frame + (cue == "last")
                    rows = [fetch(jobs, i, c) for c in panel[:2]]
                    ok = blocks(rows)
                    geo = matched(rows, path)
                    assert ok == d["checks"][str(i)]["baseline"]["eligible"]
                    assert geo == d["checks"][str(i)]["geometry"][path]["matched"]
                    for c, items in zip(panel[:2], rows, strict=True):
                        y = read(items, path, c)
                        collected.append(y)
                        delta = y[..., 0, :] - y[..., 1, :]
                        near = abs(y[:, 0, 0, 0, 1]) <= 2
                        for band, keep in (
                            ("all", np.ones(96, bool)),
                            ("near", near),
                            ("far", ~near),
                        ):
                            key = f"{c}.{cue}.{path}.{band}"
                            record = d["frames"][f"{i}.{key}"]
                            n += votes(record, delta, keep, ok and geo)
                            tally[key].append([s["pass"] for s in record["stats"]])
                z = np.concatenate(collected)
                near = abs(z[:, 0, 0, 0, 1]) <= 2
                for k, v in (("all", z), ("near", z[near]), ("far", z[~near])):
                    audit_panel(
                        d["panels"][f"{panel}.{cue}.{path}.{k}"],
                        v[..., 0, :],
                        v[..., 1, :],
                    )
    assert n == d["tails"] == 460800
    assert set(tally) == set(d["votes"])
    for k, z in tally.items():
        assert len(z) == 8 and np.array_equal(np.sum(z, 0), d["votes"][k])
