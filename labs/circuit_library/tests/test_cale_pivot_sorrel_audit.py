"""Audit the trial from unsorted native top tokens, never from report utilities."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, rotation_passes, tail

from experiments.cale import pivot_sorrel as p


def fetch(jobs, i, c):
    rows = []
    offset = i // 8 * 96
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        idx = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[idx % 2][-1] == c
        rows.append((jobs[j % 3][i], idx, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def read(rows, c):
    values = [(r["routes"]["cross"]["scores"], n, t) for r, n, t in rows]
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
                win,
                ~unique,
                y[:, 5],
            )
        )
    return tables


def votes(record, x, valid):
    for sign, stats in zip((1, -1), record, strict=True):
        required = np.ones((x.shape[1], 4), bool)
        for variant in range(3):
            v = sign * x[:, :, 0, :4]
            if variant:
                v -= np.abs(x[:, :, variant, :4])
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
    return 2 * 3 * x.shape[1] * 4


def reconstruct(t, h):
    effects = {}
    for role in ("host", "P", "T", "fixed", "all", "background", "absolute"):
        for d in range(1, 4):
            k = role + str(d)
            effects[k] = np.stack(
                [
                    t[k + "." + v][:, :4] - t[k + ".start"][:, :4]
                    for v in ("actual", "plus", "minus")
                ],
                1,
            )
    if h in (0, 3):
        for mode in ("single", "prefix"):
            for step in p.STEPS:
                k = mode + "." + step
                effects[k] = np.stack(
                    [
                        t[k + "." + v][:, :4] - t["fixed3.start"][:, :4]
                        for v in ("actual", "plus", "minus")
                    ],
                    1,
                )
    for axis in ("unique02", "unique3"):
        for k in ("host", "P", "PT"):
            key = axis + "." + k
            effects[key] = np.stack(
                [
                    t[axis + "." + v + "." + k][:, :4] - t[k][:, :4]
                    for v in ("actual", "plus", "minus")
                ],
                1,
            )
        for k in ("P", "PT"):
            effects[axis + ".net" + k] = (
                effects[axis + "." + k] - effects[axis + ".host"]
            )
    return effects


def outcome_table(t, frame):
    assert set(frame["outcomes"]) == {
        k for k in t if not k.endswith((".plus", ".minus"))
    }
    for k, row in frame["outcomes"].items():
        y = t[k]
        assert row["strict"] == sum(y[:, 0]) and row["peer"] == sum(y[:, 2])
        assert row["margin"] == sum(y[:, 1]) / 96 and row["gap"] == sum(y[:, 3]) / 96
        assert row["correct"] == sum(y[:, 4]) and row["ties"] == sum(y[:, 5])
        assert row["flips"] == sum(y[:, 6] != t["host"][:, 6])
        assert row["winners"] == {
            str(int(i)): int(sum(y[:, 6] == i)) for i in set(y[:, 6])
        }


def matches(jobs, i, term):
    for job in jobs:
        cross = job[i]["routes"]["cross"]
        if term.startswith("unique"):
            a = term.split(".")[0]
            if not rotation_passes([cross["readers"][a]["gram"]]):
                return False
        else:
            for g in cross["streams"][term]:
                if not rotation_passes(g):
                    return False
                if not all(rotation_passes([m]) for m in g if np.any(m)):
                    return False
    return True


@pytest.mark.skipif(
    not (p.ROOT / "pivot-sorrel.json").exists()
    and not any((p.ROOT / "pivot-541").glob("sorrel-*.json")),
    reason="requires local measurements",
)
def test_unsorted_worker_scores_reconstruct_all_outcomes_and_signed_tests():
    d = json.loads((p.ROOT / "pivot-sorrel.json").read_bytes())
    assert d["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-541/sorrel-{j}.json"
        buf = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == d["hashes"][name]
        item = json.loads(buf)
        assert (
            item["job"] == j
            and item["spec"] == p.spec()
            and item["tokens"] == d["tokens"][j]
        )
        jobs.append(item["rows"])

    n = 0
    for i in range(32):
        pair = "AC" if i < 16 else "BD"
        both = [fetch(jobs, i, c) for c in pair]
        eligible = blocks(both)
        check = d["checks"][str(i)]
        assert eligible == check["baseline"]["eligible"]
        names = check["effects"]
        valid = np.array([eligible and matches(jobs, i, k) for k in names])
        assert np.array_equal(valid, check["allowed"])
        for side, c in zip(both, pair, strict=True):
            frame = d["frames"][f"{i}.{c}"]
            table = read(side, c)
            outcome_table(table, frame)
            effects = reconstruct(table, i % 8 // 2)
            assert set(effects) == set(names)
            x = np.stack([effects[k] for k in names], axis=1)
            assert np.array_equal(x.mean(0), frame["mean"])
            n += votes(frame["votes"], x, valid)
    assert n == 172032 == d["tails"]
