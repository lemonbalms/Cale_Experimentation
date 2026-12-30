"""Recompute outcomes, donors and every inference from unmerged worker order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_cassia as p


def audit_slice(i, z, frame, trace, jobs):
    words = p.words(i)
    positions = [(0, 5), (2, 3), (2, 3)][i // 4 % 3]

    def read(ix, offset, *keys):
        rows = []
        for n in range(96):
            v = jobs[n % 3][ix]
            for key in keys:
                v = v[key]
            rows.append(v[(n // 3) * 2 + offset])
        return np.array(rows)

    def ids(ix, x):
        return np.asarray([ord(pair[x][positions[ix % 2]]) - 33 for pair in words])

    truth = ids(i, z)
    same = ids(i ^ 1, 1 - z)
    alt = ids(i ^ 1, z)
    assert np.array_equal(truth, same) and ((truth == 33) ^ (alt == 33)).all()
    sign = np.where(truth == 33, 1, -1)

    def metric(arr, answer=truth, sign=sign):
        own = arr[:, 5] == answer
        winner = own & (arr[:, 7] > arr[:, 8])
        margin = arr[:, 4] - np.where(own, arr[:, 8], arr[:, 7])
        return np.column_stack(
            [sign * arr[:, 1], sign * (arr[:, 1] - arr[:, 9]), margin, winner]
        )

    def ok(val):
        return bool(
            val[:, 3].sum() >= 80
            and all(x[:, 3].sum() >= 17 and x[:, 2].sum() > 0 for x in np.split(val, 4))
        )

    b = read(i, z, "baseline")
    base = metric(b)
    own = ok(base)
    paired = (
        own
        and ok(metric(read(i ^ 1, 1 - z, "baseline")))
        and ok(metric(read(i ^ 1, z, "baseline"), alt, -sign))
    )
    assert own == frame["qualified"] and paired == frame["paired"]
    assert frame["wins"] == [int(a[:, 3].sum()) for a in np.split(base, 4)]
    pred = read(i, z, "prediction")
    errs = (b[:, 7] > b[:, 8]) & ((b[:, 5] == 33) != (truth == 33))
    hits = [int(a.sum()) for a in np.split(pred == sign, 4)]
    assert frame["reader"] == {
        "hits": hits,
        "passed": sum(hits) >= 87 and min(hits) >= 21,
        "err": int(errs.sum()),
        "follow": int((errs & (pred == sign)).sum()),
        "top": int((errs & (pred == -sign)).sum()),
        "abstain": int((pred == 0).sum()),
        "ties": int((b[:, 7] == b[:, 8]).sum()),
    }
    values, flags = {}, {}

    def add(name, raw, fam, indices, allow):
        tag = f"{z}_{name}_{fam}"
        flags[tag] = bool(allow)
        for j, col in enumerate(
            ["B", "gap", "margin", "strict", "scalar"][: raw.shape[2]]
        ):
            values[tag + "." + col] = raw[indices, :, j].T

    for k in ("up", "gate", "both", "cut"):
        delta = np.stack(
            [
                metric(read(i, z, "arms", k, u)) - base
                for u in range(5 + int(k != "cut"))
            ]
        )
        moves = [[int((q[:, 3] < 0).sum()), int((q[:, 3] > 0).sum())] for q in delta]
        assert moves == frame["moves"][k]
        grams = [np.asarray(j[i]["gram"][k][z]) for j in jobs]
        rot = all(rotation_passes([g[:3, :3]]) for g in grams)
        peer = all(
            g[0, 0] > 0 and 0.95**2 * g[0, 0] <= g[t, t] <= 1.05**2 * g[0, 0]
            for g in grams
            for t in [3, 4]
        )
        gate = own if k == "cut" else paired
        add(k, delta, "rotate", [0, 1, 2], gate and rot)
        add(k, delta, "peer", [0, 3, 4], gate and peer)
        if k != "cut":
            add(k, delta, "same", [0, 5, 1], gate and rot)
    for k in ["A", "M", "T", "needA", "needM", "needT"]:
        r = i ^ int(len(k) > 1)
        ok_rot = all(
            rotation_passes([tr[r]["paths"][k[-1]]["gram"][z]]) for tr in trace
        )
        rows = []
        for a in range(4):
            lhs = metric(read(i, z, "paths", k, "lhs", a))
            rhs = metric(read(i, z, "paths", k, "rhs", a))
            q = z ^ int(a == 3 and r != i)
            received = read(r, q, "up")
            part = np.array(
                [
                    trace[n % 3][r]["paths"][k[-1]]["up"][a][2 * (n // 3) + q]
                    for n in range(96)
                ]
            )
            delta = (part - received) * (1 if r == i else -1)
            assert np.array_equal(delta, read(i, z, "paths", k, "delta", a))
            rows.append(np.column_stack([lhs - rhs, -delta * sign]))
        add(k, np.asarray(rows), "rotate", [0, 1, 2], paired and ok_rot)
        add(k, np.asarray(rows), "same", [0, 3, 1], paired and ok_rot)
    assert flags == frame["gates"]
    return values, flags


@pytest.mark.skipif(
    not (p.ROOT / "pivot-cassia.json").exists()
    and not any((p.ROOT / "pivot-593").glob("cassia-*.json")),
    reason="requires local measurements",
)
def test_replay_all_29952_sign_tests_and_intervals():
    def load(key):
        return json.loads((p.ROOT / key).read_bytes())

    v = load("pivot-cassia.json")
    for k, h in v["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == h
    jobs, trace = [
        [load(f"pivot-593/{name}-{j}.json")["rows"] for j in range(3)]
        for name in ["cassia", "trace"]
    ]
    samples = np.random.default_rng(778593).multinomial(96, [1 / 96] * 96, 10000)
    count = 0
    for i in range(24):
        key = f"{i // 12 + 1}.{('edge', 'middle', 'repeat')[i // 4 % 3]}.{('state', 'print')[i // 2 % 2]}.{i % 2}"
        values, flags = {}, {}
        for z in (0, 1):
            a, b = audit_slice(i, z, v["frames"][key][str(z)], trace, jobs)
            values.update(a)
            flags.update(b)
        count += audit(values, flags, v["trials"][key])
        intervals(values, v["trials"][key], samples)
    assert count == v["tails"] == 29952
    for c, summary in v["passing"].items():
        for k, z in summary.items():
            if k == "reader":
                assert z == all(
                    x["reader"]["passed"]
                    for key, group in v["frames"].items()
                    if key.split(".")[1] == c
                    for x in group.values()
                )
            else:
                for m, verdict in z.items():
                    votes = {
                        result
                        for key, t in v["trials"].items()
                        if key.split(".")[1] == c
                        for label, result in t["verdict"].items()
                        if label.split("_")[1] == k and label.endswith("." + m)
                    }
                    assert votes and verdict == (votes.pop() if len(votes) == 1 else 0)
