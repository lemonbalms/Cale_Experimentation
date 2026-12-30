"""Independent scoring from job order with explicit stem, cue and rival indices."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_cress as p


def rows(data, i, z, *path):
    out = []
    for n in range(96):
        item = data[n % 3][i]
        for k in path:
            item = item[k]
        out.append(item[n // 3 * 2 + z])
    return np.array(out)


def slice_stats(i, z, jobs, traces, frame):
    group = i // 4 % 3
    target = np.array([ord(pair[z][5 * (i % 2)]) - 33 for pair in p.words(i)])
    direction = 1 if (target == 33).all() else -1
    assert ((target == 33) == (direction == 1)).all()

    def metric(a, truth=target):
        own = a[:, 5] == truth
        strict = own & (a[:, 7] > a[:, 8])
        margin = a[:, 4] - np.where(own, a[:, 8], a[:, 7])
        return np.column_stack([direction * a[:, 1], a[:, 4] - a[:, 9], margin, strict])

    def allow(x):
        return bool(
            x[:, 3].sum() >= 80
            and all(y[:, 2].sum() > 0 and y[:, 3].sum() >= 17 for y in np.split(x, 4))
        )

    y = rows(jobs, i, z, "baseline")
    base = metric(y)
    opposite = np.array([ord(pair[z][5 * (1 - i % 2)]) - 33 for pair in p.words(i)])
    other = metric(rows(jobs, i ^ 1, z, "baseline"), opposite)
    ok = allow(base) and allow(other)
    assert ok == frame["paired"] and allow(base) == frame["qualified"]
    assert frame["wins"] == [sum(q[:, 3]) for q in np.split(base, 4)]
    rival = np.array([ord(v[z]) - 33 for v in p.rival(i)])
    if group != 1:
        assert np.array_equal(opposite, rival)
    else:
        assert (
            np.array_equal(opposite, target) and ((rival == 33) == (target != 33)).all()
        )
    pred = rows(jobs, i, z, "prediction")
    wrong = (y[:, 7] > y[:, 8]) & ((y[:, 5] == 33) != (target == 33))
    hits = [int(q.sum()) for q in np.split(pred == direction, 4)]
    assert frame["reader"] == {
        "hits": hits,
        "passed": sum(hits) >= 87 and min(hits) >= 21,
        "err": int(wrong.sum()),
        "follow": int((wrong & (pred == direction)).sum()),
        "top": int((wrong & (pred == -direction)).sum()),
        "ties": int((y[:, 7] == y[:, 8]).sum()),
        "abstain": int((pred == 0).sum()),
    }
    effects, flags = {}, {}
    names = ["B", "gap", "margin", "strict", "scalar"]

    def add(tag, values, valid):
        flags[tag] = bool(valid)
        for j in range(values.shape[2]):
            effects[tag + "." + names[j]] = values[:, :, j].T

    diff = []
    for name in ["up", "other", "fixed", "gate", "both"]:
        x = metric(rows(jobs, i, z, "arms", name)) - base
        assert frame["means"][name] == x.mean(0).tolist()
        assert frame["moves"][name] == [int(sum(x[:, 3] < 0)), int(sum(x[:, 3] > 0))]
        diff.append(x)
    direct = np.stack(diff[:3])
    add(f"{z}_direct", direct, ok)
    g, u, v, w = [rows(jobs, h, z, k) for h in (i, i ^ 1) for k in ("gate", "up")]
    prod = [(g * w - g * u).mean(), (v * u - g * u).mean(), (v * w - g * u).mean()]
    logit = [direction * q[:, 0].mean() for q in (diff[0], diff[3], diff[4])]
    assert (
        frame["interaction"]["product"] == prod
        and frame["interaction"]["logit"] == logit
    )
    assert frame["interaction"]["cancel"] == all(
        2 * abs(t[2]) < max(abs(t[0]), abs(t[1])) for t in [prod, logit]
    )
    all_scores = metric(rows(jobs, i, z, "full"))
    full = rows(traces, i, z, "full")
    assert (
        frame["means"]["full"]
        == np.r_[(all_scores - base).mean(0), direction * (u - full).mean()].tolist()
    )
    for op in ("part", "need"):
        effects_op = []
        for j in range(5):
            scores = metric(rows(jobs, i, z, "paths", op, j))
            pval = rows(traces, i, z, "paths", op, "up", j)
            if op == "part":
                x = np.column_stack([scores - base, direction * (u - pval)])
            else:
                x = np.column_stack([all_scores - scores, direction * (pval - full)])
            effects_op.append(x)
        assert frame["means"][op] == effects_op[0].mean(0).tolist()
        grams = [np.asarray(t[i]["paths"][op]["geo"][z]["gram"]) for t in traces]
        rot = all(rotation_passes([a[:3, :3]]) for a in grams)
        peer = all(
            a[0, 0] > 0 and 0.95**2 * a[0, 0] <= a[k, k] <= 1.05**2 * a[0, 0]
            for k in [3, 4]
            for a in grams
        )
        e = np.sum([t[i]["paths"][op]["geo"][z]["energy"] for t in traces], 0)
        assert np.array_equal(e, frame["energy"][op])
        add(f"{z}_{op}_rotate", np.stack(effects_op[:3]), ok and rot)
        add(f"{z}_{op}_peer", np.stack(effects_op)[[0, 3, 4]], ok and peer)
    assert frame["gates"] == flags
    return effects, flags, direct[:, :, 3].T


@pytest.mark.skipif(
    not (p.ROOT / "pivot-cress.json").exists()
    and not any((p.ROOT / "pivot-597").glob("cress-*.json")),
    reason="requires private scores",
)
def test_all_signs_eligibility_and_pooled_net_by_stem():
    def read(k):
        return json.loads((p.ROOT / k).read_bytes())

    d = read("pivot-cress.json")
    for k, v in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == v
    jobs, traces = [
        [read(f"pivot-597/{name}-{j}.json")["rows"] for j in range(3)]
        for name in ("cress", "trace")
    ]
    samples = np.random.default_rng(778597).multinomial(96, [1 / 96] * 96, 10000)
    n = 0
    pool = np.zeros((2, 96, 3))
    sums = {k: 0 for pair in p.CODES for k in pair}
    for i in range(24):
        key = f"{i // 12 + 1}.{('change', 'same', 'absent')[i // 4 % 3]}.{('state', 'print')[i // 2 % 2]}.{i % 2}"
        v, g = {}, {}
        for z in range(2):
            data, flags, moves = slice_stats(
                i, z, jobs, traces, d["frames"][key][str(z)]
            )
            v.update(data)
            g.update(flags)
            pool[i // 12] += moves
            sums[p.CODES[i // 4 % 3][z]] += int(moves[:, 0].sum())
        trial = d["trials"][key]
        n += audit(v, g, trial)
        intervals(v, trial, samples)
    for t, x in zip(d["pooled"], pool, strict=True):
        n += audit({"all.strict": x}, {"all": True}, t)
        intervals({"all.strict": x}, t, samples)
    assert n == d["tails"] == 6924 and sums == d["by_code"]
    assert d["general"] == (
        min(sums.values()) >= 0
        and all(t["verdict"]["all.strict"] == 1 for t in d["pooled"])
    )
    for c, decision in d["passing"].items():
        frames = [
            row
            for k, b in d["frames"].items()
            if k.split(".")[1] == c
            for row in b.values()
        ]
        for op in ("part", "need", "direct"):
            for field, val in decision[op].items():
                votes = {
                    x
                    for k, v in d["trials"].items()
                    if k.split(".")[1] == c
                    for label, x in v["verdict"].items()
                    if label.split("_")[1].split(".")[0] == op
                    and label.endswith("." + field)
                }
                assert votes and val == (votes.pop() if len(votes) == 1 else 0)
        assert decision["cancel"] == all(r["interaction"]["cancel"] for r in frames)
        assert decision["reader"] == all(r["reader"]["passed"] for r in frames)
        passed = c == "change" and all(
            decision[k][m] == 1 for k in ("part", "need") for m in ("gap", "scalar")
        )
        assert decision["path"] == passed
        majority = passed and all(
            0 < r["means"]["full"][j] <= 2 * r["means"][k][j]
            for r in frames
            for k in ("part", "need")
            for j in (1, 4)
        )
        assert majority == decision["majority"]
