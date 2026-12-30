"""Reconstruct the exact winner with six changed logits and the unchanged top two."""

import hashlib

import numpy as np

from experiments.cale import pivot_flint as p
from experiments.cale import pivot_ribbon_report as intake
from experiments.cale import preflight
from experiments.cale.causal_stats import check

s = intake.s
r = s.r
values = r.base.r.numbers
IDS = np.array(p.IDS)
ARMS = (*p.ARMS, *p.HELD)
READ = dict(zip(p.STATES, (p.NATIVE, "core", "core.7"), strict=True))


def validate(row, i):
    check(
        set(row) == {"scores", "turns", "reader", "geometry", "restored"}
        and tuple(row["scores"]) == ARMS
        and tuple(row["turns"]) == p.CONTROLS
        and tuple(row["reader"]) == p.STATES,
        "record",
    )
    for a in row["scores"].values():
        r.base.r.screen.validate(a)
    for turns in row["turns"].values():
        r.validate_gram(turns, (64,))
    for key, arm in READ.items():
        v = row["reader"][key]
        check(tuple(v) == ("other", *p.EDITED), "reader coverage")
        top = values(v["other"]["top"], (64, 2), nonnegative=True)
        val = values(v["other"]["values"], (64, 2))
        check(
            not np.isin(top, IDS).any()
            and (top == top.astype(int)).all()
            and (top[:, 0] != top[:, 1]).all()
            and (val[:, 0] >= val[:, 1]).all(),
            "unchanged candidates",
        )
        original = row["scores"][arm]
        old = np.array(original["letters"])[:, IDS - 32]
        best = np.sort(np.hstack((old, val)), axis=1)[:, -2:][:, ::-1]
        check(np.array_equal(best, original["values"]), "top two replay")
        for k in p.EDITED:
            values(v[k], (64, 6))


def geometry(stats):
    check(tuple(stats) == p.MODES, "parameter inventory")
    records = {}
    for key, v in stats.items():
        target = p.fit.RADIUS * int(key[-1])
        gram = r.validate_gram(v["gram"], (3,))
        lengths = values(v["lengths"], (3, 6), nonnegative=True)
        leak = values(v["leak"], (3, 6), nonnegative=True)
        check(
            np.allclose(
                (lengths.reshape(3, 3, 2) ** 2).sum(2).T,
                gram.diagonal(axis1=1, axis2=2),
                rtol=0,
                atol=1e-9,
            ),
            "row norms",
        )
        check(
            len(set(v["digests"])) == 3
            and all(r.base.r.digest(x) for x in v["digests"]),
            "row digests",
        )
        ctrl = r.dose(gram)
        error = float(abs(lengths / target - 1).max())
        records[key] = {
            **ctrl,
            "error": error,
            "leak": float(leak.max()),
            "valid": bool(ctrl["matched"] and error <= 0.05 and leak.max() <= 0.05),
        }
    return records


def load(root):
    jobs, meta = intake.load(root, p, "flint", 427, validate)
    path = root / "pivot-cedar.json"
    fit = preflight.read(path)
    check(
        hashlib.sha256(path.read_bytes()).hexdigest() == p.CALIBRATION
        and fit["spec"] == p.fit.spec()
        and not set(meta["tokens"]).intersection(fit["tokens"]),
        "calibration",
    )
    stats = jobs[0][0]["geometry"]
    check(
        all(
            v["geometry"] == stats and v["restored"] == fit["head"]
            for j in jobs
            for v in j
        ),
        "fixed edits and restoration",
    )
    return jobs, {
        **meta,
        "spec": p.spec(),
        "doses": geometry(stats),
        "geometry": stats,
        "restored": fit["head"],
    }


def choose(logits, top, val, answer, endpoint, original):
    # Preserve the full set of tied maxima for agreement checks. Outside tokens never change.
    high = np.maximum(logits.max(-1), val[..., 0])
    eq = logits == high[..., None]
    other = val[..., 0] == high
    tie = (eq.sum(-1) + other + (val[..., 1] == high)) > 1
    winner = np.where(tie, -1, np.where(other, top[..., 0], IDS[logits.argmax(-1)]))
    mask = (eq * (1 << np.arange(6))).sum(-1) + 64 * other
    ch = IDS[endpoint : endpoint + 2]
    return {
        "C": winner == answer,
        "T": original & (winner == ch[::-1]),
        "gap": (logits[..., endpoint] - logits[..., endpoint + 1]) * [1, -1],
        "mask": mask,
        "tie": tie,
    }


def align(jobs, i, *, plan=p):
    g = i // 8
    panel = plan.PANELS[g]
    check(panel == p.PANELS[g], "vocabulary pair")
    words = plan.pairs()[96 * g : 96 * (g + 1)]
    flip = [x[-1] != panel[0] for x, y in words]
    correct = (
        np.array([[ord(x[0]) - 33] * 2 for x, _ in words])
        if not i % 2
        else np.tile(IDS[2 * g : 2 * g + 2], (96, 1))
    )

    def col(f):
        data = r.base.order([np.asarray(f(job[i])).reshape(32, 2, -1) for job in jobs])
        data[flip] = data[flip, ::-1]
        return data

    controls = {
        k: r.turns(col(lambda v, k=k: v["turns"][k]).reshape(96, 2, 3, 3))
        for k in p.CONTROLS
    }
    arms = {}
    for k in ARMS:
        batch = [job[i]["scores"][k] for job in jobs]
        raw = r.base.measure(batch, words, not i % 2, panel)
        top = col(lambda v, k=k: v["scores"][k]["top"])
        vals = col(lambda v, k=k: v["scores"][k]["values"])
        win = np.where(vals[..., 0] > vals[..., 1], top[..., 0], -1)
        if k == p.NATIVE:
            orig = raw["lead"] > 0
        arms[k] = {
            "C": raw["lead"] > 0,
            "lead": raw["lead"],
            "gap": raw["diff"] * [1, -1],
            "T": orig & (win == IDS[2 * g : 2 * g + 2][::-1]),
        }
    edits = {scope: {k: {} for k in p.EDITED} for scope in (*p.SCOPES, "foreign")}
    native = {}
    own = np.arange(6) // 2 == g
    for state, arm in READ.items():
        z = col(lambda v, arm=arm: v["scores"][arm]["letters"])[..., IDS - 32]
        top = col(lambda v, state=state: v["reader"][state]["other"]["top"])
        val = col(lambda v, state=state: v["reader"][state]["other"]["values"])
        base = choose(z, top, val, correct, g * 2, orig)
        check(
            all(np.array_equal(base[k], arms[arm][k]) for k in ("C", "T", "gap")),
            "original decisions",
        )
        native[state] = base
        for mode in p.EDITED:
            joint = col(lambda v, state=state, mode=mode: v["reader"][state][mode])
            for scope, x in (
                ("own", np.where(own, joint, z)),
                ("foreign", np.where(own, z, joint)),
                ("joint", joint),
            ):
                edits[scope][mode][state] = choose(x, top, val, correct, g * 2, orig)
    return {
        "arms": arms,
        "baseline": r.base.cube.prev.prev.eligibility(arms[p.NATIVE]),
        "turns": controls,
        "native": native,
        "edits": edits,
    }
