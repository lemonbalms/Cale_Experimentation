"""Paired contrasts for two product donors, host background and native behavior."""

import numpy as np

from experiments.cale import pivot_alder_factor as older
from experiments.cale import pivot_beech as p
from experiments.cale import pivot_beech_data as data
from experiments.cale.causal_stats import check

DIRECTIONS = {"pos": 1, "neg": -1}
METRICS = ("S", "C", "CA", "margin", "win")
NULLS = ("plus", "minus")
NAMES = (*p.FACTORS, "remove", "interaction", "foreign")


def sign(x, family=p.FAMILY):
    check(x.shape == (96,) and np.isfinite(x).all(), "one paired vote")
    y = np.sign(x).astype(int)
    a, b = int((y > 0).sum()), int((y < 0).sum())
    prob = older.tail(a, b)
    blocks = y.reshape(4, 24).sum(1).tolist()
    return {
        "for": a,
        "against": b,
        "p": prob,
        "blocks": blocks,
        "pass": prob < 0.025 / family and min(blocks) > 0,
    }


def contrasts(x, rivals, valid, family=p.FAMILY):
    tests = {}
    ok = {}
    for direction, s in DIRECTIONS.items():
        for name, y in {"zero": 0, **rivals}.items():
            tests[direction + "." + name] = sign(s * x - abs(y), family)
        ok[direction] = bool(
            valid
            and all(
                rec["pass"]
                for key, rec in tests.items()
                if key.startswith(direction + ".")
            )
        )
    return {
        "valid": bool(valid),
        "mean": float(x.mean()),
        "null_mae": {k: float(abs(y).mean()) for k, y in rivals.items()},
        "verdict": ok,
        "tests": tests,
    }


def metrics(v, truth):
    margin = data.margin(v, truth)
    return np.stack(
        (
            v[:, 2] - v[:, 9],
            v[:, 2],
            v[:, 2] - v[:, 0],
            margin,
            (margin > 0).astype(float),
            v[:, 2] - v[:, 10],
            v[:, 2] - v[:, 11],
        ),
        axis=1,
    )


def behavior(start, end):
    before, after = start[:, 4] > 0, end[:, 4] > 0
    return {
        "before": int(before.sum()),
        "after": int(after.sum()),
        "lost": int((before & ~after).sum()),
        "gained": int((~before & after).sum()),
        "ties": int((end[:, 3] == 0).sum()),
        "margin": [float(start[:, 3].mean()), float(end[:, 3].mean())],
    }


def panel(jobs, i, k, truth, columns):
    def col(*keys):
        return data.read(jobs, i, *keys)[:, 1]

    root = ("changes", k)

    def scores(*keys):
        return metrics(col(*keys), truth)

    native = scores("native")
    v = {q: scores(*root, "grid", q, "logits") for q in data.GRID}
    v["foreign"] = scores("foreign", k, "logits")
    endpoints = {q: (native, v[q]) for q in (*p.FACTORS, "foreign")}
    endpoints["remove"] = (v["omit"], v["all"])
    origins = {**{q: (*root, "grid", q) for q in p.FACTORS}, "foreign": ("foreign", k)}
    if k.startswith("pulse"):
        endpoints["repair"] = (scores(*root, "live"), scores(*root, "repair", "logits"))
        origins["repair"] = (*root, "repair")
    effects = {name: b - a for name, (a, b) in endpoints.items()}
    effects["interaction"] = effects["pair"] - effects["58"] - effects["82"]
    rotations = {}
    if k in p.DOSES:
        for key, path in origins.items():
            rotations[key] = {
                s: scores(*path, "rotated", s) - endpoints[key][0] for s in NULLS
            }
    before = col("operands")
    after = col(*root, "operands")
    change = after[..., 2] - before[..., 2]
    foreign = col("foreign", k, "realized")
    stages = {}
    for name, values in (
        ("58", change[:, 0:1]),
        ("82", change[:, 1:]),
        ("pair", change),
        ("foreign", foreign),
    ):
        matrix = (
            columns[:1] if name == "58" else columns[1:] if name == "82" else columns
        )
        # Read before and after the non-linear mixer using the same two directions.
        ideal = values @ matrix
        stages[name + ".ideal"] = ideal
        if k in p.DOSES:
            a = col(*origins[name], "projections")
            for index, label in enumerate(("down", "frozen", "mixed")):
                stages[name + "." + label] = a[:, index]
    return {
        "effects": effects,
        "rotations": rotations,
        "stages": stages,
        "delta": after - before,
        "foreign": foreign,
        "outcomes": {key: behavior(*v) for key, v in endpoints.items()},
    }


def test_effect(item, plus, minus, rotations, valid):
    out = {}
    for j, q in enumerate(METRICS):
        controls = {"up.plus": plus[:, j], "up.minus": minus[:, j]}
        if q == "S":
            controls.update({"row.plus": item[:, 5], "row.minus": item[:, 6]})
        controls.update({"write." + side: x[:, j] for side, x in rotations.items()})
        out[q] = contrasts(item[:, j], controls, valid)
    return out


def evaluate(rows, geometry, base_ok):
    center, plus, minus = rows
    effects, traces = {}, {}
    gate = (
        base_ok
        and geometry["dose"]["matched"]
        and geometry["input"]["group"]["matched"]
    )
    for name, x in center["effects"].items():
        valid = gate
        if name == "foreign":
            valid = valid and geometry["transfer"]["matched"]
        if name in geometry["rotations"]:
            valid = valid and geometry["rotations"][name]["group"]["matched"]
        effects[name] = test_effect(
            x,
            plus["effects"][name],
            minus["effects"][name],
            center["rotations"].get(name, {}),
            valid,
        )
        for j, key in enumerate(METRICS):
            traces[name + "." + key] = x[:, j]
    stages = {}
    for label, matrix in center["stages"].items():
        for j, key in enumerate(("C", "S")):
            value = matrix[:, j]
            name = label + "." + key
            traces[name] = value
            if label.endswith(".ideal"):
                controls = {
                    k: r["stages"][label][:, j]
                    for k, r in zip(NULLS, (plus, minus), strict=True)
                }
                ok = gate and (
                    not name.startswith("foreign.") or geometry["transfer"]["matched"]
                )
                stages[name] = contrasts(value, controls, ok)
            else:
                stages[name] = {
                    "mean": float(value.mean()),
                    "positive": int((value > 0).sum()),
                    "negative": int((value < 0).sum()),
                }
    for j, key in enumerate(("58", "82")):
        for l, field in enumerate(("act", "up", "product")):
            name = key + "." + field
            values = center["delta"][:, j, l]
            traces[name] = values
            stages[name] = contrasts(
                values,
                {
                    s: r["delta"][:, j, l]
                    for s, r in zip(NULLS, (plus, minus), strict=True)
                },
                gate,
            )
    return {
        "valid": gate,
        "geometry": geometry,
        "effects": effects,
        "stages": stages,
        "outcomes": center["outcomes"],
    }, traces


def attribution(first, last):
    # Rows correspond to host, columns to the donor cue.
    ff, fl = first["pair"], first["foreign"]
    lf, ll = last["foreign"], last["pair"]
    donor = ((ff - fl) + (lf - ll)) / 2
    host = ((ff - lf) + (fl - ll)) / 2
    interaction = (ff - fl) - (lf - ll)
    check(np.array_equal(donor + host, ff - ll), "cue partition")
    return {"donor": donor, "host": host, "interaction": interaction}


def split(arms, valid):
    changed, plus, minus = [
        attribution(a["effects"], b["effects"]) for a, b in zip(*arms, strict=True)
    ]
    result, traces = {}, {}
    for key, x in changed.items():
        result[key] = test_effect(x, plus[key], minus[key], {}, valid)
        for j, name in enumerate(METRICS):
            traces[key + "." + name] = x[:, j]
    for key, other in (("donor", "host"), ("host", "donor")):
        result[key + "_over_" + other] = {
            name: contrasts(changed[key][:, j], {other: changed[other][:, j]}, valid)
            for j, name in enumerate(METRICS)
        }
    return result, traces


def intervals(rows, seed=p.SEED):
    check(len(rows) == 4, "four wordings")
    keys = list(rows[0])
    mean = np.stack([[r[k] for k in keys] for r in rows]).mean(0)
    check(mean.shape == (len(keys), 96), "same stems")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(96, np.full(96, 1 / 96), size=10000)
    low, high = np.quantile(weights @ mean.T / 96, [0.025, 0.975], axis=0)
    return {
        key: [float(z.mean()), float(a), float(b)]
        for key, z, a, b in zip(keys, mean, low, high, strict=True)
    }


def combine(rows):
    check(len(rows) == 4, "replication")
    return {
        target: {
            metric: {
                direction: all(r[target][metric]["verdict"][direction] for r in rows)
                for direction in DIRECTIONS
            }
            for metric in columns
        }
        for target, columns in rows[0].items()
    }
