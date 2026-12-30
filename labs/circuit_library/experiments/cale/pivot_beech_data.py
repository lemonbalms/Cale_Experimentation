"""Check absolute endpoints, BF16 arithmetic, pair order, and realized geometry."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_alder_data as prior
from experiments.cale import pivot_beech as p
from experiments.cale import pivot_juniper_data as prev
from experiments.cale.causal_stats import check

d = prior.d
numbers = d.numbers
TOKENS = [
    "1898f5a3111650aa7e60abc6903986e5232a9ea7a7950b50fa78d520cf1a1a67",
    "d8ae0bce561df0abb4c599b8dc13bc591c972ee84e8debb8d38213aaffba70e4",
    "34a7c6603b7306ce4f6aa501e051c82fe9152b7d8ede12d70544631e8e475a22",
]
GRID = (*p.FACTORS, "all", "omit")


def bf16(x):
    # Round to nearest even after conversion to single precision.
    a = np.asarray(x, dtype=np.float32).view(np.uint32)
    y = (a + np.uint32(32767) + ((a >> 16) & 1)) & np.uint32(0xFFFF0000)
    return y.view(np.float32).astype(float)


def check_operands(values):
    z = numbers(values, (64, 2, 3))
    check(
        np.array_equal(z, bf16(z))
        and np.array_equal(z[..., 2], bf16(z[..., 0] * z[..., 1])),
        "SiLU product",
    )
    return z


def validate(row, i):
    check(
        set(row)
        == {
            "scores",
            "restored",
            "turns",
            "steps",
            "native",
            "operands",
            "calibration",
            "columns",
            "matrices",
            "foreign",
            "changes",
        }
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["changes"]) == tuple(row["foreign"]) == p.SOURCES
        and tuple(row["steps"]) == tuple(row["turns"]) == p.DOSES,
        "frame inventory",
    )
    for score in row["scores"].values():
        d.r.base.r.screen.validate(score)
    check_operands(row["operands"])
    numbers(row["columns"], (2, 2))
    for k in p.DOSES:
        gram = d.r.validate_gram(row["turns"][k], (64,))
        request, actual = numbers(row["steps"][k], (64, 2)).T
        check((actual**2 <= gram[:, 0, 0] + 1.0e-8).all(), "dose length")
        if k in ("pulse", "reverse"):
            target = 36 if k == "pulse" else -36
            check(
                (request == target).all() and (abs(actual - target) < 1.8).all(),
                "fixed dose",
            )
        else:
            check(np.array_equal(request[::2], -request[1::2]), "donor symmetry")
    batches = [row["native"]]

    def endpoint(item, rot, trace, foreign=False):
        required = {"logits"}
        if rot:
            required.update(["gram", "rotated"])
            d.r.validate_gram(item["gram"], (64,))
            check(tuple(item["rotated"]) == ("plus", "minus"), "write rotations")
            batches.extend(item["rotated"].values())
        if trace:
            required.add("projections")
            numbers(item["projections"], (64, 3, 2))
        if foreign:
            required.add("realized")
            numbers(item["realized"], (64, 2))
        check(set(item) == required, "endpoint contents")
        batches.append(item["logits"])

    for k, change in row["changes"].items():
        expected = {"operands", "grid"}
        check_operands(change["operands"])
        if k.startswith("pulse"):
            expected.update(["live", "repair"])
            batches.append(change["live"])
            endpoint(change["repair"], k == "pulse", False)
        check(set(change) == expected and tuple(change["grid"]) == GRID, "factor grid")
        for key, v in change["grid"].items():
            probe = k in p.DOSES and key in p.FACTORS
            endpoint(v, probe, probe)
        endpoint(row["foreign"][k], k in p.DOSES, k in p.DOSES, True)
    prior.compact(batches, len(batches))


def compare(scores, batch, first):
    x = np.asarray(scores)
    letters = np.asarray(batch["letters"])
    top = np.sort(x[:, [7, 8, 2]], axis=1)[:, ::-1]
    ids = np.asarray(batch["top"])
    check(
        np.array_equal(letters[:, :4], x[:, :4])
        and np.array_equal(x[:, 4], letters[np.arange(64), first - 32])
        and np.array_equal(batch["values"], top[:, :2])
        and (
            (top[:, 0] == top[:, 1])
            | (ids[:, 0] == np.where(x[:, 2] > x[:, 7], 34, x[:, 5]))
        ).all(),
        "native replay",
    )


def check_transfer(a, b):
    host = np.asarray(a["operands"])[..., 2]
    donor = np.asarray(b["operands"])[..., 2]
    for k in p.SOURCES:
        diff = np.asarray(b["changes"][k]["operands"])[..., 2] - donor
        actual = np.asarray(a["foreign"][k]["realized"])
        check(np.array_equal(actual, bf16(host + diff) - host), "foreign rounding")
    check(
        a["steps"]["cross"]
        and np.array_equal(
            np.array(a["steps"]["cross"])[:, 0], np.array(b["steps"]["core"])[:, 0]
        ),
        "exact cue dose",
    )


def load(root=p.ROOT):
    jobs, meta = prior.intake.load(root, p, "beech", 469, validate)
    ref = root / "pivot-larch.json"
    check(
        hashlib.sha256(ref.read_bytes()).hexdigest() == p.old.REFERENCE,
        "frozen reference",
    )
    base = json.loads(ref.read_bytes())
    info = base["calibration"]
    matrices = jobs[0][0]["matrices"]
    columns = jobs[0][0]["columns"]
    check(
        meta["tokens"] == TOKENS
        and set(TOKENS).isdisjoint(prev.TOKENS)
        and set(matrices) == {"gate_proj", "up_proj", "down_proj", "shared_expert_gate"}
        and all(d.r.base.r.digest(x) for x in matrices.values())
        and hashlib.sha256((json.dumps(info, indent=2) + "\n").encode()).hexdigest()
        == p.CAL,
        "calibration and tokens",
    )
    for j, job in enumerate(jobs):
        for i, row in enumerate(job):
            check(
                row["restored"] == base["weights"]
                and row["calibration"] == info
                and row["matrices"] == matrices
                and row["columns"] == columns,
                "frozen parameters",
            )
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            compare(row["native"], row["scores"][p.NATIVE], first)
            for k in ("pulse", "pulse.plus", "pulse.minus"):
                compare(row["changes"][k]["live"], row["scores"][k], first)
            check_transfer(row, job[i ^ 1])
    meta["hashes"]["pivot-larch.json"] = p.old.REFERENCE
    return jobs, {
        **meta,
        "spec": p.spec(),
        "matrices": matrices,
        "columns": columns,
        "geometry": d.geometry(info),
        "weights": base["weights"],
    }


def read(jobs, i, *keys, plan=p):
    parts = []
    for job in jobs:
        z = job[i]
        for k in keys:
            z = z[k]
        a = np.asarray(z, dtype=float)
        parts.append(a.reshape(32, 2, *a.shape[1:]))
    y = d.r.base.order(parts)
    offset = 96 * (i // 8)
    flip = [a.endswith("C") for a, _ in plan.pairs()[offset : offset + 96]]
    y[flip] = y[flip, ::-1]
    return y


def margin(x, truth, edit=2):
    # The two highest non-C logits are archived for every condition.
    c = x[..., edit]
    non_c = np.where(x[..., 5] == truth, x[..., 8], x[..., 7])
    rival = np.where(truth == 34, non_c, np.maximum(non_c, c))
    score = np.where(truth == 34, c, np.where(truth == 32, x[..., 0], x[..., 4]))
    return score - rival


def context(jobs, i, plan=p):
    offset = (i // 8) * 96
    first = np.array([ord(a[0]) - 33 for a, _ in plan.pairs()[offset : offset + 96]])
    truth = np.broadcast_to(np.array([32, 34]) if i % 2 else first[:, None], (96, 2))
    native = read(jobs, i, "native", plan=plan)
    lead = margin(native, truth)
    eligible = d.r.base.cube.prev.prev.eligibility({"lead": lead})
    preservation = {}
    for j, k in enumerate(plan.EDITS, 9):
        clean = lead > 0
        held = ((margin(native, truth, j) > 0) & clean).sum(0)
        mae = abs(native[..., j] - native[..., 2]).mean(0)
        preservation[k] = {
            "mae": mae.tolist(),
            "held": held.tolist(),
            "pass": bool(((held >= 0.95 * clean.sum(0)) & (mae <= 0.5)).all()),
        }
    gate = eligible["eligible"] and all(x["pass"] for x in preservation.values())
    return truth[:, 1], {
        "valid": gate,
        "eligibility": eligible,
        "preserved": preservation,
        "native": (lead > 0).sum(0).tolist(),
    }


def pooled_error(ideal, actual):
    def norms(v):
        return np.sqrt((v**2).reshape(32, 3, 2, -1).sum((0, 3)))

    scale = norms(ideal)
    residual = norms(actual - ideal)
    ratio = np.divide(residual, scale, out=np.ones_like(scale), where=scale > 0)
    return {
        "matched": bool((ratio <= 0.05).all()),
        "max": float(ratio.max()),
        "relative": ratio.tolist(),
    }


def geometry(jobs, i, k):
    def col(*keys):
        return read(jobs, i, *keys)

    steps = col("steps", k)
    actual = col("foreign", k, "realized")
    before = read(jobs, i ^ 1, "operands")
    after = read(jobs, i ^ 1, "changes", k, "operands")
    change = after[..., 2] - before[..., 2]
    rotations = {a: d.r.turns(col("changes", k, "grid", a, "gram")) for a in p.FACTORS}
    rotations["foreign"] = d.r.turns(col("foreign", k, "gram"))
    if k == "pulse":
        rotations["repair"] = d.r.turns(col("changes", k, "repair", "gram"))
    return {
        "input": d.r.turns(col("turns", k)),
        "dose": pooled_error(steps[..., 0], steps[..., 1]),
        "transfer": pooled_error(change, actual),
        "steps": steps[:, 1].mean(0).tolist(),
        "positive": int((steps[:, 1, 0] > 0).sum()),
        "rotations": rotations,
    }
