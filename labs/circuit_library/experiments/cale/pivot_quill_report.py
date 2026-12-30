"""Audit the 39th layer by replaying each predeclared contrast from raw scores."""

import json
import re

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_quill_edit as plan
from experiments.cale import pivot_screen_report as screen
from experiments.cale.causal_stats import check

p = plan.p
I = {k: i for i, k in enumerate(plan.ARMS)}
GROUPS = ("ABCD-A", "ABCD-B", "JKLM-A", "JKLM-B")
ARMS = list(plan.ARMS)
MATRICES = set(ARMS) - {"output", "centered", *plan.SWAPS}
TOL = 0.03


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def numbers(values, shape, nonnegative=False):
    x = np.asarray(values, dtype=np.float64)
    check(
        x.shape == shape
        and np.isfinite(x).all()
        and (not nonnegative or (x >= 0).all()),
        "numeric metadata",
    )
    return x


def verify_banks(banks, norms, weight):
    lengths = numbers(norms, (512,), True)
    check(len(banks) == 2 and digest(weight) and lengths.min() > 0, "weight metadata")
    ratios = []
    for n, b in enumerate(banks):
        score = numbers(b["scores"], (512,))
        top, matched = plan.choose(score.tolist(), norms)
        check(top == b["ids"] and matched == b["matched"], "training ranks")
        check(
            digest(b["basis"])
            and digest(b["center"])
            and np.isclose(score.sum(), b["signed"], rtol=1e-9, atol=1e-12)
            and np.isfinite([b["energy"], b["rounding"], b["scale"]]).all()
            and min(b["energy"], b["scale"]) > 0
            and b["rounding"] >= 0,
            "projection metadata",
        )
        foreign = banks[1 - n]["ids"]
        both = sorted(set(top + foreign))
        check(both == b["union"], "union")
        f = b["frobenius"]
        ids = b["matrices"]
        check(
            set(f) == set(ids) == MATRICES
            and all(digest(h) for h in ids.values())
            and ids["clean"] == ids["restore"] == weight
            and all(
                h != weight for k, h in ids.items() if k not in ("clean", "restore")
            ),
            "matrix digest",
        )
        check(
            f["clean"] == f["restore"] == 0
            and np.isfinite(list(f.values())).all()
            and all(v > 0 for k, v in f.items() if k not in ("clean", "restore")),
            "matrix sizes",
        )
        expected = {
            "zero": range(512),
            "only": sorted(set(range(512)) - set(both)),
            "union": both,
            "columns": top,
            "foreign": foreign,
            "matched": matched,
        }
        for j in range(p.N):
            expected[f"rank{j}"] = [top[j]]
            expected[f"pair{j}"] = [matched[j]]
        for k, cols in expected.items():
            check(
                np.isclose(
                    f[k], np.linalg.norm(lengths[list(cols)]), rtol=1e-9, atol=1e-12
                ),
                "matrix norm",
            )

        def mismatch(k, ctrl, f=f):
            return abs(f[ctrl] / f[k] - 1)

        ratios.append(
            {
                "matrix": mismatch("matrix", "other_matrix"),
                "columns": mismatch("columns", "matched"),
                "single": [mismatch(f"rank{j}", f"pair{j}") for j in range(p.N)],
            }
        )
    a, b = [v["matrices"] for v in banks]
    check(
        all(a[k] == b[k] for k in ("union", "only", "zero"))
        and a["columns"] == b["foreign"]
        and a["foreign"] == b["columns"],
        "shared masks",
    )
    return ratios


def verify_record(record, native):
    scores = record["scores"]
    motion = record["movement"]
    check(
        set(scores) == set(ARMS) and set(motion) == set(ARMS) | {"matrix_vs_output"},
        "arms",
    )
    check(scores["clean"] == scores["restore"] == native, "native restoration")
    for value in scores.values():
        screen.validate(value)
    for key, v in motion.items():
        distance = numbers(v, (64,), True)
        if key in ("clean", "restore"):
            check(not distance.any(), "restored displacement")
    delta = numbers(motion["matrix_vs_output"], (64,))
    a = np.asarray(motion["matrix"])
    b = np.asarray(motion["output"])
    check(
        (delta + 1e-5 >= abs(a - b)).all() and (delta <= a + b + 1e-5).all(),
        "projection distance",
    )


def load(root):
    hashes = {}
    spec = p.spec()
    check(spec == preflight.read(root / "pivot-quill-inputs.json"), "frozen plan")
    records = {}
    banks = norms = weight = examples = None
    for j in range(3):
        raw = screen.raw.read
        previous = raw(root / f"pivot-378/plane-{j}.json", hashes)
        source = raw(root / f"pivot-380/quill-{j}.json", hashes)
        data = raw(root / f"pivot-381/quill_edit-{j}.json", hashes)
        check(
            data["spec"] == source["spec"] == spec
            and data["job"] == source["job"] == j
            and data["secondary"] == lab_plan.digest(plan.PLAN)
            and data["arms"] == ARMS
            and source["tokens"] == plan.TOKENS[j]
            and source["permutation_layers"] == 40
            and digest(source["cache"])
            and data["source"] == hashes[f"pivot-380/quill-{j}.json"],
            "identity",
        )
        if j == 0:
            banks, norms, weight, examples = (
                data["banks"],
                data["norms"],
                data["weight"],
                source["native"][:6],
            )
            errors = verify_banks(banks, norms, weight)
        check(
            len(source["native"]) == 30
            and len(data["records"]) == 24
            and banks == data["banks"]
            and norms == data["norms"]
            and weight == data["weight"] == source["weight"]
            and previous["job"] == j
            and previous["spec"] == p.prev.spec()
            and examples == source["native"][:6] == previous["native"][:6],
            "calibration",
        )
        for row in source["native"]:
            screen.validate(row)
        for ix, r in enumerate(data["records"], 6):
            check(r["batch"] == ix, "order")
            verify_record(r, source["native"][ix])
            records[j, ix] = r
    return hashes, records, banks, norms, weight, errors


def group_rows(records, group, frame, arms=ARMS):
    start = 6 + 6 * group + 2 * p.FRAMES.index(frame)
    out = [records[j, i] for i in (start, start + 1) for j in range(3)]

    # Two blocks of sixteen stems per worker. Re-interleave by original stem.
    def unpack(x):
        # batch, arm, item, feature -> stem, arm, ending, feature
        y = np.asarray(x)
        return (
            y.reshape(2, 3, len(y[0]), 16, 4, -1)
            .transpose(0, 3, 1, 2, 4, 5)
            .reshape(96, len(y[0]), 4, -1)
        )

    fields = {
        k: unpack([[r["scores"][a][k] for a in arms] for r in out])
        for k in ("letters", "values", "top")
    }
    if "movement" in out[0]:
        fields["move"] = unpack(
            [[r["movement"][a] for a in ARMS + ["matrix_vs_output"]] for r in out]
        )[..., 0]
    else:
        fields["dose"] = unpack([r["dose"] for r in out])
        fields["projection"] = unpack([[r["parallel"], r["total"]] for r in out])[
            ..., 0
        ]
    return fields


def endpoints(q, raw, frame, arms=ARMS):
    labels = np.asarray([[ord(w[-1]) - 65 for w in quartet] for quartet in q])
    answers = (
        labels
        if frame != "first"
        else np.asarray([[ord(w[0]) - 65 for w in quartet] for quartet in q])
    )
    scores = raw["letters"]

    def at(ix):
        return np.take_along_axis(scores, ix[:, None, :, None], axis=-1)[..., 0]

    last = at(labels)
    totals = sum(at(np.roll(labels, -k, axis=1)) for k in range(4))
    relative = (4 * last - totals) / 3
    exchange = at(np.roll(labels, -1, axis=1)) - last
    top = raw["top"][..., 0]
    v = raw["values"]
    strict = v[..., 0] > v[..., 1]
    correct = top == answers[:, None, :] + 32
    gap = at(answers) - np.where(correct, v[..., 1], v[..., 0])
    won = correct & strict
    check(np.array_equal(gap > 0, won), "decision gap")
    eligibility = {}
    for ending in sorted(set(labels[0])):
        pick = labels == ending
        successes = won[:, 0][pick].reshape(4, 24).sum(1)
        lead = gap[:, 0][pick].reshape(4, 24).mean(1)
        eligibility[chr(ending + 65)] = {
            "blocks": successes.tolist(),
            "lead": lead.tolist(),
            "pass": bool(
                successes.sum() >= 80 and successes.min() >= 17 and lead.min() > 0
            ),
        }

    def loss(v):
        return (v[:, 0:1] - v).mean(2)

    outcomes = {}
    for i, k in enumerate(arms):
        outcomes[k] = {
            "correct": int(won[:, i].sum()),
            "ties": int((~strict[:, i]).sum()),
            "lost": int((won[:, 0] & ~won[:, i]).sum()),
            "gained": int((~won[:, 0] & won[:, i]).sum()),
            "donor": int(
                (strict[:, i] & (top[:, i] == np.roll(labels, -1, axis=1) + 32)).sum()
            ),
            "lead": float(gap[:, i].mean()),
            "relative": float(relative[:, i].mean()),
            "drop": float(loss(relative)[:, i].mean()),
            "loss": float(loss(gap)[:, i].mean()),
            "shift": float(-loss(exchange)[:, i].mean()),
            "motion": float(raw["move"][:, i].mean()) if "move" in raw else None,
        }
    return {
        "eligibility": eligibility,
        "outcomes": outcomes,
        "error": float(raw["move"][:, -1].mean()) if "move" in raw else None,
        "drop": loss(relative),
        "loss": loss(gap),
        "shift": -loss(exchange),
    }


def tests_for(last, first, errors):
    terms = {}
    needed = {}

    def add(name, contrast, x):
        key = name + "." + contrast + ".margin"
        check(key not in terms, "duplicate test")
        terms[key] = (x, 0)
        needed.setdefault(name, []).append(key)

    for arm, controls in [
        ("matrix", ["other_matrix"]),
        ("columns", ["matched", "foreign"]),
        ("swap", ["swap_control"]),
    ]:
        for measure in ("shift" if arm == "swap" else "drop", "loss"):
            x = last[measure][:, I[arm]]
            add(arm, measure, x)
            for ctrl in controls:
                add(arm, measure + "." + ctrl, x - last[measure][:, I[ctrl]])
        if arm != "swap":
            role = last["drop"] - first["drop"]
            add(arm + "_role", "raw", role[:, I[arm]])
            add(arm + "_role", "controlled", role[:, I[arm]] - role[:, I[controls[0]]])
    for k in ("drop", "loss"):
        z = last[k]
        add("union", k, z[:, I["union"]])
        add("only", k, z[:, I["zero"]] - z[:, I["only"]])
    for n in range(p.N):
        key = f"rank{n}"
        value = last["drop"][:, I[key]]
        add(key, "drop", value)
        add(key, "control", value - last["drop"][:, I[f"pair{n}"]])
    check(len(terms) == 54 and 8 * len(terms) <= 512, "test budget")
    tests = trio_stats.evaluate(terms, family=512)

    def eligible(d):
        return all(e["pass"] for e in d["eligibility"].values())

    def suitable(k):
        if k.startswith("rank"):
            return errors["single"][int(k[4:])] <= TOL
        if k in ("only", "union"):
            return True
        return errors["matrix" if k.startswith("matrix") else "columns"] <= TOL

    verdict = {
        k: bool(
            eligible(last)
            and (not k.endswith("_role") or eligible(first))
            and suitable(k)
            and all(tests[x]["pass"] for x in keys)
        )
        for k, keys in needed.items()
    }
    return {"tests": tests, "verdict": verdict}


def main(root=p.ROOT):
    hashes, records, banks, norms, weight, errors = load(root)
    groups = {}
    for j, label in enumerate(GROUPS):
        words = p.panels()[j]
        result = {
            frame: endpoints(words, group_rows(records, j, frame), frame)
            for frame in p.FRAMES
        }
        for frame in p.FRAMES[:2]:
            result[frame].update(
                tests_for(result[frame], result["first"], errors[j // 2])
            )
        for frame in p.FRAMES:
            for k in ("drop", "loss", "shift"):
                del result[frame][k]
        groups[label] = result
    tests = [v[frame]["verdict"] for v in groups.values() for frame in p.FRAMES[:2]]
    replicated = {
        k: all(t[k] for t in tests) for k in tests[0] if not k.startswith("rank")
    }
    singles = {}
    for i, family in enumerate(p.FAMILIES):
        singles[family] = [
            c
            for n, c in enumerate(banks[i]["ids"])
            if all(t[f"rank{n}"] for t in tests[i * 4 : i * 4 + 4])
        ]
    return {
        "spec": p.spec(),
        "secondary": lab_plan.digest(plan.PLAN),
        "weight": weight,
        "hashes": hashes,
        "norms": norms,
        "banks": banks,
        "errors": errors,
        "groups": groups,
        "replicated": replicated,
        "single_columns": singles,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
