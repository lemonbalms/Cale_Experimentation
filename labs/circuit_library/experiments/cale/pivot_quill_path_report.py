"""Revalidate the two complementary interventions with their own displacement gates."""

import json

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_quill_path as plan
from experiments.cale import pivot_quill_report as r
from experiments.cale.causal_stats import check

p = plan.p
I = {k: i for i, k in enumerate(plan.ARMS)}
CLAIMS = ("equal", "parallel", "rest")


def validate(record, source):
    check(
        record["batch"] == source["batch"] and set(record["scores"]) == set(plan.ARMS),
        "row",
    )
    for arm, scores in record["scores"].items():
        r.screen.validate(scores)
        if arm in source["scores"]:
            check(scores == source["scores"][arm], "original replay")
    doses = r.numbers(record["dose"], (3, 64, 2), True)
    total = r.numbers(record["total"], (64,), True)
    parallel = r.numbers(record["parallel"], (64,), True)
    check(
        (parallel <= total + 1e-8).all()
        and np.allclose(total, doses[0, :, 0], rtol=1e-5)
        and np.array_equal(doses[0, :, 0], source["movement"]["columns"]),
        "actual removals",
    )


def audit(doses):
    status = {}
    for n, k in enumerate(CLAIMS):
        target = doses[:, n, :, 0]
        actual = doses[:, n, :, 1]
        check((actual[target == 0] == 0).all(), "zero length")
        err = abs(actual - target) / np.where(target == 0, 1, target)
        status[k] = {
            "n": int(err.size),
            "max": float(err.max()),
            "over": int((err > r.TOL).sum()),
            "mean_target": float(target.mean()),
            "mean_actual": float(actual.mean()),
        }
    return status


def cell(words, fields, frame, parent):
    metric = r.endpoints(words, fields, frame, plan.ARMS)
    doses = audit(fields["dose"])
    part, total = fields["projection"].transpose(1, 0, 2)
    check((total > 0).all(), "zero column response")
    out = {
        "dose": doses,
        "length_fraction": float((part / total).mean()),
        "outcomes": {
            k: {a: v for a, v in o.items() if a != "motion"}
            for k, o in metric["outcomes"].items()
        },
    }
    check(parent["eligibility"] == metric["eligibility"], "eligibility")
    for arm in ("clean", "columns", "matched", "restore"):
        check(
            all(
                parent["outcomes"][arm][k] == v for k, v in out["outcomes"][arm].items()
            ),
            "summary",
        )
    if frame == "first":
        return out
    terms = {}
    for k in ("drop", "loss"):
        v = metric[k]
        for name, a, b in [
            ("equal.control", "columns", "equal"),
            ("parallel.raw", "columns", "parallel"),
            ("parallel.control", "cross", "parallel"),
            ("rest.raw", "rest", "clean"),
            ("rest.control", "rest", "other"),
        ]:
            terms[name + "." + k + ".margin"] = (v[:, I[a]] - v[:, I[b]], 0)
    check((54 + len(terms)) * 8 == 512, "family")
    tests = trio_stats.evaluate(terms, family=512)
    out["tests"] = tests
    out["verdict"] = {
        k: parent["verdict"]["columns"]
        and doses[k]["over"] == 0
        and all(z["pass"] for name, z in tests.items() if name.startswith(k + "."))
        for k in CLAIMS
    }
    return out


def main(root=p.ROOT):
    raw = r.screen.raw.read
    hashes = {}
    parent = raw(root / "pivot-quill.json", hashes)
    # The report identity must not depend on the temporary replay directory.
    hashes["pivot-quill.json"] = hashes.pop(root.name + "/pivot-quill.json")
    check(
        parent["spec"] == p.spec()
        and parent["secondary"] == lab_plan.digest(plan.edit.PLAN),
        "predecessor",
    )
    records = {}
    for j in range(3):
        src = raw(root / f"pivot-381/quill_edit-{j}.json", hashes)
        side = raw(root / f"pivot-382/quill_path-{j}.json", hashes)
        k = f"pivot-381/quill_edit-{j}.json"
        check(
            side["job"] == src["job"] == j
            and side["spec"] == src["spec"] == parent["spec"]
            and side["path"] == lab_plan.digest(plan.PLAN)
            and side["source"] == hashes[k] == parent["hashes"][k]
            and len(src["records"]) == 24,
            "link",
        )
        for index, (entry, prior) in enumerate(
            zip(side["records"], src["records"], strict=True), 6
        ):
            validate(entry, prior)
            check(entry["batch"] == index, "batch index")
            records[j, index] = entry
    result = {}
    for i, g in enumerate(r.GROUPS):
        result[g] = {
            f: cell(
                p.panels()[i],
                r.group_rows(records, i, f, plan.ARMS),
                f,
                parent["groups"][g][f],
            )
            for f in p.FRAMES
        }
    return {
        "plan": lab_plan.digest(plan.PLAN),
        "hashes": hashes,
        "groups": result,
        "replicated": {
            k: all(z[f]["verdict"][k] for z in result.values() for f in p.FRAMES[:2])
            for k in CLAIMS
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
