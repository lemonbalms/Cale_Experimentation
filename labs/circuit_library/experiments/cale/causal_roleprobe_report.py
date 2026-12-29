"""Require a working behavioral contrast before interpreting donor transfers."""

from experiments.cale import causal_conduit_report as common
from experiments.cale import causal_junction_report as joint
from experiments.cale import causal_roleprobe as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "9d2e3ae58a3e8f65bc51cce1da5b7e2716e898c97f8741fe02e9a0d8e5db1739"


def read(out, experiment, frozen, errors=()):
    rows, scores = common.gate.read_trials(out, experiment, frozen)
    worst = 0.0
    logs = []
    for i in experiment.weight.order.SHARDS:
        ds = preflight.read(out / f"part-{i}.json")["diagnostics"]
        ordered = [r for r in rows if r["block"] % 3 == int(i)]
        check([v for d in ds for v in d["ids"]] == [r["id"] for r in ordered], "order")
        for d in ds:
            size = getattr(experiment, "BATCH", 4)
            group = ordered[:size]
            ordered = ordered[size:]
            check(
                len(group) == len(d["ids"]) == size
                and d["offsets"]
                == [
                    [23, 26, 36, 55, 79, 92]
                    if r["style"] < 2
                    else [23, 26, 37, 56, 80, 93]
                    for r in group
                ]
                and d["endpoints"]
                == [[r["options"].index(r["list"][j]) for j in (0, -1)] for r in group],
                "layout",
            )
            for name in errors:
                values = d[name + "_error"]
                check(
                    len(values) == size and all(0 <= e < 0.03 for e in values), "norm"
                )
                worst = max(worst, max(values))
            logs.append(d)
    return (
        rows,
        scores,
        logs,
        {"rules": frozen, "scores": lab_plan.digest(scores), "worst": worst},
    )


def pair(rows, i):
    a, b = ([r for r in rows if r["style"] == i and r["k"] == k] for k in (1, 4))
    check(
        [r["block"] for r in a] == [r["block"] for r in b] == list(range(48))
        and all(
            x["list"] == y["list"]
            and x["options"] == y["options"]
            and x["gold"] == y["mirror"]
            and y["gold"] == x["mirror"]
            and x["gold"] != x["mirror"]
            for x, y in zip(a, b, strict=True)
        ),
        "paired endpoints",
    )
    return a, b


def behavior(a, b, s, n=4):
    c1, m1 = common.seam.winners(a, s)
    c4, m4 = common.seam.winners(b, s)
    d1, d4 = (common.mirror.metric(batch, s) for batch in (a, b))
    terms = {
        "first_margin": d1,
        "fourth_margin": d4,
        "first_accuracy": c1.astype(float) - 0.25,
        "fourth_accuracy": c4.astype(float) - 0.25,
        "joint": (c1 & c4).astype(float) - 0.25,
        "net": (c1 & c4).astype(float) - (m1 & m4),
    }
    return joint.tests(terms, n) | {
        "rank_change": joint.interval(d1 + d4, n),
        "counts": {
            k: int(v.sum())
            for k, v in {
                "first": c1,
                "fourth": c4,
                "both": c1 & c4,
                "reversed": m1 & m4,
                "fixed_left": (c1 & m4) if a[0]["left"] else (m1 & c4),
                "fixed_right": (m1 & c4) if a[0]["left"] else (c1 & m4),
            }.items()
        },
    }


def assess(rows, s):
    styles = {name: behavior(*pair(rows, i), s) for i, name in enumerate(p.STYLES)}
    eligible = [
        prefix
        for prefix in ("original", "omit")
        if all(styles[e + "_" + prefix]["passes"] for e in ("find", "choose"))
    ]
    return {"styles": styles, "eligible": eligible}


def report(out):
    rows, scores, _, meta = read(out, p, FROZEN)
    return meta | assess(rows, scores["base"])


if __name__ == "__main__":
    common.project.main(p.NAME, report)
