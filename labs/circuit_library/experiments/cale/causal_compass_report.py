"""Report counts for every side and lock a candidate before independent tests."""

from experiments.cale import causal_compass as p
from experiments.cale import causal_roleprobe_report as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

common = prior.common
joint = prior.joint
FROZEN = "9c35c1c94157f7f94ed29d5976aeb935ada975128e2a4a20e81185f94ca83348"


def read(out, experiment, frozen, errors=()):
    rows, scores = common.gate.read_trials(out, experiment, frozen)
    logs = []
    worst = 0.0
    seen = {}
    for i in experiment.weight.order.SHARDS:
        ds = preflight.read(out / f"part-{i}.json")["diagnostics"]
        batch = [r for r in rows if r["block"] % 3 == int(i)]
        size = experiment.BATCH
        check(len(ds) * size == len(batch), "incomplete traces")
        for j, d in enumerate(ds):
            group = batch[j * size : (j + 1) * size]
            check(
                d["ids"] == [r["id"] for r in group]
                and d["endpoints"]
                == [[r["options"].index(r["list"][v]) for v in (0, -1)] for r in group],
                "wrong identities",
            )
            for r, offsets in zip(group, d["offsets"], strict=True):
                direction, rank, lo, mid, end, n = offsets
                check(
                    23 <= direction < rank < lo
                    and lo == n - 56
                    and mid == n - 37
                    and end == n - 13,
                    "offset",
                )
                key = r["form"] + "_" + p.ENDINGS[r["style"] // 2]
                check(
                    seen.setdefault(key, offsets) == offsets, "item-dependent alignment"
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
        {
            "rules": frozen,
            "scores": lab_plan.digest(scores),
            "offsets": seen,
            "worst": worst,
        },
    )


def subset(rows, form, e):
    return [r for r in rows if r["form"] == form and r["style"] == 2 * e]


def evaluate(rows, s, e, n):
    groups = []
    results = {}
    for left, side in enumerate(("right", "left")):
        a, b = prior.pair([r for r in rows if r["left"] == bool(left)], 2 * e)
        results[side] = prior.behavior(a, b, s, n)
        c, m = common.seam.winners(a, s)
        d, r = common.seam.winners(b, s)
        groups.append((c & d, m & r))
    (cr, rr), (cl, rl) = groups
    patterns = {
        "all": cr & cl,
        "reversed": rr & rl,
        "left_count": rr & cl,
        "right_count": cr & rl,
    }
    left = patterns["left_count"].astype(float)
    return results | {
        "patterns": {k: int(x.sum()) for k, x in patterns.items()},
        "left_test": joint.tests(
            {k: left - patterns[k] for k in ("all", "right_count")}, 1
        ),
        "all_test": joint.interval(patterns["all"].astype(float) - 1 / 16, n),
    }


def screen(rows, s, forms, n):
    results = {}
    for form in forms:
        result = {
            name: evaluate(subset(rows, form, i), s, i, n)
            for i, name in enumerate(p.ENDINGS)
        }
        passed = {
            side: all(v[side]["passes"] for v in result.values())
            for side in ("right", "left")
        }
        full = all(passed.values()) and all(
            v["all_test"]["passes"] for v in result.values()
        )
        results[form] = result | {"sides": passed, "full": full}
    return results


def select(forms):
    for side in ("both", "right", "left"):
        for name, d in forms.items():
            if d["full"] if side == "both" else d["sides"][side]:
                return [name, side]
    return None


def report(out):
    rows, scores, _, meta = read(out, p, FROZEN)
    forms = screen(rows, scores["base"], p.FORMS, 12)
    left = all(forms["original"][e]["left_test"]["passes"] for e in p.ENDINGS)
    return meta | {"forms": forms, "left_default": left, "selected": select(forms)}


if __name__ == "__main__":
    common.project.main(p.NAME, report)
