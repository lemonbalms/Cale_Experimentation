"""Measure the readout perturbation separately from intact answer accuracy."""

import json

import numpy as np

from experiments.cale import pivot_beacon as p
from experiments.cale import pivot_iris_report as prior
from experiments.cale.causal_stats import check

s = prior.s
N, C = p.STATES


def validate(row, i):
    check(
        set(row) == {"scores", "turns", "parameter", "restored"}
        and row["restored"] == p.HEAD,
        "parameter identity",
    )
    s.coverage(row, p)
    for k in p.STATES:
        baseline = row["scores"][k]
        check(row["scores"][p.arm("restore", k)] == baseline, "restored scores")
        letters = np.asarray(baseline["letters"])
        for mode in p.MODES:
            other = np.asarray(row["scores"][p.arm(mode, k)]["letters"])
            check(
                np.array_equal(
                    np.delete(letters, [1, 3], axis=1), np.delete(other, [1, 3], axis=1)
                ),
                "untouched outputs",
            )
            if mode == "swap":
                check(
                    np.array_equal(letters[:, [1, 3]], other[:, [3, 1]]), "literal swap"
                )


def geometry(stats):
    a = stats["projection"]
    check(0 < abs(a) <= stats["norm"] and np.isfinite(stats["norm"]), "direction")
    check(abs(stats["after"]["swap"] + a) < 1e-8, "row inversion")
    out = {}
    for k, scale in zip(p.TARGETS, (1, 2), strict=True):
        gram = s.r.validate_gram(stats["gram"][k], ())
        dose = s.r.dose(gram)
        error = abs(gram[0, 0] ** 0.5 / (2**0.5 * scale * abs(a)) - 1)
        target = abs(stats["after"][k] / a - (1 - scale))
        ctrl = max(
            abs(stats["after"][k + suffix] / a - 1) for suffix in ("_plus", "_minus")
        )
        out[k] = {
            **dose,
            "magnitude_error": float(error),
            "axis_error": target,
            "rotation_error": ctrl,
            "usable": bool(dose["matched"] and max(error, target, ctrl) <= 0.05),
        }
    return out


def effects(pair, j, panel, mode):
    first, last = pair
    orientation = (1 if j == 0 else -1) if panel == "BD" else np.tile([1, -1], 48)

    def reduction(frame, state):
        return orientation * (
            frame[state]["bd"][:, j] - frame[p.arm(mode, state)]["bd"][:, j]
        )

    def loss(frame, state, indicator="C"):
        return frame[state][indicator][:, j].astype(int) - frame[p.arm(mode, state)][
            indicator
        ][:, j].astype(int)

    native = reduction(last, N)
    post = -reduction(last, C)
    response = native + post
    return {
        "clean_last": native,
        "clean_first": reduction(first, N),
        "post": post,
        "response": response,
        "cue": response - reduction(first, N) + reduction(first, C),
        "loss_last": loss(last, N),
        "loss_first": loss(first, N),
        "suppressed": loss(last, C, "T"),
        "recovered": -loss(last, C),
    }


def evaluate(pair, j, base, panel, eligible, doses):
    record = {}
    for k in p.TARGETS:
        a, b, c = (
            effects(pair, j, panel, k + suffix) for suffix in ("", "_plus", "_minus")
        )
        tests = {}
        for key, x in a.items():
            t = int(key in ("clean_last", "clean_first", "post", "response", "cue"))
            tests[key] = {
                name: s.sign(x > v, x < v, p.FAMILY)
                for name, v in (("threshold", t), ("plus", b[key]), ("minus", c[key]))
            }
        ok = eligible and doses[k]["usable"]
        passed = {
            name: ok and all(q["pass"] for q in v.values()) for name, v in tests.items()
        }
        score = (
            panel == "BD"
            and base["controlled"]["7"]
            and passed["response"]
            and passed["cue"]
        )
        choice = score and passed["suppressed"] and passed["recovered"]
        kept = []
        for f in pair:
            old = f[N]["C"][:, j]
            kept.append(
                int((old & f[p.arm(k, N)]["C"][:, j]).sum()) / max(1, int(old.sum()))
            )
        record[k] = {
            "tests": tests,
            "passed": passed,
            "score": score,
            "choice": choice,
            "retention": kept,
            "spared": bool(ok and min(kept) >= 0.95),
            "means": {
                field: [float(v[field].mean()) for v in (a, b, c)] for field in a
            },
        }
    return {"eligible": eligible, "direct": base["controlled"]["7"], "results": record}


def main(root=p.ROOT):
    jobs, meta = prior.prior.load(root, p, "beacon", 420, validate)
    shared = prior.prior.shared(root, meta, jobs, p.prev, "iris", 419, p.STATES)
    r = prior.prior.shared(root, meta, jobs, p.prev.prev, "ribbon", 418, [N])
    stats = jobs[0][0]["parameter"]
    check(
        all(row["parameter"] == stats for job in jobs for row in job), "same parameter"
    )
    doses = geometry(stats)

    def cell(pair, j, base, panel, tag):
        return evaluate(pair, j, base, panel, r["cells"][tag]["eligible"], doses)

    out = prior.collect(jobs, p, shared, cell)
    count = sum(
        len(t)
        for c in out["cells"].values()
        for m in c["results"].values()
        for t in m["tests"].values()
    )
    check(count == 1296 <= p.FAMILY, "420 tests")
    return {**out, **meta, "parameter": stats, "doses": doses, "count": count}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
