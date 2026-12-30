"""Recompute head, mediator, repair and wrong-answer tests for study 384."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_duet_report as duet
from experiments.cale import pivot_ferry as p
from experiments.cale.causal_stats import check

r = duet.r
BASE = ("clean", *p.ARMS)
REFS = tuple(f"{a}.{m}" for a in p.MATCHED for m in p.MODES)
FAMILY = 512


def validate(row, study=p):
    scores = row["scores"]
    check(
        set(scores) == set(study.SCORES) and scores["clean"] == scores["undo"],
        "scores and undo",
    )
    for item in scores.values():
        r.screen.validate(item)
    dose = r.numbers(row["dose"], (64, 2), True)
    check(dose.min() > 0, "source energy")
    moved = row["movement"]
    check(
        set(moved) == {"clean", *study.ARMS} and moved["clean"] == moved["undo"],
        "movement arms",
    )
    reference = r.numbers(moved["clean"], (64, 3))
    check(
        not reference[:, 1:].any() and np.array_equal(reference[::2], reference[1::2]),
        "paired movement",
    )
    for k in ("clean", *study.ARMS):
        sq, dot, motion = r.numbers(moved[k], (64, 3)).T
        check(
            np.array_equal(sq, reference[:, 0])
            and min(sq.min(), motion.min()) >= 0
            and np.allclose(dot**2, sq * motion, rtol=1e-6, atol=0),
            "scalar products",
        )
    check(set(row["matches"]) == set(REFS), "reflections")
    for k in REFS:
        energy, inner = r.numbers(row["matches"][k], (64, 2)).T
        check((energy >= abs(inner)).all(), "reflected distance")
        name = "clean" if k.endswith("insert") else k.split(".")[0]
        zero = energy == 0
        for a in ("gate", "mirror"):
            for field, values in scores[name].items():
                check(
                    np.array_equal(
                        np.array(values)[zero],
                        np.array(scores[k + "." + a][field])[zero],
                    ),
                    "unchanged mediator",
                )


def load(root):
    check(preflight.read(root / "pivot-ferry-inputs.json") == p.spec(), "manifest")
    hashes = {}
    jobs = []
    weights = None
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-384/ferry-{j}.json", hashes)
        weights = weights or job["weights"]
        check(
            job["weights"] == weights
            and set(weights) == {"out_proj", "down_proj", "gate_proj", "up_proj"}
            and all(r.digest(v) for v in weights.values()),
            "checkpoint",
        )
        check(
            job["job"] == j
            and job["spec"] == p.spec()
            and job["layout"] == lab_plan.digest(p.layout(j))
            and r.digest(job["tokens"])
            and job["permutation_layers"] == 40
            and job["undo_layers"] == 6
            and len(job["rows"]) == 6,
            "coverage",
        )
        for row in job["rows"]:
            validate(row)
        jobs.append(job["rows"])
    return hashes, jobs, weights


def cell(jobs, i, f, *, study=p, n=96):
    check(n in (72, 96), "sample size")
    panel = study.PANELS[i]
    words = study.pairs()[i * n : (i + 1) * n]
    flip = np.array([x[-1] != "J" for x, _ in words])
    rows = [job[i * 3 + p.FRAMES.index(f)] for job in jobs]

    def col(get):
        a = np.array([get(row) for row in rows])
        v = a.reshape(3, 32, 2, -1).transpose(1, 0, 2, 3).reshape(96, 2, -1)[:n]
        v[flip] = v[flip, ::-1]
        return v

    lead, diff, win, tie = {}, {}, {}, {}
    target = np.array(
        [
            [ord(x[0]) - 65] * 2 if f == "first" else [9, ord(panel[1]) - 65]
            for x, _ in words
        ]
    )
    for k in study.SCORES:

        def field(name, key=k):
            return col(lambda row: row["scores"][key][name])

        letters = field("letters")
        values = field("values")
        ids = field("top")
        requested = np.take_along_axis(letters, target[..., None], axis=-1)[..., 0]
        correct = ids[..., 0] == target + 32
        lead[k] = requested - np.where(correct, values[..., 1], values[..., 0])
        diff[k] = letters[..., 9] - letters[..., ord(panel[1]) - 65]
        tie[k] = values[..., 0] == values[..., 1]
        win[k] = correct & ~tie[k]
        check(np.array_equal(lead[k] > 0, win[k]), "strict wins")
    dose = col(lambda row: row["dose"])
    error = abs(dose[..., 1] / dose[..., 0] - 1)
    movements = {
        k: col(lambda row, key=k: row["movement"][key]) for k in ("clean", *study.ARMS)
    }
    mirrored = {k: col(lambda row, key=k: row["matches"][key]) for k in REFS}
    report = {}
    for j, letter in enumerate(panel):
        totals = win["clean"][:, j].reshape(n // 24, 24).sum(1)
        leads = lead["clean"][:, j].reshape(n // 24, 24).mean(1)
        controls = {}
        for a, v in mirrored.items():
            sq, dot = v[:, j].sum(0)
            controls[a] = {
                "cosine": float(dot / sq) if sq > 0 else None,
                "stationary": int((v[:, j, 0] == 0).sum()),
                "norm": float(np.sqrt(v[:, j, 0]).mean()),
            }
        outcomes = {}
        for k in study.SCORES:
            base = k.split(".")[0] if ".repair." in k else "clean"
            outcomes[k] = {
                "wins": int(win[k][:, j].sum()),
                "ties": int(tie[k][:, j].sum()),
                "lost": int((win[base][:, j] & ~win[k][:, j]).sum()),
                "gained": int((~win[base][:, j] & win[k][:, j]).sum()),
                "gap": float(lead[k][:, j].mean()),
                "lead_shift": float((lead[k] - lead[base])[:, j].mean()),
                "diff_shift": float((diff[k] - diff[base])[:, j].mean()),
            }
        ratios = {}
        for k, v in movements.items():
            denom, num, _ = v[:, j].sum(0)
            ratios[k] = float(num / denom) if denom > 0 else None
        report[letter] = {
            "eligible": bool(
                totals.sum() >= n * 5 // 6 and totals.min() >= 17 and leads.min() > 0
            ),
            "blocks": totals.tolist(),
            "lead": leads.tolist(),
            "outcomes": outcomes,
            "movement": ratios,
            "controls": controls,
        }
    metrics = {
        "endings": report,
        "max_error": float(error.max()),
        "excess": int((error > 0.03).sum()),
    }
    return metrics, {"lead": lead, "diff": diff}, win, movements


def effect(data, arm, mode, key):
    if mode == "total":
        return data["clean"][:, 0] - data[arm][:, 0]
    score = data[f"{arm}.{mode}.{key}"][:, 0]
    if mode == "repair":
        return score - data[arm][:, 0]
    return data["clean"][:, 0] - score


def signs(wins, mode, family=FAMILY):
    def paired(arm):
        a = "clean" if mode != "repair" else arm
        b = arm if mode == "total" else f"{arm}.{mode}.gate"
        base = wins[a][:, 0]
        change = wins[b][:, 0]
        if mode == "repair":
            return ~base, ~change
        return base, change

    def exact(x, y):
        v = duet.sign(x, y)
        v["pass"] = v["p"] < 0.025 / family
        return v

    base, x = paired("pair")
    control, y = paired("other")
    usable = base & control
    return {
        "own": exact(base, x),
        "matched": exact(usable & ~x, usable & ~y),
        "usable": int(usable.sum()),
    }


def analyze(last, first, *, strata=4, family=FAMILY):
    report, m, win, movement = last
    terms = {}

    def add(tag, x):
        terms[tag + ".margin"] = (x, 0)

    a = movement["pair"][:, 0, 1]
    b = movement["other"][:, 0, 1]
    add("direction.raw", a)
    add("direction.control", a - b)
    for mode in ("total", *p.MODES):
        for k in ("gate",) if mode == "total" else ("gate", "up", "both"):
            tag = mode if mode == "total" else f"{mode}_{k}"
            for label, measure in m.items():
                v = effect(measure, "pair", mode, k)
                w = effect(measure, "other", mode, k)
                add(f"{tag}.{label}", v)
                add(f"{tag}.{label}_other", v - w)
                if k == "gate" and mode != "total":
                    for control in ("gate186", "mirror"):
                        add(
                            f"{tag}.{label}_{control}",
                            v - effect(measure, "pair", mode, control),
                        )
                if k == "gate" and label == "diff":
                    u = effect(first[1]["diff"], "pair", mode, k)
                    r0 = effect(first[1]["diff"], "other", mode, k)
                    add(f"cue_{mode}.diff", v - u)
                    add(f"cue_{mode}.diff_control", (v - w) - (u - r0))
    exact = {k: signs(win, k, family) for k in ("total", *p.MODES)}
    check(len(terms) == 44 and 4 * (len(terms) + 2 * len(exact)) <= family, "family")
    tests = trio_stats.evaluate(terms, family=family, strata=strata)
    verdict = decide(report, first[0], tests, exact)
    return {"tests": tests, "exact": exact, "verdict": verdict}


def decide(report, first, tests, exact):
    def eligible(record):
        return record["excess"] == 0 and all(
            x["eligible"] for x in record["endings"].values()
        )

    def good(tag):
        rows = [v["pass"] for k, v in tests.items() if k.startswith(tag + ".")]
        check(bool(rows), "absent comparison")
        return eligible(report) and all(rows)

    verdict = {key: good(key) for key in sorted({name.split(".")[0] for name in tests})}
    for mode in ("total", *p.MODES):
        verdict["cue_" + mode] &= eligible(first)
        if mode != "total":
            stats = report["endings"]["J"]["controls"][f"pair.{mode}"]
            verdict[mode + "_gate"] &= (
                stats["cosine"] is not None and abs(stats["cosine"]) <= 0.20
            )
        verdict["strict_" + mode] = eligible(report) and all(
            exact[mode][k]["pass"] for k in ("own", "matched")
        )
    verdict["path"] = all(
        verdict[k] for k in ("total", "direction", "insert_gate", "repair_gate")
    )
    return verdict


def main(root=p.ROOT):
    hashes, jobs, weights = load(root)
    groups = {}
    for i, panel in enumerate(p.PANELS):
        cells = {f: cell(jobs, i, f) for f in p.FRAMES}
        groups[panel] = {
            f: {**c[0], **(analyze(c, cells["first"]) if f != "first" else {})}
            for f, c in cells.items()
        }
    verdicts = [v[f]["verdict"] for v in groups.values() for f in p.FRAMES[:2]]
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "weights": weights,
        "groups": groups,
        "replicated": {key: all(v[key] for v in verdicts) for key in verdicts[0]},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
