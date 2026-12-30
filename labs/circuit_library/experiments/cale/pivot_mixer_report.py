"""Recompute the direct readout contrasts, including weak and negative results."""

import json

import numpy as np

from experiments.cale import pivot_bypass_report as b
from experiments.cale import pivot_duet_report as duet
from experiments.cale import pivot_mixer as p
from experiments.cale import pivot_perp_report as perp
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = b.r
ARMS = tuple(f"{pin}.{mode}" for pin in p.PINS for mode in p.MODES)
SCORES = (
    *(str(j) for j in range(8)),
    *(k + str(j) for k in ("only", "omit") for j in range(4)),
    *(k + s for k in ("1", "7") for s in ("+", "-")),
    *(name + k for name in p.EDIT for k in ("0", "1", "7")),
)


def validate(row, old=None):
    check(set(row) == set(ARMS), "clamps and sides")
    for name, arm in row.items():
        scores, geometry = arm["scores"], arm["geometry"]
        check(set(scores) == set(SCORES) and set(geometry) == {"1", "7"}, "all factors")
        if old is not None:
            pin, mode = name.split(".")
            ref = old["arms"]["head"][pin]["scores"]
            check(
                scores["0"] == ref["clean" if mode == "insert" else "changed"]
                and scores["7"] == ref[mode + ".0"],
                "endpoint replay",
            )
        for score in scores.values():
            r.screen.validate(score)
        for k, v in geometry.items():
            table = r.numbers(v, (64, 6))
            perp.geometry(table)
            zero = table[:, 0] == 0
            for suffix in ("", "+", "-"):
                for field, values in scores[k + suffix].items():
                    check(
                        np.array_equal(
                            np.asarray(values)[zero],
                            np.asarray(scores["0"][field])[zero],
                        ),
                        "stationary score",
                    )


def parameters(stats):
    check(set(stats) == set(p.EDIT), "parameters")
    for name, values in stats.items():
        ratio, cosine = r.numbers(values, (2,))
        target = {"zero": -1, "double": 1}.get(name, 0)
        check(
            abs(ratio - 1) <= 0.01
            and abs(cosine - target) <= 0.01
            and abs(cosine) <= 1 + 1e-10,
            "weight geometry",
        )


def load(root):
    read = r.screen.raw.read
    hashes = {}
    prior = read(root / "pivot-detour.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-detour.json") == p.PRIOR
        and prior["verdict"]["site"]["path"]
        and prior["verdict"]["site"]["rank"]
        and preflight.read(root / "pivot-mixer-inputs.json") == p.spec(),
        "reference",
    )
    hashes["pivot-detour.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        link = f"pivot-394/detour-{j}.json"
        old = read(root / link, hashes)
        job = read(root / f"pivot-395/mixer-{j}.json", hashes)
        check(
            prior["hashes"][link] == hashes[link]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and job["mixer"] == p.WEIGHTS
            and len(job["rows"]) == 16
            and set(job["cohorts"]) == set(p.COHORTS)
            and job["cohorts"]["replay"] == old["tokens"]
            and r.digest(job["tokens"])
            and all(r.digest(v) for v in job["cohorts"].values())
            and all(
                job[k] == old[k]
                for k in ("weights", "source", "permutation_layers", "undo_layers")
            ),
            "provenance",
        )
        parameters(job["edits"])
        if j:
            check(job["edits"] == jobs[0]["edits"], "common edits")
        for i, row in enumerate(job["rows"]):
            validate(row, old["rows"][i] if i < 8 else None)
        jobs.append(job)
    check(
        len({h for job in jobs for h in job["cohorts"].values()}) == 6, "input hashes"
    )
    return [job["rows"] for job in jobs], hashes, jobs[0]["edits"]


def cell(jobs, cohort, panel, frame):
    index = 8 * cohort + 4 * panel + p.FRAMES.index(frame)
    words = (p.pairs() if cohort else p.prev.pairs())[96 * panel : 96 * (panel + 1)]
    letters = p.PANELS[panel]
    data = {}
    arms = {}
    for name in ARMS:
        rows = [job[index][name] for job in jobs]
        geometry = {
            k: perp.geometry(np.concatenate([row["geometry"][k] for row in rows]))
            for k in ("1", "7")
        }
        data[name] = {
            k: b.measurements(
                [row["scores"][k] for row in rows],
                words,
                frame.endswith("first"),
                letters,
            )
            for k in SCORES
        }
        outcomes = {}
        for k, item in data[name].items():
            states = {}
            for j, letter in enumerate(letters):
                lead = item["lead"][:, j]
                states[letter] = {
                    "lead": float(lead.mean()),
                    "diff": float(item["diff"][:, j].mean()),
                    "wins": int((lead > 0).sum()),
                    "ties": int((lead == 0).sum()),
                }
            outcomes[k] = states
        arms[name] = {"geometry": geometry, "scores": outcomes}
    native = data["0.insert"]["0"]["lead"].reshape(4, 24, 2)
    blocks = (native > 0).sum(1)
    means = native.mean(1)
    return {
        "eligible": bool(
            blocks.sum(0).min() >= 80 and blocks.min() >= 17 and means.min() > 0
        ),
        "wins": blocks.tolist(),
        "means": means.tolist(),
        "arms": arms,
    }, data


def effects(raw, name, metric):
    sign = 1 if name.endswith("insert") else -1
    scores = raw[name]

    def value(k):
        return scores[k][metric][:, 0]

    result = {
        k: sign * (value("0") - value(k)) for k in SCORES if not k.startswith(p.EDIT)
    }
    for edit in p.EDIT:
        for k in ("1", "7"):
            result[edit + k] = sign * (value(edit + "0") - value(edit + k))
    return result


def contrasts(last, first, name):
    terms = {}

    def add(key, value):
        check(key not in terms, "unique comparison")
        terms[key] = (value, 0)

    for metric in ("lead", "diff"):
        v = effects(last, name, metric)
        for k, label in (("1", "value"), ("7", "joint")):
            for ctrl in ("", "+", "-"):
                suffix = {"+": "positive", "-": "negative", "": "raw"}[ctrl]
                delta = v[k] - v[k + ctrl] if ctrl else v[k]
                add(f"{label}.{metric}.{suffix}", delta)
                if metric == "diff":
                    u = effects(first, name, metric)
                    cue = delta - (u[k] - u[k + ctrl] if ctrl else u[k])
                    add(f"{label}.cue.{suffix}", cue)
        for target, j in (("rms", 2), ("gate", 4)):
            add(f"rank.{metric}.{target}.first", v["1"] - v[str(j)])
            add(f"rank.{metric}.{target}.last", v[str(7 ^ j)] - v["6"])
        # With just two blocks, comparing their last increments cancels
        # the joint endpoint and yields the same contrast as entering first.
        add(f"both.{metric}.either", v["1"] - v["6"])
        for edit, k in (("native", "1"), ("left", "left1"), ("right", "right1")):
            add(f"weight.{metric}.{edit}", v[k] - v["zero1"])
    check(len(terms) == 34, "comparison count")
    return {name + "." + k + ".margin": v for k, v in terms.items()}


def aggregate(records):
    check(bool(records), "records")
    return {k: all(v[k] for v in records) for k in records[0]}


def analyze(last, first):
    terms = {}
    strict = {}
    for name in ARMS:
        terms.update(contrasts(last[1], first[1], name))
        for key, label in (("1", "value"), ("7", "joint")):
            src = last[1][name]
            a = src["0"]["lead"][:, 0] > 0
            b1 = src[key]["lead"][:, 0] > 0
            record = duet.sign(a, b1) if name.endswith("insert") else duet.sign(b1, a)
            record["pass"] = record["p"] < 0.025 / p.FAMILY
            strict[name + "." + label] = record
    results = trio_stats.evaluate(terms, family=p.FAMILY)
    check(len(results) == 136 and len(strict) == 8, "test inventory")
    tests = {}
    eligible = last[0]["eligible"] and first[0]["eligible"]
    for name in ARMS:
        valid = {
            k: all(
                frame[0]["arms"][name]["geometry"][k]["valid"]
                for frame in (last, first)
            )
            for k in ("1", "7")
        }
        groups = {}
        for k, n in (
            ("value", 9),
            ("joint", 9),
            ("rank", 8),
            ("both", 2),
            ("weight", 6),
        ):
            subset = [
                v["pass"]
                for key, v in results.items()
                if key.startswith(name + "." + k + ".")
            ]
            check(len(subset) == n, "all comparisons")
            groups[k] = eligible and all(subset)
        groups["value"] &= valid["1"]
        groups["joint"] &= valid["7"]
        groups.update(
            eligible=eligible,
            geometry=all(valid.values()),
            path=groups["value"] and groups["joint"] and groups["rank"],
            strict_value=eligible and strict[name + ".value"]["pass"],
            strict_joint=eligible and strict[name + ".joint"]["pass"],
        )
        tests[name] = groups
    return {
        "comparisons": results,
        "strict": strict,
        "tests": tests,
        "verdict": aggregate(list(tests.values())),
    }


def main(root=p.ROOT):
    jobs, hashes, edits = load(root)
    result = {}
    total = 0
    for j, cohort in enumerate(p.COHORTS):
        cells = {}
        verdicts = []
        for i, panel in enumerate(p.PANELS):
            for phrase in ("copy", "report"):
                first = cell(jobs, j, i, phrase + "_first")
                last = cell(jobs, j, i, phrase + "_last")
                test = analyze(last, first)
                verdicts.append(test["verdict"])
                total += len(test["comparisons"]) + len(test["strict"])
                key = panel + "." + phrase
                cells[key + "_first"] = first[0]
                cells[key + "_last"] = dict(last[0], **test)
        result[cohort] = {"cells": cells, "verdict": aggregate(verdicts)}
    check(total == 1152 <= p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "edits": edits,
        "tests": total,
        "cohorts": result,
        "verdict": aggregate([z["verdict"] for z in result.values()]),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
