"""Compare reciprocal swaps against both upstream and both terminal rotations."""

import json

import numpy as np

from experiments.cale import pivot_bypass_report as screen
from experiments.cale import pivot_detour as p
from experiments.cale import pivot_duet_report as duet
from experiments.cale import pivot_perp_report as perp
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = screen.r


def configs():
    return (
        "clean",
        "changed",
        *(
            f"{mode}.{part}{j}"
            for mode in p.MODES
            for part in (("", "part") if p.PART is not None else ("",))
            for j in range(4)
        ),
    )


def intervention(target, mode):
    if target == "joint":
        return "changed" if mode == "insert" else "clean"
    return mode + "." + (str(p.SITE) if target == "site" else f"part{p.PART}")


def validate(row):
    check(set(row["arms"]) == set(p.SOURCES), "source set")
    source = r.numbers(row["source"], (64, 6))
    perp.geometry(source)
    for name, arms in row["arms"].items():
        check(set(arms) == {"0", "1"}, "both clamps")
        for pin, entry in arms.items():
            scores = entry["scores"]
            reference = row["arms"]["head"][pin]["scores"]
            check(
                set(scores) == set(configs()) and scores["clean"] == reference["clean"],
                "common baseline",
            )
            for item in scores.values():
                r.screen.validate(item)
            if name != "head":
                for k, data in scores.items():
                    for field, v in data.items():
                        z = source[:, 0] == 0
                        check(
                            np.array_equal(
                                np.array(v)[z], np.array(reference["clean"][field])[z]
                            ),
                            "zero source",
                        )
                continue
            check(
                set(entry["controls"])
                == {f"{t}.{m}" for t in p.TARGETS for m in p.MODES},
                "controls",
            )
            for k, m in entry["controls"].items():
                target, mode = k.split(".")
                baseline = scores["clean" if mode == "insert" else "changed"]
                geom = r.numbers(m["geometry"], (64, 6))
                perp.geometry(geom)
                for sign in ("positive", "negative"):
                    r.screen.validate(m[sign])
                for item in (
                    m["positive"],
                    m["negative"],
                    scores[intervention(target, mode)],
                ):
                    for field, v in item.items():
                        z = geom[:, 0] == 0
                        check(
                            np.array_equal(
                                np.array(v)[z], np.array(baseline[field])[z]
                            ),
                            "stationary outcome",
                        )


def load(root):
    hashes = {}
    report = r.screen.raw.read(root / "pivot-bypass.json", hashes)
    digest = hashes.pop(root.name + "/pivot-bypass.json")
    hashes["pivot-bypass.json"] = digest
    check(
        report == screen.main(root)
        and report["selected"] == p.CHOICE
        and preflight.read(root / "pivot-detour-inputs.json") == p.spec(),
        "selection",
    )
    hashes.update(report["hashes"])
    jobs = []
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-394/detour-{j}.json", hashes)
        prior = preflight.read(root / f"pivot-393/bypass-{j}.json")
        check(
            job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == digest
            and len(job["rows"]) == 8
            and r.digest(job["tokens"])
            and all(
                job[k] == prior[k]
                for k in ("weights", "source", "permutation_layers", "undo_layers")
            ),
            "matching job",
        )
        for row in job["rows"]:
            validate(row)
        jobs.append(job["rows"])
    return jobs, hashes


def cell(jobs, i, frame):
    words = p.pairs()[96 * i : 96 * (i + 1)]
    panel = p.PANELS[i]
    rows = [job[4 * i + p.FRAMES.index(frame)] for job in jobs]

    def read(items):
        return screen.measurements(items, words, frame.endswith("_first"), panel)

    geometry = {"source": perp.geometry(np.concatenate([v["source"] for v in rows]))}
    data = {}
    for pin in ("0", "1"):
        for source in p.SOURCES:
            group = [v["arms"][source][pin] for v in rows]
            for k in configs():
                data[pin + "." + source + "." + k] = read(
                    [v["scores"][k] for v in group]
                )
            if source == "head":
                for k in group[0]["controls"]:
                    c = [v["controls"][k] for v in group]
                    geometry[pin + "." + k] = perp.geometry(
                        np.concatenate([v["geometry"] for v in c])
                    )
                    for s in ("positive", "negative"):
                        data[pin + "." + s + "." + k] = read([v[s] for v in c])
    endpoints = {}
    for j, letter in enumerate(panel):
        native = data["0.head.clean"]["lead"][:, j]
        blocks = (native > 0).reshape(4, 24).sum(1)
        avg = native.reshape(4, 24).mean(1)
        outcomes = {}
        for k, items in data.items():
            v = items["lead"][:, j]
            outcomes[k] = {
                "lead": float(v.mean()),
                "diff": float(items["diff"][:, j].mean()),
                "wins": int((v > 0).sum()),
                "ties": int((v == 0).sum()),
            }
        endpoints[letter] = {
            "blocks": blocks.tolist(),
            "mean_lead": avg.tolist(),
            "eligible": bool(
                blocks.sum() >= 80 and blocks.min() >= 17 and avg.min() > 0
            ),
            "outcomes": outcomes,
        }
    return {
        "endings": endpoints,
        "eligible": all(v["eligible"] for v in endpoints.values()),
        "geometry": geometry,
    }, data


def outcome(data, pin, target, mode, source, metric):
    active = source if source in p.SOURCES else "head"
    baseline = "clean" if mode == "insert" else "changed"
    treated = intervention(target, mode) if source in p.SOURCES else target + "." + mode
    origin = data[pin + "." + active + "." + baseline][metric][:, 0]
    effect = data[pin + "." + source + "." + treated][metric][:, 0]
    return (origin, effect) if mode == "insert" else (effect, origin)


def analyze(last, first):
    terms = {}
    strict = {}
    tests = {}
    controls = ("plus", "minus", "positive", "negative")

    def add(label, v):
        key = label + ".margin"
        check(key not in terms, "unique tests")
        terms[key] = (v, 0)

    for pin in ("0", "1"):
        for target in p.TARGETS:
            for mode in p.MODES:
                name = pin + "." + target + "." + mode
                x, y = outcome(last[1], pin, target, mode, "head", "lead")
                signs = duet.sign(x > 0, y > 0)
                signs["pass"] = signs["p"] < 0.025 / p.FAMILY
                if mode == "restore":
                    origin = last[1][pin + ".head.clean"]["lead"][:, 0] > 0
                    signs.update(
                        original_lost=int((origin & (y <= 0)).sum()),
                        returned=int((origin & (y <= 0) & (x > 0)).sum()),
                    )
                strict[name] = signs
                for metric in ("lead", "diff"):

                    def effects(data, m=metric, t=target, k=pin, direction=mode):
                        values = {}
                        for source in ("head", *controls):
                            left, right = outcome(data, k, t, direction, source, m)
                            values[source] = left - right
                        return values

                    values = effects(last[1])
                    add(name + "." + metric + ".raw", values["head"])
                    for control in controls:
                        add(
                            name + "." + metric + "." + control,
                            values["head"] - values[control],
                        )
                    if metric == "diff":
                        other = effects(first[1])
                        cue = values["head"] - other["head"]
                        add(name + ".cue.raw", cue)
                        for control in controls:
                            add(
                                name + ".cue." + control,
                                cue - (values[control] - other[control]),
                            )
                    if target != "joint":
                        origin = last[1][
                            pin
                            + ".head."
                            + ("clean" if mode == "insert" else "changed")
                        ][metric][:, 0]
                        for j in range(4):
                            if j == (p.SITE if target == "site" else p.PART):
                                continue
                            key = str(j) if target == "site" else "part" + str(j)
                            v = last[1][pin + ".head." + mode + "." + key][metric][:, 0]
                            rival = origin - v if mode == "insert" else v - origin
                            add(
                                name + ".rank." + metric + "." + key,
                                values["head"] - rival,
                            )
    results = trio_stats.evaluate(terms, family=p.FAMILY)
    eligible = last[0]["eligible"] and first[0]["eligible"]
    for name in strict:
        subset = {
            k[len(name) + 1 :]: v
            for k, v in results.items()
            if k.startswith(name + ".")
        }
        checks = {
            m: all(v["pass"] for k, v in subset.items() if k.startswith(m + "."))
            for m in ("lead", "diff", "cue", "rank")
        }
        check(
            all(
                sum(k.startswith(m + ".") for k in subset) == 5
                for m in ("lead", "diff", "cue")
            ),
            "control count",
        )
        source = all(cell[0]["geometry"]["source"]["valid"] for cell in (last, first))
        local = all(cell[0]["geometry"][name]["valid"] for cell in (last, first))
        tests[name] = {
            "eligible": eligible,
            "source": source,
            "readout": local,
            "scores": eligible
            and source
            and local
            and checks["lead"]
            and checks["diff"],
            "cue": eligible and source and local and checks["cue"],
            "strict": eligible and strict[name]["pass"],
        }
        if ".joint." not in name:
            tests[name]["rank"] = eligible and checks["rank"]
    verdict = {}
    for target in p.TARGETS:
        entries = [v for k, v in tests.items() if k.split(".")[1] == target]
        check(len(entries) == 4, "both pins")
        v = {k: all(rec[k] for rec in entries) for k in entries[0]}
        v["path"] = v["scores"] and v["cue"]
        verdict[target] = v
    return {
        "strict": strict,
        "comparisons": results,
        "tests": tests,
        "verdict": verdict,
    }


def main(root=p.ROOT):
    jobs, hashes = load(root)
    cells = {}
    total = 0
    outcomes = []
    for i, panel in enumerate(p.PANELS):
        for phrase in ("copy", "report"):
            first = cell(jobs, i, phrase + "_first")
            last = cell(jobs, i, phrase + "_last")
            test = analyze(last, first)
            total += len(test["comparisons"]) + len(test["strict"])
            cells[panel + "." + phrase + "_first"] = first[0]
            cells[panel + "." + phrase + "_last"] = dict(last[0], **test)
            outcomes.append(test["verdict"])
    check(len(outcomes) == 4 and total <= p.FAMILY, "test budget")
    final = {
        k: {m: all(t[k][m] for t in outcomes) for m in outcomes[0][k]}
        for k in p.TARGETS
    }
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": total,
        "selected": p.CHOICE,
        "verdict": final,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
