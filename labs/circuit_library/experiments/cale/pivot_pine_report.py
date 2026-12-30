"""Signed insertion, restoration and orientation tests for matched AC stems."""

import json

import numpy as np

from experiments.cale import pivot_beech_effects as e
from experiments.cale import pivot_fir_effects as fx
from experiments.cale import pivot_oak_report as oak
from experiments.cale import pivot_pine as p
from experiments.cale import pivot_pine_data as d
from experiments.cale.causal_stats import check


def metrics(raw, truth):
    lead = d.margin(raw, truth)
    return {"margin": lead, "win": (lead > 0).astype(float)}


def behavior(clean, origin, after, batch, donor):
    result = fx.transitions(clean, origin, after)
    strict = batch[:, 7] > batch[:, 8]
    result.update(
        donor=int((strict & (batch[:, 5] == donor)).sum()),
        ties=int((~strict).sum()),
        same_as_clean=int(((after > 0) == (clean > 0)).sum()),
        margin_equal=int((after == clean).sum()),
    )
    return result


def gated(eligible, geometry, role):
    return bool(
        eligible
        and geometry["transfer"]
        and geometry["input"]["matched"]
        and geometry["output"][role]["matched"]
    )


def signed(start, y, control, valid):
    return {
        metric: e.contrasts(
            y[metric] - a,
            {name: c[metric] - a for name, c in control.items()},
            valid,
            p.FAMILY,
        )
        for metric, a in start.items()
    }


def frame(jobs, i, dose, letter, geometry, answer, checks):
    j = "AC".index(letter)
    truth = answer[:, j]
    donor = 34 if j == 0 else 32

    def column(*keys):
        return d.read(jobs, i, *keys)[:, j]

    root = ("probes", dose)
    clean = metrics(column("native"), truth)
    changed = metrics(column(*root, "damaged"), truth)
    values = {"clean.margin": clean["margin"], "damaged.margin": changed["margin"]}
    projection = column(*root, "projection")
    gram = column(*root, "gram")
    for n, k in enumerate(("coordinate", "write_coordinate", "movement", "write_size")):
        values[k] = projection[:, n]
    for n, k in enumerate(p.PARTS):
        values[k + ".norm"] = np.sqrt(gram[:, n, n])
    values["energy"] = np.divide(
        values["coordinate"] ** 2,
        values["movement"] ** 2,
        out=np.zeros(96),
        where=values["movement"] != 0,
    )
    validate = checks["baseline"]["eligible"] and (
        dose != "pulse" or checks["pulse"]["matched"]
    )
    comparisons, counts = {}, {}
    traces = {"clean": clean["margin"], "damaged": changed["margin"]}
    for mode in p.CONTEXTS:
        start = clean if mode == "insert" else changed
        for name in p.variants(dose):
            spec = geometry[mode + "." + name]
            for role in p.BRANCHES:
                key = f"{mode}.{name}.{role}"
                path = (*root, mode, name, "paths", role)
                raw = column(*path, "output")
                end = metrics(raw, truth)
                controls = {
                    q + "." + s: metrics(column(*path, q, s), truth)
                    for q in ("input_null", "output_null")
                    for s in p.SENSES
                }
                comparisons[key] = signed(
                    start, end, controls, gated(validate, spec, role)
                )
                for metric, x in start.items():
                    values[key + "." + metric] = end[metric] - x
                counts[key] = behavior(
                    clean["margin"], start["margin"], end["margin"], raw, donor
                )
                traces[key] = end["margin"]
    return (
        {
            "valid": validate,
            "comparisons": comparisons,
            "counts": counts,
            "opportunity": fx.opportunity(
                clean["margin"], changed["margin"], family=p.FAMILY
            ),
        },
        values,
        traces,
    )


def summarize(frames, traces):
    check(len(frames) == len(traces) == 4, "four matched wordings")
    counts = {}
    values = {k: np.stack([v[k] for v in traces]) for k in traces[0]}
    clean = values["clean"] > 0
    damaged = values["damaged"] > 0
    for key in frames[0]["counts"]:
        items = [row["counts"][key] for row in frames]
        vals = {k: sum(row[k] for row in items) for k in items[0] if k != "paths"}
        vals["paths"] = [sum(j) for j in zip(*(r["paths"] for r in items), strict=True)]
        after = values[key] > 0
        check(
            sum(vals["paths"]) == 384
            and vals["after"] == int(after.sum())
            and vals["same_as_clean"] == int((clean == after).sum())
            and vals["live"] + vals["new_wins"] - vals["new_losses"] == vals["after"],
            "paired counts",
        )
        vals["all_four_match"] = int((clean == after).all(0).sum())
        counts[key] = vals
    return {
        "arms": counts,
        "affected_stems": int((clean & ~damaged).any(0).sum()),
        "initial_wins": int(clean.sum()),
        "damaged_wins": int(damaged.sum()),
        "induced": int((clean & ~damaged).sum()),
        "corrected_initial": int((~clean & damaged).sum()),
        "available": [v["opportunity"]["any"] for v in frames],
    }


def both(flags, dose):
    return {
        metric: {
            role: [
                key
                for key in p.variants(dose)
                if flags["insert." + key + "." + role][metric]["neg"]
                and flags["restore." + key + "." + role][metric]["pos"]
            ]
            for role in p.BRANCHES
        }
        for metric in ("margin", "win")
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames, observed, blocks, trace, geometry = {}, {}, {}, {}, {}
    for i in range(24):
        panel = p.PANELS[i // 8]
        v, r, cue = p.FRAMES[i % 8]
        answer, context = d.context(jobs, i)
        ref = f"{panel}.{v}.{r}.{cue}"
        controls = {
            k: {
                m + "." + a: d.geometry(jobs, i, k, m, a)
                for m in p.CONTEXTS
                for a in p.variants(k)
            }
            for k in p.DOSES
        }
        geometry[ref] = {"context": context, "modes": controls}
        for k, end in p.TARGETS:
            record, values, raw = frame(jobs, i, k, end, controls[k], answer, context)
            tag = f"{panel}.{k}.{end}.{cue}"
            frames[f"{ref}.{k}.{end}"] = record
            blocks.setdefault(tag, []).append(record)
            observed.setdefault(tag, []).append(values)
            trace.setdefault(tag, []).append(raw)
    count = oak.tally(frames)
    check(count == 63360 and count <= p.FAMILY and len(frames) == 72, "planned tails")
    passed = {
        tag: e.combine([v["comparisons"] for v in rows]) for tag, rows in blocks.items()
    }
    per = {tag: both(v, tag.split(".")[1]) for tag, v in passed.items()}
    recurrent = {}
    for dose, end in p.TARGETS:
        for cue in ("first", "last"):
            part = f"{dose}.{end}.{cue}"
            a, b = [per[panel + "." + part] for panel in p.PANELS[:2]]
            recurrent[part] = {
                metric: {
                    role: [k for k in a[metric][role] if k in b[metric][role]]
                    for role in p.BRANCHES
                }
                for metric in ("margin", "win")
            }
    return {
        **meta,
        "count": count,
        "frames": frames,
        "geometry": geometry,
        "passed": passed,
        "recurrent": recurrent,
        "behavior": {k: summarize(rows, trace[k]) for k, rows in blocks.items()},
        "intervals": {
            k: e.intervals(rows, seed=p.SEED) for k, rows in observed.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
