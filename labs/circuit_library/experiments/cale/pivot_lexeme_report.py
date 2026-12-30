"""Reconstruct donor transfers, measured doses and paired tests on fresh lists."""

import json

import numpy as np

from experiments.cale import pivot_lexeme as p
from experiments.cale import pivot_phrase_report as prev
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r, m = prev.r, prev.m
SCORES = tuple(x + "." + h for x in p.EDITS for h in p.HEADS)
METRICS = ("logit", "gain", "clean.lead", "clean.diff", "loss.lead", "loss.diff")
CONTRASTS = ("whole", "block", "remove", "axis", "plus", "minus", "rescue", "remaining")


def bf16_values(x):
    # Stored logits and gains were cast from the live tensors without decimal rounding.
    values = x.astype(np.float32)
    return np.array_equal(x, values) and not (values.view(np.uint32) & 0xFFFF).any()


def validate(item, donor):
    check(set(item["scores"]) == set(SCORES), "all forward runs")
    for rec in item["scores"].values():
        r.screen.validate(rec)
    geometry = r.numbers(item["geometry"], (64, 8))
    check(
        geometry[:, 1:6].min() >= 0 and (geometry[:, 1] + 1e-8 >= geometry[:, 2]).all(),
        "lengths",
    )
    check(
        (abs(geometry[:, 6:]) <= geometry[:, 3:4] * geometry[:, 4:6] + 1e-8).all(),
        "dot products",
    )
    block = r.numbers(item["block"], (64, 2, 4))
    other = r.numbers(donor["block"], (64, 2, 4))
    change = other[:, 0, p.BLOCK - 1] - block[:, 0, p.BLOCK - 1]
    check(np.allclose(change, geometry[:, 0], atol=1e-8, rtol=0), "projected transfer")
    reverse = r.numbers(donor["geometry"], (64, 8))
    check(
        np.allclose(geometry[:, 0], -reverse[:, 0], rtol=0, atol=1e-8)
        and np.allclose(geometry[:, 1:3], reverse[:, 1:3], rtol=0, atol=1e-8),
        "bidirectional geometry",
    )
    for field in ("logits", "gains"):
        check(set(item[field]) == set(p.EDITS), "all interventions")
        a = {k: r.numbers(v, (64, 4)) for k, v in item[field].items()}
        check(
            all(np.array_equal(v[:, ::2], a["native"][:, ::2]) for v in a.values()),
            "unchanged rows",
        )
        check(
            np.array_equal(
                a["whole"][:, 1::2], np.asarray(donor[field]["native"])[:, 1::2]
            )
            and np.array_equal(
                a["block"][:, 1::2], np.asarray(donor[field]["rest"])[:, 1::2]
            ),
            "counterfactual reciprocity",
        )
        check(all(bf16_values(y) for y in a.values()), "BF16 edge")
    for k, z in item["logits"].items():
        raw = np.array(z) / 4
        check(
            np.max(np.abs(np.array(item["gains"][k]) - 2 / (1 + np.exp(-raw)))) < 0.004,
            "sigmoid",
        )
        if k in ("native", "block", "rest", "whole"):
            x = block[:, 0].copy()
            if k in ("block", "whole"):
                x[:, p.BLOCK - 1] = other[:, 0, p.BLOCK - 1]
            if k in ("rest", "whole"):
                idx = np.arange(4) != p.BLOCK - 1
                x[:, idx] = other[:, 0, idx]
            check((abs(prev.gap(raw) - x.sum(1)) < 0.2).all(), "actual projection")


def precision(items):
    stats = {}
    check(len({x["reduced"] for x in items}) == 1, "precision setting")
    stats["reduced"] = items[0]["reduced"]
    d = np.concatenate([np.array(x["block"])[:, 0].sum(1) for x in items])
    live = np.concatenate([np.asarray(x["logits"]["native"]) for x in items]) / 4
    exact = np.concatenate([r.numbers(x["controlled"], (64, 4)) for x in items]) / 4
    check(bf16_values(exact), "BF16 diagnostic")
    geom = np.concatenate([np.asarray(x["geometry"]) for x in items])
    # 4 times the projection divided by the ideal displacement norm recovers
    # the norm of one fixed pair of row segments across all workers and prompts.
    row_norm = (4 * np.abs(geom[:, 0]) @ geom[:, 2]) / (geom[:, 2] @ geom[:, 2])
    check(
        np.isfinite(row_norm)
        and row_norm > 0
        and np.allclose(
            row_norm * geom[:, 2], 4 * np.abs(geom[:, 0]), rtol=1e-8, atol=1e-8
        ),
        "single axis length",
    )
    stats["axis_norm"] = float(row_norm)
    for k, y in (("live", live), ("controlled", exact)):
        err = abs(prev.gap(y) - d)
        check(err.max() < 0.2, "precision guard")
        misses = err > 0.004 * (abs(y[:, 1]) + abs(y[:, 3])) + 0.0001
        stats[k] = {
            "n": len(err),
            "single_rounding_misses": int(misses.sum()),
            "mean": float(err.mean()),
            "max": float(err.max()),
        }
    stats["changed"] = int((prev.gap(live) != prev.gap(exact)).sum())
    return stats


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-phrase.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-phrase.json") == p.PRIOR
        and preflight.read(root / "pivot-lexeme-inputs.json") == p.spec(),
        "reference",
    )
    hashes["pivot-phrase.json"] = p.PRIOR
    check(
        prev.selection(ref["panels"]) == ref["selection"]
        and [ref["selection"][k] for k in ("token", "block")] == [p.TOKEN, p.BLOCK],
        "precommit",
    )
    jobs = []
    for j in range(3):
        key = f"pivot-399/phrase-{j}.json"
        old = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-400/lexeme-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 16
            and r.digest(job["tokens"])
            and job["tokens"] != old["tokens"]
            and job["parameter"] == p.WEIGHT
            and job["site"] == [p.TOKEN, p.BLOCK]
            and all(
                job[k] == old[k]
                for k in (
                    "source",
                    "weights",
                    "undo_layers",
                    "permutation_layers",
                    "positions",
                )
            ),
            "matching trunk",
        )
        for i, row in enumerate(job["rows"]):
            validate(row, job["rows"][p.partner(i)])
        jobs.append(job)
    check(len({job["tokens"] for job in jobs}) == 3, "distinct inputs")
    return [job["rows"] for job in jobs], hashes


def dose(geo):
    s = (geo[:, 1:6] ** 2).sum(0)
    check(s[2] > 0 and min(s[3:]) > 0, "positive dose")
    ratio = np.sqrt(s[3:] / s[2])
    cosine = geo[:, 6:].sum(0) / np.sqrt(s[3:] * s[2])
    return {
        "ratio": ratio.tolist(),
        "cosine": cosine.tolist(),
        "rms": np.sqrt(s / len(geo)).tolist(),
        "zeros": (geo[:, 1:6] == 0).sum(0).tolist(),
        "pass": bool(abs(ratio - 1).max() <= 0.05 and abs(cosine).max() <= 0.05),
    }


def cell(jobs, panel, frame):
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    rows = [job[8 * panel + p.FRAMES.index(frame)] for job in jobs]
    block = prev.select([x["block"] for x in rows], words).reshape(96, 2, 4)
    geo = prev.select([x["geometry"] for x in rows], words)
    scores = {
        k: m.b.measurements(
            [row["scores"][k] for row in rows],
            words,
            frame[-1] == "first",
            p.PANELS[panel],
        )
        for k in SCORES
    }
    values = {}
    for k in p.EDITS:
        z = prev.select([x["logits"][k] for x in rows], words)
        y = prev.select([x["gains"][k] for x in rows], words)
        row = {"logit": prev.gap(z) / 4, "gain": prev.gap(y)}
        for metric in ("lead", "diff"):
            clean = scores[k + ".clean"][metric][:, 0]
            row["clean." + metric] = clean
            row["loss." + metric] = clean - scores[k + ".h5"][metric][:, 0]
        values[k] = row
    summary = {
        **prev.eligibility(scores["native.clean"]),
        "dose": dose(geo),
        "scores": prev.describe(scores, p.PANELS[panel]),
        "means": {
            k: {m0: float(x.mean()) for m0, x in rec.items()}
            for k, rec in values.items()
        },
        "blocks": block.mean(0).tolist(),
    }
    return summary, values, scores, block[:, 0] - block[:, 1]


def contrasts(v):
    return {
        "whole": v["whole"],
        "block": v["block"],
        "remove": v["whole"] - v["rest"],
        "axis": v["axis"],
        "plus": v["axis"] - v["plus"],
        "minus": v["axis"] - v["minus"],
        "rescue": v["block"] - v["residual"],
        "remaining": v["axis"] - v["residual"],
    }


def changes(a, metric, sign):
    return {k: sign * (row[metric] - a["native"][metric]) for k, row in a.items()}


def analyze_pair(group):
    # group contains the two word settings. Results 0 and 1 are grouped by stem.
    terms = {}
    strict = {}
    a, b = [q["last"] for q in group]
    blocks = b[3] - a[3]
    terms["replication.total"] = blocks.sum(1)
    terms["replication.selected"] = blocks[:, p.BLOCK - 1]
    for metric in METRICS:
        natural = b[1]["native"][metric] - a[1]["native"][metric]
        for tag, s in prev.SIGNS:
            terms["word." + metric + "." + tag] = s * natural
    for name, entry, sign in zip(("forward", "back"), group, (1, -1), strict=True):
        for metric in METRICS:
            last = changes(entry["last"][1], metric, sign)
            prefix = name + "." + metric + "."
            for k, x in contrasts(last).items():
                terms[prefix + k] = x
            for key in ("whole", "block", "axis"):
                terms[prefix + key + ".neg"] = -last[key]
            for tag, s in prev.SIGNS:
                terms[prefix + "equal." + tag] = (
                    0.03 if metric == "gain" else 0.05
                ) + s * (last["axis"] - last["block"])
            if metric.endswith(".diff"):
                first = changes(entry["first"][1], metric, sign)
                for k, x in contrasts(first).items():
                    terms[prefix + "cue." + k] = terms[prefix + k] - x
        for head in p.HEADS:
            scores = entry["last"][2]
            for edit in ("whole", "block", "axis"):
                y = scores["native." + head]["lead"][:, 0] > 0
                x = scores[edit + "." + head]["lead"][:, 0] > 0
                for tag, s in prev.SIGNS:
                    result = m.duet.sign(x, y) if s == sign else m.duet.sign(y, x)
                    result["pass"] = result["p"] < 0.025 / p.FAMILY
                    strict[f"{name}.{head}.{edit}.{tag}"] = result
    check(len(terms) == 202 and len(strict) == 24, "contrast count")
    return terms, strict


def verdict(tests, group):
    eligible = all(
        entry[cue][0]["eligible"] for entry in group for cue in ("first", "last")
    )
    dose_ok = all(
        entry[cue][0]["dose"]["pass"] for entry in group for cue in ("first", "last")
    )
    result = {
        "eligible": eligible,
        "dose": dose_ok,
        "replication": eligible
        and all(tests["replication." + k]["pass"] for k in ("total", "selected")),
    }
    for metric in METRICS:
        prefixes = [d + "." + metric + "." for d in ("forward", "back")]

        def passed(tags, keys=prefixes):
            return all(tests[prefix + k]["pass"] for prefix in keys for k in tags)

        angle = passed(("axis", "plus", "minus", "rescue", "remaining"))
        transfer = passed(("whole", "block", "remove"))
        equivalent = passed(("equal.pos", "equal.neg"))
        entry = {
            "transfer": eligible and transfer,
            "axis": eligible and angle and dose_ok,
            "equivalent": eligible and equivalent,
        }
        if metric.endswith(".diff"):
            entry["cue"] = eligible and passed(["cue." + k for k in CONTRASTS])
        result[metric] = entry
    return result


def main(root=p.ROOT):
    jobs, hashes = load(root)
    panels = {}
    count = 0
    for i, panel in enumerate(p.PANELS):
        cells = {frame: cell(jobs, i, frame) for frame in p.FRAMES}
        cases = {}
        terms = {}
        for j, (a, b) in enumerate(p.prev.PHRASES):
            second = p.partner(2 * j) // 2
            if j >= second:
                continue
            words = ((a, b), p.prev.PHRASES[second])
            key = words[0][int(p.TOKEN == "verb")]
            group = [
                {cue: cells[(*word, cue)] for cue in ("first", "last")}
                for word in words
            ]
            tests, strict = analyze_pair(group)
            terms.update(
                {key + "." + k + ".margin": (val, 0) for k, val in tests.items()}
            )
            count += len(tests) + len(strict)
            cases[key] = (group, strict, words)
        check(len(terms) == 404, "both fixed words")
        results = trio_stats.evaluate(terms, family=p.FAMILY)
        panels[panel] = {}
        for key, (group, strict, words) in cases.items():
            tests = {
                k.removeprefix(key + ".").removesuffix(".margin"): val
                for k, val in results.items()
                if k.startswith(key + ".")
            }
            panels[panel][key] = {
                "verdict": verdict(tests, group),
                "tests": tests,
                "strict": strict,
                "cells": {
                    ".".join(word): {cue: x[0] for cue, x in entry.items()}
                    for word, entry in zip(words, group, strict=True)
                },
            }
    check(count == 904 <= p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "precision": precision([a for job in jobs for a in job]),
        "hashes": hashes,
        "site": [p.TOKEN, p.BLOCK],
        "count": count,
        "panels": panels,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
