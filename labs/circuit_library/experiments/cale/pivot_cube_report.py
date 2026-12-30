"""Reconstruct all crossed scores, allocate the drop, and keep the context interactions."""

import json
from math import comb

import numpy as np

from experiments.cale import pivot_cube as p
from experiments.cale import pivot_lexeme_report as prev
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r, m = prev.r, prev.m
BITS = {key: 1 << i for i, key in enumerate(p.SITES)}
GROUPED = {"head": 1, "even": 2, "context": 4}
FORMS = ("Reply", "Answer")
METRICS = ("loss", "lead", "clean", "cue")
SIGNS = prev.prev.SIGNS
ANCHORS = {**BITS, "joint": 3, "context": 60}


def geometry(x):
    a = r.numbers(x, (64, 5))
    check(
        (a[:, [0, 1, 3]] >= 0).all()
        and (abs(a[:, [2, 4]]) <= a[:, [1, 3]] * a[:, :1] + 1e-7).all(),
        "head geometry",
    )
    return a


def matched(x):
    size = np.linalg.norm(x[:, [0, 1, 3]], axis=0)
    check(size.min() > 0, "nonzero intervention")
    ratio = size[1:] / size[0]
    cosine = x[:, [2, 4]].sum(0) / (size[0] * size[1:])
    return {
        "ratio": ratio.tolist(),
        "cosine": cosine.tolist(),
        "rms": (size / np.sqrt(len(x))).tolist(),
        "zeros": (x[:, 0] == 0).sum().item(),
        "pass": bool(max(abs(ratio - 1).max(), abs(cosine).max()) <= 0.05),
    }


def validate(row, peer, host):
    g = geometry(row["geometry"])
    check(
        np.array_equal(g[:, 0], np.asarray(peer["geometry"])[:, 0]),
        "bidirectional dose",
    )
    native, alt = [r.numbers(entry["logits"], (64, 4)) for entry in (row, peer)]
    check(set(row["gains"]) == {"0", "2", "8", "10"}, "gain masks")
    for key, values in row["gains"].items():
        mask = int(key)
        z = native.copy()
        if mask & 2:
            z[:, 1::2] = alt[:, 1::2]
        if mask & 8:
            z[:, ::2] = alt[:, ::2]
        y = r.numbers(values, (64, 4))
        check(
            prev.bf16_values(y)
            and abs(y - 2 / (1 + np.exp(-z / 4))).max() < 0.004
            and np.array_equal(y, peer["gains"][str(10 ^ mask)]),
            "gain values",
        )
        for start, bit in ((1, 2), (0, 8)):
            source = peer if mask & bit else row
            check(
                np.array_equal(
                    y[:, start::2], np.array(source["gains"]["0"])[:, start::2]
                ),
                "isolated rows",
            )
    wanted = {
        p.score_key(k, mode)
        for k in range(32 * host, 32 * (host + 1))
        for mode in p.MODES
    }
    wanted.update(c + "." + mode for c in p.CONTROLS for mode in p.MODES)
    check(set(row["scores"]) == wanted, "complete crossed cells")
    for record in row["scores"].values():
        r.screen.validate(record)


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-lexeme.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-lexeme.json") == p.PRIOR
        and preflight.read(root / "pivot-cube-inputs.json") == p.spec(),
        "reference",
    )
    hashes["pivot-lexeme.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        key = f"pivot-400/lexeme-{j}.json"
        old = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-401/cube-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 16
            and r.digest(job["tokens"])
            and job["tokens"] != old["tokens"]
            and job["parameter"] == p.INJECTION
            and job["weights"]["source38"] == p.OUTPUT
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
        check(
            len(job["fold"]) == 38
            and all(
                calls == 32 and 0 <= fallback <= 32 and count + 64 * fallback >= 158
                for calls, count, fallback in job["fold"]
            ),
            "preterminal audits",
        )
        for i, row in enumerate(job["rows"]):
            validate(row, job["rows"][p.prev.partner(i)], (i // 2) % 2)
        jobs.append(job)
    check(len({job["tokens"] for job in jobs}) == 3, "distinct inputs")
    return [job["rows"] for job in jobs], hashes, [job["fold"] for job in jobs]


def cell(jobs, panel, verb, cue, *, words=None):
    if words is None:
        words = p.pairs()[96 * panel : 96 * (panel + 1)]
    scores, checks, doses = {}, {}, {}
    for host, form in enumerate(FORMS):
        frame = (verb, form, cue)
        rows = [job[8 * panel + p.FRAMES.index(frame)] for job in jobs]
        for key in rows[0]["scores"]:
            label = form + "." + key if key.split(".")[0] in p.CONTROLS else key
            check(label not in scores, "unique")
            scores[label] = m.b.measurements(
                [row["scores"][key] for row in rows],
                words,
                cue == "first",
                p.PANELS[panel],
            )
        checks[form] = prev.prev.eligibility(scores[p.score_key(63 * host, "clean")])
        doses[form] = matched(np.vstack([geometry(row["geometry"]) for row in rows]))
    check(len(scores) == 136, "cube")
    return {
        "eligible": all(x["eligible"] for x in checks.values()),
        "checks": checks,
        "dose": doses,
        "scores": prev.prev.describe(scores, p.PANELS[panel]),
    }, scores


def allocate(y, names):
    """Permutation average computed by exact subset sizes. Positive is a drop."""
    n = len(names)
    check(y.shape[0] == 2**n, "cube size")
    out = {}
    edges = {}
    for name, bit in names.items():
        order = [i for i in range(len(y)) if not i & bit]
        edges[name] = {i: y[i] - y[i | bit] for i in order}
        out[name] = sum(
            edges[name][i] / (n * comb(n - 1, i.bit_count())) for i in order
        )
    check(
        np.allclose(sum(out.values()), y[0] - y[-1], rtol=0, atol=1e-10),
        "sum over all orders",
    )
    return out, edges


def interaction(y):
    """Anchored inclusion-exclusion coefficients of Reply minus each hybrid."""
    x = y[0] - y
    for bit in BITS.values():
        for k in range(64):
            if k & bit:
                x[k] -= x[k ^ bit]
    check(
        np.allclose(x.sum(axis=0), y[0] - y[-1], rtol=0, atol=1e-10), "interaction sum"
    )
    return x


def endpoint(scores, metric, j=0):
    def value(key):
        idx = "diff" if metric == "loss" else "lead"
        clean = scores[key + ".clean"][idx][:, j]
        swap = scores[key + ".swap"][idx][:, j]
        return (
            clean
            if metric == "clean"
            else (clean - swap) * (-1 if j and metric == "loss" else 1)
        )

    values = np.stack([value(f"{i:02d}") for i in range(64)])
    control = {
        word + "." + k: value(word + "." + k) for word in FORMS for k in p.CONTROLS
    }
    return values, control


def contrasts(y, control):
    out = {"native.Reply": y[0], "native.Answer": y[63], "total": y[0] - y[63]}
    amounts, edges = allocate(y, BITS)
    out.update({"share." + k: v for k, v in amounts.items()})
    for name, bit in ANCHORS.items():
        out["first." + name] = y[0] - y[bit]
        out["last." + name] = y[63 ^ bit] - y[63]
    for name, x in control.items():
        out["orthogonal." + name] = x - y[1] if name.startswith("Reply.") else y[62] - x
    small = y[[0, 1, 2, 3, 60, 61, 62, 63]]
    grouped = allocate(small, GROUPED)[0]
    out.update({"group." + k: v for k, v in grouped.items()})
    for j, word in enumerate(FORMS):
        k = 60 * j
        out["interaction." + word] = y[k + 1] + y[k + 2] - y[k] - y[k + 3]
    check(len(out) == 34, "contrast set")
    return out, {
        "values": y.mean(1).tolist(),
        "edges": {
            k: {str(i): float(x.mean()) for i, x in v.items()} for k, v in edges.items()
        },
        "interactions": interaction(y).mean(1).tolist(),
        "summary": {k: float(v.mean()) for k, v in out.items()},
    }


def strict(scores):
    def win(i, mode="clean"):
        return scores[p.score_key(i, mode)]["lead"][:, 0] > 0

    pairs = {}
    for host, word in enumerate(FORMS):
        anchor = 63 * host
        pairs["peer." + word] = (win(anchor), win(anchor, "swap"))
        for name, bit in {**BITS, "joint": 3, "whole": 63}.items():
            x, y = win(anchor), win(anchor ^ bit)
            pairs[word + "." + name] = (y, x) if host else (x, y)
    tests = {}
    for key, (x, y) in pairs.items():
        for tag, s in SIGNS:
            rec = m.duet.sign(x, y) if s == 1 else m.duet.sign(y, x)
            rec["pass"] = rec["p"] < 0.025 / p.FAMILY
            tests[key + "." + tag] = rec
    return tests


def analyze(first, last):
    eligible = first[0]["eligible"] and last[0]["eligible"]
    dose = all(
        item["pass"] for cell in (first, last) for item in cell[0]["dose"].values()
    )
    terms = {}
    summaries = {}
    for j, subject in enumerate(("J", "partner")):
        summaries[subject] = {}
        for metric in METRICS:
            y, ctrl = endpoint(last[1], "loss" if metric == "cue" else metric, j)
            if metric == "cue":
                other, controls = endpoint(first[1], "loss", j)
                y = y - other
                ctrl = {k: v - controls[k] for k, v in ctrl.items()}
            delta, info = contrasts(y, ctrl)
            summaries[subject][metric] = info
            if j:
                continue
            for k, v in delta.items():
                for tag, sign in SIGNS:
                    terms[f"{metric}.{k}.{tag}.margin"] = (sign * v, 0)
            if metric == "loss":
                for a in p.SITES:
                    for b in p.SITES:
                        if a != b:
                            terms[f"above.{a}.{b}.margin"] = (
                                delta["share." + a] - delta["share." + b],
                                0,
                            )
    signs = strict(last[1])
    check(len(terms) == 302 and len(signs) == 36, "test count")
    tests = {
        k.removesuffix(".margin"): v
        for k, v in trio_stats.evaluate(terms, family=p.FAMILY).items()
    }
    verdict = {}
    for name in p.SITES:
        keys = ["total", "share." + name, "first." + name, "last." + name]
        if name == "head":
            keys.extend(
                "orthogonal." + word + "." + k for word in FORMS for k in p.CONTROLS
            )
        gates = {
            metric: all(tests[metric + "." + k + ".pos"]["pass"] for k in keys)
            for metric in ("loss", "cue")
        }
        verdict[name] = {
            "endpoint": gates["loss"],
            "specific": gates["cue"],
            "consistent": eligible and all(gates.values()) and (name != "head" or dose),
            "dominates": eligible
            and all(tests[f"above.{name}.{b}"]["pass"] for b in p.SITES if b != name),
        }
    return {
        "eligible": eligible,
        "dose": dose,
        "first": first[0],
        "last": last[0],
        "summary": summaries,
        "tests": tests,
        "strict": signs,
        "verdict": verdict,
    }


def selection(cells):
    floors = {
        k: min(
            row["summary"]["J"]["loss"]["summary"]["share." + k]
            for row in cells.values()
        )
        for k in p.SITES
    }
    return {"site": max(floors, key=floors.get), "floors": floors}


def main(root=p.ROOT):
    jobs, hashes, fold = load(root)
    cells = {}
    for i, panel in enumerate(p.PANELS):
        for verb in ("copy", "report"):
            cells[panel + "." + verb] = analyze(
                *(cell(jobs, i, verb, cue) for cue in ("first", "last"))
            )
    count = sum(len(c["tests"]) + len(c["strict"]) for c in cells.values())
    check(count == 1352 <= p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "fold": fold,
        "count": count,
        "selection": selection(cells),
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
