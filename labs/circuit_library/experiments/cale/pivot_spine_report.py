"""Trace directed answer changes with the bypass held and its descendants reopened."""

import hashlib
import itertools
import json

from experiments.cale import pivot_spine as p
from experiments.cale import pivot_strand_report as s
from experiments.cale import preflight
from experiments.cale.causal_stats import check

N = p.NATIVE


def validate(row, i):
    check(set(row) == {"scores", "turns"}, "416 schema")
    s.coverage(row, p)


def contributions(values):
    out = dict.fromkeys(p.BITS, 0.0)
    for order in itertools.permutations(p.BITS):
        mask = 0
        for bit in order:
            out[bit] += (values[mask | bit] - values[mask]) / 6
            mask |= bit
    check(abs(sum(out.values()) - values[7] + values[0]) < 1e-8, "three paths")
    return list(out.values())


def evaluate(pair, j, prior):
    first, last = pair
    gap = s.r.at(pair, "loss", j)

    def v(k, f="T", a=last):
        return a[k][f][:, j]

    def sign(x, y):
        return s.sign(x, y, p.FAMILY)

    def compare(a, b):
        return {
            f + "." + label: sign(v(x, f), v(y, f))
            for f in ("T", "C")
            for label, x, y in (("up", a, b), ("down", b, a))
        }

    tests = {"prefix": compare(N + ".prefix", N)}
    verdict = {}
    allocation = {}

    def follows(rec):
        return rec["T.up"]["pass"] and rec["C.down"]["pass"]

    for key in p.SOURCES:
        labels = [p.arm(key, m) for m in range(8)]
        closed = labels[0]
        old = v(N, "C", first)
        kept = int((old & v(closed, "C", first)).sum()) >= 0.95 * old.sum()
        control = {
            "switch": sign(v(closed), v(N)),
            "overFirst": sign(v(closed), v(closed, "T", first)),
            "loss": sign(v(N, "C"), v(closed, "C")),
        }
        tests[key + ".closed"] = control
        effects = {
            "open": compare(key, closed),
            "prefix": compare(key + ".prefix", key),
        }
        for bit in p.BITS:
            effects[f"drop{bit}"] = compare(key, labels[7 ^ bit])
            effects[f"only{bit}"] = compare(labels[bit], closed)
        tests.update({key + "." + k: rec for k, rec in effects.items()})
        source = prior["verdict"][key]["forward"]
        verdict[key] = {
            "source": source,
            "kept": bool(kept),
            "closed": bool(
                source and kept and all(x["pass"] for x in control.values())
            ),
            **{k: source and follows(rec) for k, rec in effects.items()},
        }
        allocation[key] = {
            "T": contributions([float(v(k).mean()) for k in labels]),
            "loss": contributions([float(gap[k].mean()) for k in labels]),
        }
    return {"verdict": verdict, "tests": tests, "allocation": allocation}


def main(root=p.ROOT):
    jobs, hashes, fold = s.r.base.load(
        root, p, "spine", 416, "lattice", validate, source_id=406
    )
    report = root / "pivot-filament.json"
    prev = preflight.read(report)
    check(prev["spec"] == p.prev.spec(), "415 source")
    hashes[report.name] = hashlib.sha256(report.read_bytes()).hexdigest()
    for j in range(3):
        name = f"pivot-415/filament-{j}.json"
        other = s.r.base.r.screen.raw.read(root / name, hashes)
        check(
            hashes[name] == prev["hashes"][name]
            and other["tokens"]
            == preflight.read(root / f"pivot-416/spine-{j}.json")["tokens"],
            "matched tokens",
        )
        for a, b in zip(jobs[j], other["rows"], strict=True):
            check(
                all(a["scores"][k] == b["scores"][k] for k in (N, *p.SOURCES)),
                "shared scores",
            )
    rows = [s.collect(jobs, i, p) for i in range(24)]
    frames = {}
    cells = {}
    for i, (desc, _) in enumerate(rows):
        panel = p.PANELS[i // 8]
        verb, word, cue = p.FRAMES[i % 8]
        key = f"{panel}.{verb}.{word}"
        frames[key + "." + cue] = desc
        if cue == "first":
            continue
        pair = [v for _, v in rows[i - 1 : i + 1]]
        for j, ch in enumerate(panel):
            label = key + "." + ch
            cells[label] = evaluate(pair, j, prev["cells"][label])
    count = sum(len(t) for cell in cells.values() for t in cell["tests"].values())
    check(count == 1776 <= p.FAMILY, "416 tests")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "frames": frames,
        "cells": cells,
        "fold": fold,
        "count": count,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
