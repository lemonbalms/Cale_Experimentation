"""Audit the 32 head effects on both components without using outcomes for selection."""

import json

import numpy as np

from experiments.cale import pivot_port_report as port
from experiments.cale import pivot_prism as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r = port.f.r


def validate(row, ref):
    check(set(row) == set(p.ARMS) and row["clean"] == row["undo"], "all arms")
    for k, v in (("clean", "clean"), ("all", "value")):
        check(
            row[k]["scores"] == ref["scores"][v]
            and [cell[0] for cell in row[k]["response"]] == ref["movement"][v],
            "386 replay",
        )
    base = r.numbers(row["clean"]["response"], (64, 3, 3))
    check(
        not base[:, :, 1:].any() and np.array_equal(base[::2], base[1::2]),
        "paired denominators",
    )
    for item in row.values():
        r.screen.validate(item["scores"])
        a = r.numbers(item["response"], (64, 3, 3))
        sq, dot, motion = a.transpose(2, 0, 1)
        check(
            np.array_equal(sq, base[:, :, 0])
            and sq.min() >= 0
            and motion.min() >= 0
            and np.allclose(dot**2, sq * motion, atol=0, rtol=1e-6),
            "factor identity",
        )


def load(root):
    check(preflight.read(root / "pivot-prism-inputs.json") == p.spec(), "survey spec")
    hashes, _, refs = port.load(root)
    jobs = []
    for j in range(3):
        prior = preflight.read(root / f"pivot-386/port-{j}.json")
        job = r.screen.raw.read(root / f"pivot-388/prism-{j}.json", hashes)
        check(
            job["survey"] == p.spec()
            and job["baseline"] == hashes[f"pivot-386/port-{j}.json"]
            and all(prior[k] == job[k] for k in prior if k != "rows")
            and len(job["rows"]) == 6,
            "matched worker",
        )
        for row, ref in zip(job["rows"], refs[j], strict=True):
            validate(row, ref)
        jobs.append(job["rows"])
    return jobs, hashes


def scores(item, idx, targets, partner):
    values = np.array(item["values"])[idx]
    top = np.array(item["top"])[idx]
    letters = np.array(item["letters"])[idx]
    gaps = letters[np.arange(len(idx)), targets] - np.where(
        top[:, 0] == targets + 32, values[:, 1], values[:, 0]
    )
    return np.stack([gaps, letters[:, 9] - letters[:, partner]], axis=-1)


def summary(jobs, i, endpoint):
    layout = [p.prev.layout(j)[i] for j in range(3)]
    ref = layout[0]
    partner = ord(ref["panel"][1]) - 65
    chosen = [
        [k for k, w in enumerate(b["words"][:48]) if w[-1] == endpoint] for b in layout
    ]
    check(all(len(x) == 24 for x in chosen), "sample size")
    targets = [
        [ord(b["words"][j][0 if b["frame"] == "first" else -1]) - 65 for j in ks]
        for b, ks in zip(layout, chosen, strict=True)
    ]
    out = {}
    for arm in p.ARMS:
        v = np.concatenate(
            [
                np.array(job[i][arm]["response"])[idx]
                for job, idx in zip(jobs, chosen, strict=True)
            ]
        )
        sq, dot, motion = v.sum(0).T
        check(sq.min() > 0, "nonconstant reference")
        metrics = np.concatenate(
            [
                scores(job[i][arm]["scores"], idx, np.asarray(y), partner)
                for job, idx, y in zip(jobs, chosen, targets, strict=True)
            ]
        )
        out[arm] = {
            "ratio": dict(zip(p.FACTORS, (dot / sq).tolist(), strict=True)),
            "relative_energy": dict(
                zip(p.FACTORS, (motion / sq).tolist(), strict=True)
            ),
            "lead": float(metrics[:, 0].mean()),
            "difference": float(metrics[:, 1].mean()),
            "wins": int((metrics[:, 0] > 0).sum()),
        }
    return out


def main(root=p.ROOT):
    jobs, hashes = load(root)
    order = []
    data = {}
    for i, batch in enumerate(p.prev.layout(0)):
        key = batch["panel"] + "." + batch["frame"]
        data[key] = {c: summary(jobs, i, c) for c in batch["panel"]}
        if batch["frame"] != "first":
            order.append(key)
    selected = {
        k: p.choose(
            [[data[case]["J"][f"h{h}"]["ratio"][k] for case in order] for h in p.HEADS]
        )
        for k in ("gate", "up")
    }
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "order": order,
        "selected": selected,
        "cells": data,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
