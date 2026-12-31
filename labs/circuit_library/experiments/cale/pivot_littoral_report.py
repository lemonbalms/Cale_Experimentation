"""Evaluate the frozen boundary hierarchy without picking a site from the results."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_verify as verify
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check


def contrasts(d, peer, design=p):
    p = design
    result = dict(d)
    result["peer"] = d["whole"] - peer["whole"]
    result["peerGate"] = d["gate"] - peer["gate"]
    for role in p.MODES:
        for edit in ("put", "back"):
            prefix = f"{role}.{edit}."
            for site in p.REGIONS:
                result[prefix + "peer." + site] = d[prefix + site] - peer[prefix + site]
            for site, parent in p.PARENTS.items():
                base = d["whole"] if parent == "whole" else d[prefix + parent]
                result[prefix + "half." + site] = d[prefix + site] - base / 2
            for site, refs in p.REFERENCES.items():
                for ref in refs:
                    result[prefix + f"over.{site}.{ref}"] = (
                        d[prefix + site] - d[prefix + ref]
                    )
    return result


def decisions(tests, means, design=p):
    p = design
    out = core.reversal_verdict(tests, means)
    for role in p.MODES:

        def both(name, role=role):
            return all(
                tests[f"{role}.{edit}.{name}"]["positive"]["passed"]
                for edit in ("put", "back")
            )

        for s in p.REGIONS:
            out[f"{role}.{s}"] = out["reversal"] and both(s)
            out[f"{role}.peer.{s}"] = out[f"{role}.{s}"] and both("peer." + s)
        # Keep the local comparisons visible when a parent gate fails.
        for s, parent in p.PARENTS.items():
            targets = p.REFERENCES.get(s, ())
            passed = (
                out[f"{role}.{s}"]
                and both("half." + s)
                and all(both(f"over.{s}.{ref}") for ref in targets)
            )
            out[f"{role}.local.{s}"] = passed
            out[f"{role}.path.{s}"] = passed and (
                parent == "whole" or out[f"{role}.path.{parent}"]
            )
    return out


def paired(data, design=p):
    p = design
    flags = {}
    for h in ("7", "6"):
        by_stage = {s: data[s, h]["flip"] > 0 for s in p.STAGES}
        pre_post = by_stage["pre"] & by_stage["post"]
        full = pre_post & by_stage["live"]
        flags[h + ".prePost"] = pre_post
        flags[h + ".through"] = full
        flags[h + ".withFixed"] = full & by_stage["fixed"]
        flags[h + ".withGate"] = full & (data["live", h]["gateFlip"] > 0)
        for site in p.REGIONS:
            for role in p.MODES:
                d = data["live", h]
                # An item-level direction check, separate from any condition test.
                flags[f"{h}.{role}.{site}"] = (
                    full
                    & (d[f"{role}.put.{site}"] > 0)
                    & (d[f"{role}.back.{site}"] > 0)
                )
    flags["shared"] = flags["7.through"] & flags["6.through"]
    flags["sevenOnly"] = flags["7.through"] & ~flags["6.through"]
    flags["sixOnly"] = flags["6.through"] & ~flags["7.through"]
    return {k: int(x.sum()) for k, x in flags.items()}


def cell(jobs, i, z):
    row, data = core.cell(jobs, i, z, design=p, contrasts=contrasts, judge=decisions)
    row["paired"] = paired(data)
    row["changed"] = {
        k: np.sum([j[i]["changed"][k][z] for j in jobs], axis=0).tolist()
        for k in ("x", "k", "v")
    }
    return row, data


def paired_interval(weights, matrix):
    # Keep multiplicities integer-valued during reduction. Dividing each weight
    # first introduced platform-dependent rounding at exactly half-way bounds.
    counts = np.rint(weights * 192)
    check(
        np.array_equal(weights, counts / 192)
        and np.all(counts >= 0)
        and counts.shape[1] == 192
        and np.all(counts.reshape(-1, 2, 96).sum(-1) == 96),
        "paired draws",
    )
    draws = (counts @ matrix) / 192
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return np.stack([lo, matrix.mean(0), hi], axis=-1)


def run(root=p.ROOT):
    jobs, doc = verify.load(root)
    cells = [cell(jobs, i, z) for i in range(p.CELLS) for z in (0, 1)]
    core.assemble(doc, cells, p, interval=paired_interval)
    for c, summary in enumerate(doc["summary"]):
        items = [r for r in doc["rows"] if r["context"] == c]
        summary["paired"] = core.add_fields([r["paired"] for r in items])
        # Each pair occurs once per query direction. Count the pair once.
        pairs = [r for r in items if r["cue"] == "first"]
        check(len(pairs) == 8, "pair population")
        summary["changed"] = {
            k: np.sum([r["changed"][k] for r in pairs], axis=0).tolist()
            for k in ("x", "k", "v")
        }
    return doc


if __name__ == "__main__":
    doc = core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-littoral.json",
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    for s in doc["summary"]:
        v = s["live"]["7"]["verdict"]
        print(
            s["eligible"], v["reversal"], [v["both.path." + site] for site in p.PARENTS]
        )
