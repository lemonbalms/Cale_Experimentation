"""Audit 386 with all calibration prompts excluded before any outcome analysis."""

import json

import numpy as np

from experiments.cale import pivot_ferry_report as f
from experiments.cale import pivot_ledger_report as ledger
from experiments.cale import pivot_port as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def load(root):
    check(preflight.read(root / "pivot-port-inputs.json") == p.spec(), "manifest")
    hashes = {}
    prior = f.r.screen.raw.read(root / "pivot-ledger.json", hashes)
    parent = hashes.pop(root.name + "/pivot-ledger.json")
    hashes["pivot-ledger.json"] = parent
    check(prior == ledger.main(root) and prior["selection"] == p.SITE, "selection")
    jobs = []
    weights = None
    for j in range(3):
        job = f.r.screen.raw.read(root / f"pivot-386/port-{j}.json", hashes)
        weights = weights or job["weights"]
        ref = preflight.read(root / f"pivot-384/ferry-{j}.json")["weights"]
        check(
            job["spec"] == p.spec()
            and job["job"] == j
            and job["prior"] == parent
            and job["source"] == "linear_attn.out_proj"
            and job["weights"] == weights
            and weights == dict(ref, source38=weights["source38"])
            and f.r.digest(weights["source38"])
            and f.r.digest(job["tokens"])
            and job["permutation_layers"] == 40
            and job["undo_layers"] == 2
            and len(job["rows"]) == 6,
            "worker",
        )
        for row in job["rows"]:
            f.validate(row, p)
            verify_reflection(row)
        jobs.append(job["rows"])
    return hashes, weights, jobs


def verify_reflection(row):
    sq, dot = f.r.numbers(row["reflection"], (64, 2)).T
    dose = f.r.numbers(row["dose"], (64, 2), True)
    check(
        (abs(dot) <= sq).all()
        and np.allclose(dose**2, sq[:, None], rtol=1e-10, atol=0),
        "source control",
    )


def reflection(jobs, i, frame):
    idx = i * 3 + p.FRAMES.index(frame)
    selected = []
    for j, job in enumerate(jobs):
        words = p.layout(j)[idx]["words"]
        selected.extend(
            v
            for w, v in zip(words[:48], job[idx]["reflection"][:48], strict=True)
            if w[-1] == "J"
        )
    check(len(selected) == p.N, "novel J count")
    sq, dot = np.array(selected).sum(0)
    check(sq > 0, "source energy")
    return float(dot / sq)


def main(root=p.ROOT):
    hashes, weights, jobs = load(root)
    groups = {}
    for i, label in enumerate(p.PANELS):
        cells = {}
        for frame in p.FRAMES:
            cell = f.cell(jobs, i, frame, study=p, n=p.N)
            rec = cell[0]
            rec["source_cosine"] = reflection(jobs, i, frame)
            rec["source_valid"] = abs(rec["source_cosine"]) <= 0.2
            cells[frame] = cell
        groups[label] = {}
        for frame, cell in cells.items():
            rec = cell[0].copy()
            if frame != "first":
                test = f.analyze(cell, cells["first"], strata=3)
                for k, v in test["verdict"].items():
                    test["verdict"][k] = (
                        v
                        and rec["source_valid"]
                        and (
                            not k.startswith("cue_")
                            or cells["first"][0]["source_valid"]
                        )
                    )
                rec.update(test)
            groups[label][frame] = rec
    verdicts = [v[frame]["verdict"] for v in groups.values() for frame in p.FRAMES[:2]]
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "weights": weights,
        "groups": groups,
        "replicated": {k: all(v[k] for v in verdicts) for k in verdicts[0]},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
