"""Score independent stream-restricted predictions and complementary rescues."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_filament_fit as fit
from experiments.cale import pivot_ribbon as p
from experiments.cale import pivot_strand_report as s
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def validate(row, i):
    check(
        set(row) == {"energy", "scores", "turns", "digest"}
        and row["digest"] == p.CALIBRATION
        and set(row["energy"]) == {"total", *p.DIRECTIONS},
        "projection source",
    )
    s.coverage(row, p)
    e = {
        k: s.r.base.r.numbers(v, (64,), nonnegative=True)
        for k, v in row["energy"].items()
    }
    check(
        all(
            np.array_equal(v[::2], v[1::2]) and np.all(v <= e["total"] + 1e-7)
            for v in e.values()
        )
        and np.allclose(e["core"] + e["side"], e["both"], atol=1e-7, rtol=0)
        and (e["axis"] <= e["both"] + 1e-7).all(),
        "nested projections",
    )
    for k in p.DIRECTIONS:
        a = np.array(row["turns"][k])[:, 0, 0]
        b = np.array(row["turns"][k + "_back"])[:, 0, 0]
        check(
            np.array_equal(a.reshape(-1, 2)[:, ::-1].flatten(), b),
            "reciprocal distances",
        )


def load(root, plan, key, n, validator):
    jobs, hashes, fold = s.r.base.load(
        root, plan, key, n, "lattice", validator, source_id=406
    )
    tokens = []
    for j in range(3):
        doc = preflight.read(root / f"pivot-{n}/{key}-{j}.json")
        tokens.append(doc["tokens"])
    return jobs, {"hashes": hashes, "fold": fold, "tokens": tokens}


def shared(root, meta, jobs, plan, key, n, arms):
    report = root / f"pivot-{key}.json"
    prior = preflight.read(report)
    check(
        prior["spec"] == plan.spec()
        and prior["tokens"] == meta["tokens"]
        and prior["fold"] == meta["fold"],
        "same sample",
    )
    meta["hashes"][report.name] = hashlib.sha256(report.read_bytes()).hexdigest()
    for j in range(3):
        name = f"pivot-{n}/{key}-{j}.json"
        record = s.r.base.r.screen.raw.read(root / name, meta["hashes"])
        check(
            meta["hashes"][name] == prior["hashes"][name]
            and record["tokens"] == meta["tokens"][j],
            "same input",
        )
        for a, b in zip(jobs[j], record["rows"], strict=True):
            check(all(a["scores"][k] == b["scores"][k] for k in arms), "common scores")
    return prior


def comparisons(last, j, cell):
    def t(k):
        return last[k]["T"][:, j]

    rec = {
        a + "." + b: s.sign(t(a), t(b), p.FAMILY)
        for a, b in (
            ("core", "side"),
            ("core", "axis"),
            ("axis", "core"),
            ("both", "core"),
            ("core", "both"),
        )
    }
    cell["comparison"] = rec
    cell["localized"] = cell["verdict"]["core"]["pass"] and rec["core.side"]["pass"]


def main(root=p.ROOT):
    check(
        fit.fit(root) == fit.read(root) and fit.read(root)["digest"] == p.CALIBRATION,
        "frozen calibration",
    )
    jobs, meta = load(root, p, "ribbon", 418, validate)
    out = s.analyze(jobs, p)
    meta["hashes"]["pivot-filament-calibration.json"] = hashlib.sha256(
        (root / "pivot-filament-calibration.json").read_bytes()
    ).hexdigest()
    for i in range(24):
        e = {
            k: sum(sum(job[i]["energy"][k]) for job in jobs)
            for k in ("total", *p.DIRECTIONS)
        }
        panel = p.PANELS[i // 8]
        name = ".".join((panel, *p.FRAMES[i % 8]))
        out["frames"][name]["fraction"] = {k: e[k] / e["total"] for k in p.DIRECTIONS}
        if i % 2:
            _, last = s.collect(jobs, i, p)
            for j, ch in enumerate(panel):
                comparisons(last, j, out["cells"][name[:-4] + ch])
                out["count"] += 5
    check(out["count"] == 6288 <= p.FAMILY, "418 tests")
    return {**out, **meta}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
