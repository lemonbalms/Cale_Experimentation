"""Check all native alternatives. Keep the designated rule for every format."""

import itertools
import json

import numpy as np

from experiments.cale import pivot_order as p
from experiments.cale import pivot_pair_report as pair
from experiments.cale import pivot_report as raw
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check


def read(root):
    hashes = {}
    data = {g: {label: [None] * 96 for label in p.CONDITIONS} for g in p.GROUPS}
    for j in range(3):
        obj = raw.read(root / f"pivot-318/order-{j}.json", hashes)
        check(
            {k: v for k, v in obj.items() if k != "scores"} == p.metadata(j),
            "changed job",
        )
        blocks = iter(obj["scores"])
        for groups in data.values():
            for label in groups:
                batch = next(blocks, None)
                check(
                    batch
                    and set(batch) == {"values", "top", "letters"}
                    and all(len(v) == 64 for v in batch.values()),
                    "bad batch",
                )
                groups[label][j::3] = [
                    {k: v[i : i + 2] for k, v in batch.items()} for i in range(0, 64, 2)
                ]
        check(not list(blocks), "extra batches")
    return hashes, data


def decode(words, records):
    # Use the same strict full-vocabulary scoring and consistency checks as prior studies.
    rows = [{k: v * 4 for k, v in r.items()} for r in records]
    x = raw.array(words, rows)
    alpha = raw.array(["".join(sorted(w)) for w in words], rows)
    metrics = {
        "position": {k: v[:, 0] for k, v in x.items()},
        "alpha": {k: v[:, 0] for k, v in alpha.items()},
    }
    for label in "axz":
        token = ord(label.upper()) - 33
        strings = [r["letters"] for r in records]
        values = np.asarray([r["values"] for r in records])
        hit = np.asarray([r["top"] for r in records])[:, :, 0] == token
        gap = np.asarray(strings)[:, :, token - 32] - np.where(
            hit, values[:, :, 1], values[:, :, 0]
        )
        metrics[label] = {"native": (gap > 0).astype(int), "gap": gap}
    return metrics


def terms(x):
    tests = {}
    for t in (0, 1):
        for metric, field in (("wins", "native"), ("margin", "gap")):

            def test(name, a, b, u, v, t=t, field=field, metric=metric):
                tests[f"{name}.{t}.{metric}"] = (
                    x[a][u][field][:, t] - x[b][v][field][:, t],
                    0,
                )

            for k, key, alt, other in [
                ("written", "position", "alpha", "alphabetic"),
                ("alphabetic", "alpha", "position", "written"),
            ]:
                test(k + ".over_ambiguous", k, "ambiguous", key, key)
                test(k + ".direct", k, other, key, key)
                test(k + ".preference", k, k, key, alt)
                test("ambiguous." + key, "ambiguous", "ambiguous", key, alt)
            for a in "axz":
                for b in ("a", "x", "z", "items"):
                    if a != b:
                        test(a + ".over_" + b, a, b, a, a)
    check(len(tests) == 68, "term budget")
    return tests


def grade(words, records):
    x = {k: decode(words, v) for k, v in records.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    gates = {
        k: pair.gate(v["alpha" if k == "alphabetic" else "position"])
        for k, v in x.items()
    }
    out = {}
    for t in (0, 1):

        def ok(*names, t=t):
            return all(
                tests[f"{name}.{t}.{metric}"]["pass"]
                for name in names
                for metric in ("wins", "margin")
            )

        out[f"rule.{t}"] = ok(
            "written.direct",
            "alphabetic.direct",
            "written.preference",
            "alphabetic.preference",
        )
        for a, b in itertools.combinations("axz", 2):
            out[f"tracking.{a}{b}.{t}"] = ok(a + ".over_" + b, b + ".over_" + a)
        for k in ("alpha", "position"):
            out[f"ambiguous.{k}.{t}"] = ok("ambiguous." + k)
    return {
        "scores": {k: pair.rr.summarize(v) for k, v in x.items()},
        "gate": gates,
        "tests": tests,
        "verdict": out,
    }


def main(root=p.ROOT):
    hashes, data = read(root)
    cohorts = {
        g: grade(words, data[g]) for g, words in zip(p.GROUPS, p.panels(), strict=True)
    }
    eligible = [
        k for k in p.CONDITIONS if all(c["gate"][k]["pass"] for c in cohorts.values())
    ]
    replicated = {
        k: all(c["verdict"][k] for c in cohorts.values())
        for k in cohorts["318"]["verdict"]
    }
    return {
        "hashes": hashes,
        "plan": p.frozen()["plan"],
        "cohorts": cohorts,
        "eligible": eligible,
        "replicated": replicated,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
