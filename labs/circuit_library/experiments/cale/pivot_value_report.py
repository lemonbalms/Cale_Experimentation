"""Analyze late projected V at the final step without filtering native misses."""

import json
from functools import partial

import numpy as np

from experiments.cale import pivot_route_report as previous
from experiments.cale import pivot_value as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

base = previous.base
METRICS = p.p.timing.METRICS
SOURCE = ("anchor", "control", "second", "specific")


def audit(raw, spec):
    result = previous.audit(raw, spec)
    sizes = [
        n
        for n in (63, 64)
        if all(row.get("index") == [[35, n, 4], [39, n, 4]] for row in raw)
    ]
    check(len(sizes) == 1, "index coverage")
    for row in raw:
        for layer, a, b, c, d in row["reads"]:
            if layer in (35, 39):
                check(a == b and c == d, "indexed cut mismatch")
    for rec in result:
        rec["indexed_keys"] = sizes[0]
        rec["cuts"] = dict(zip(p.REPAIRS, rec["cuts"].values(), strict=True))
    return result


def comparisons():
    for e in "01":
        for tag, up, low in (
            ("joint", "111", "000"),
            ("indexed.add", "100", "000"),
            ("indexed.drop", "111", "011"),
            ("linear.add", "011", "000"),
            ("linear.drop", "111", "100"),
            ("linear.over", "011", "100"),
        ):
            yield f"{tag}.{e}", e + up, e + low
        for i in "01":
            prefix = e + i
            for branch, solo, other in (("history", "10", "01"), ("final", "01", "10")):
                for name, up, low in (
                    ("add", solo, "00"),
                    ("drop", "11", other),
                    ("over", solo, other),
                ):
                    yield f"{branch}.{name}.{prefix}", prefix + up, prefix + low


def terms(data):
    tests = {k: v for k, v in p.p.terms(data).items() if k.split(".")[1] in SOURCE}
    for l, x in data.items():
        for t in range(2):
            for m, k in METRICS.items():
                for name, up, low in comparisons():
                    tests[f"{l}.{name}.{t}.{m}"] = (x[up][k][:, t] - x[low][k][:, t], 0)
    check(len(tests) * 2 == p.FAMILY, "value comparison count")
    return tests


def verdict(gates, tests, checks):
    out = {}
    for l in "AB":
        for t in range(2):

            def ok(*names, l=l, t=t):
                return all(
                    tests[f"{l}.{tag}.{t}.{metric}"]["pass"]
                    for tag in names
                    for metric in METRICS
                )

            d = {"source": gates[l]["pass"] and checks[l][t]["pass"] and ok(*SOURCE)}
            for e in "01":
                d[f"joint.{e}"] = d["source"] and ok(f"joint.{e}")
                for k in ("indexed", "linear"):
                    d[f"{k}.{e}"] = d[f"joint.{e}"] and ok(
                        f"{k}.add.{e}", f"{k}.drop.{e}"
                    )
                d[f"linear.over.{e}"] = d[f"linear.{e}"] and ok(f"linear.over.{e}")
                for i in "01":
                    s = e + i
                    for k in ("history", "final"):
                        d[f"{k}.{s}"] = d[f"linear.{e}"] and ok(
                            f"{k}.add.{s}", f"{k}.drop.{s}"
                        )
                        d[f"{k}.over.{s}"] = d[f"{k}.{s}"] and ok(f"{k}.over.{s}")
            for k in (
                "joint",
                "indexed",
                "linear",
                "linear.over",
                "history",
                "final",
                "history.over",
                "final.over",
            ):
                size = 2 if k.split(".")[0] in ("indexed", "linear", "joint") else 4
                d[k] = all(d[f"{k}.{j:0{size // 2}b}"] for j in range(size))
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def matching(x, t):
    w = {key: row["other"][:, t].astype(bool) for key, row in x.items()}
    controlled = x["clean"]["native"][:, t].astype(bool) & w["1111"]
    for k in ("first", "prev", "next", "plus", "minus"):
        controlled &= ~w[k]
    exact = {"controlled": controlled}
    for j, tag in enumerate(("background", "indexed", "history", "final")):
        # Require the complete truth table, not just the extreme cells.
        same = controlled.copy()
        for cell in p.p.CELLS:
            same &= w[cell] == bool(int(cell[j]))
        exact[tag] = same
    return {k: np.flatnonzero(z).tolist() for k, z in exact.items()}


def grade(x, checks):
    gates = {l: base.gate(r["clean"]) for l, r in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "audit": checks,
        "tests": tests,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(row) for l, row in x.items()},
        "joint": {l: [matching(row, t) for t in range(2)] for l, row in x.items()},
    }


def main(root=p.p.ROOT):
    study = p.Study()
    result = base.assemble(root, study, study.key, partial(audit, spec=study), grade)
    for i, group in enumerate(p.GROUPS):
        for j, l in enumerate(study.timing.PROMPTS):
            actual = [r["indexed_keys"] for r in result["cohorts"][group]["audit"][l]]
            check(
                actual == study.inputs()["meta"][2 * i + j]["length"], "prompt length"
            )
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
