"""Evaluate site, column and interaction claims on the two reserved panels."""

import json

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_relay_report as rr
from experiments.cale import pivot_sites as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_branch_report import geometry


def load(root):
    scores = [None] * 384
    checks = [None] * 384
    hashes = {}
    for j in range(3):
        x = rr.r.read(root / "pivot-282" / f"sites-{j}.json", hashes)
        check(
            all(x[k] == v for k, v in p.metadata(j).items())
            and (x["hooks"], x["recovery"]) == (1, 16)
            and len(x["scores"]) == len(x["angles"]) == 128,
            "shard",
        )
        scores[j::3] = x["scores"]
        checks[j::3] = x["angles"]
    return unpack(scores, checks), hashes


def unpack(scores, checks):
    out = {}
    for i, (tag, w) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
        out[tag] = {}
        for j, l in enumerate(p.timing.PROMPTS):
            start = 96 * (i * 2 + j)
            rows = slice(start, start + 96)
            out[tag][l] = (
                rr.decode(w, scores[rows], p.ARMS, p.REPLAYS),
                geometry(checks[rows]),
            )
    return out


def joint(x, t):
    def y(tag):
        return x[tag]["other"][:, t].astype(bool)

    def count(row):
        return int(row.sum())

    eligible = x["clean"]["native"][:, t].astype(bool) & ~y("post19") & y("live")
    line = eligible & y("lines") & ~y("others")
    controlled = line & ~y("move") & ~y("plus") & ~y("minus")
    column = eligible & y("column") & ~y("remainder")
    cross = eligible & y("cross") & ~y("except")
    restored = (
        eligible & ~y("zero") & y("near") & y("next") & y("line.repair") & ~y("outside")
    )
    return {
        "native_and_live_switch": count(eligible),
        "lines": count(line),
        "lines_controlled": count(controlled),
        "column": count(column),
        "cross": count(cross),
        "selective_repair": count(restored),
        "combined": count(controlled & column & cross & restored),
        "counts": {q: count(y(q)) for q in p.ARMS},
    }


def verdict(gates, tests, angles):
    check(len(tests) == 128, "family")
    out = {}
    for l in p.timing.PROMPTS:
        for t in range(2):

            def ok(*names, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{m}"]["pass"]
                    for name in names
                    for m in p.timing.METRICS
                )

            base = gates[l]["pass"] and ok(
                "anchor.abs", "anchor.control", "anchor.late", "live"
            )
            d = {"base": base}
            for tag in ("lines", "column", "cross"):
                d[tag + ".gain"] = base and ok(tag + ".gain")
                d[tag + ".loss"] = base and ok(tag + ".loss")
                d[tag] = d[tag + ".gain"] and d[tag + ".loss"]
            d["lines"] = d["lines"] and angles[l][t]["pass"] and ok("lines.control")
            for tag in ("weight", "rank", "transfer"):
                d[tag] = base and ok(tag)
            d["repair"] = d["weight"] and ok("repair")
            d["specific"] = d["repair"] and ok("specific")
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def grade(panel):
    x = {l: v[0] for l, v in panel.items()}
    a = {l: v[1] for l, v in panel.items()}
    g = {
        l: rr.g.grade_pair({k: v[:, None, :] for k, v in d["clean"].items()}, 0)
        for l, d in x.items()
    }
    tests = trio_stats.evaluate(p.terms(x))
    return {
        "gate": g,
        "angles": a,
        "tests": tests,
        "verdict": verdict(g, tests, a),
        "scores": {l: rr.summarize(d) for l, d in x.items()},
        "joint": {l: [joint(d, t) for t in range(2)] for l, d in x.items()},
    }


def main(root=p.ROOT):
    data, hashes = load(root)
    groups = {g: grade(x) for g, x in data.items()}
    both = {
        k: all(d["verdict"][k] for d in groups.values())
        for k in groups[p.GROUPS[0]]["verdict"]
    }
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "cohorts": groups,
        "replicated": both,
        "across_templates": {
            k[2:]: v and both["B" + k[1:]]
            for k, v in both.items()
            if k.startswith("A.")
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
