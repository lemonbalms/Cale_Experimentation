"""Score shared choice changes, diminishing gains, and site-specific rescue separately."""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_branch as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def geometry(raw):
    a = np.asarray(raw, float)
    check(
        a.shape == (96, 2, 3, 3) and np.isfinite(a).all() and (a[..., :2] >= 0).all(),
        "geometry",
    )
    check(
        (a[..., 0] == a[..., :1, 0]).all() and (a[:, :, 2, 2] == 0).all(),
        "displacement",
    )
    out = []
    for side in range(2):
        norms, ratios, cos = np.moveaxis(a[:, side], -1, 0)
        fail = (norms <= 0) | (np.abs(ratios - 1) > 0.03) | (np.abs(cos) >= 0.03)
        out.append(
            {
                "range": [float(ratios.min()), float(ratios.max())],
                "min_norm": float(norms.min()),
                "max_cos": float(np.abs(cos).max()),
                "failed": np.flatnonzero(fail.any(1)).tolist(),
                "pass": bool(not fail.any()),
            }
        )
    return out


def load(root):
    scores = [None] * 384
    checks = [None] * 384
    hashes = {}
    for j in range(3):
        x = rr.r.read(root / "pivot-278" / f"branch-{j}.json", hashes)
        check(
            all(x[k] == v for k, v in p.metadata(j).items())
            and (x["hooks"], x["recovery"]) == (8, 16)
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
    result = {}
    hit = x["clean"]["native"][:, t].astype(bool)
    all_either = hit.copy()

    def y(tag):
        return x[tag]["other"][:, t]

    for op in p.OPS:
        names = p.cells(op)
        rows = np.stack(list(map(y, names)), 1)
        patterns = ["".join(map(str, v)) for v in rows.tolist()]
        take = np.array([k == "0111" for k in patterns])
        result[op] = {
            "order": list(names),
            "histogram": dict(sorted(Counter(patterns).items())),
            "native_and_either": int((hit & take).sum()),
        }
        all_either &= take
    result["native_and_both_backgrounds"] = int(all_either.sum())
    effect = (
        hit
        & (y("post19") == 0)
        & (y("add.h") == 1)
        & (y("zero") == 0)
        & (y("tail") == 1)
    )
    result["native_switch_loss_repair"] = int(effect.sum())
    for key in ("blank2", "blank11"):
        effect &= y(key) == 1
    for key in ("native", "elsewhere", "move", "plus", "minus"):
        effect &= y(key) == 0
    result["also_all_controls"] = int(effect.sum())
    result["both_with_all_controls"] = int((all_either & effect).sum())
    result["original_reached"] = int((hit & (y("add.h") == 1)).sum())
    result["absolute_counts"] = {k: int(y(k).sum()) for k in p.ARMS}
    return result


def verdict(gates, tests, angles):
    check(len(tests) == 128, "family")
    results = {}
    for l in p.timing.PROMPTS:
        for t in range(2):

            def ok(*names, l=l, t=t):
                return all(
                    tests[f"{l}.{name}.{t}.{m}"]["pass"]
                    for name in names
                    for m in p.timing.METRICS
                )

            base = gates[l]["pass"] and ok("base.abs", "base.control", "base.later")
            pair = base and ok("pair.add", "pair.cut")
            d = {"base": base, "pair": pair}
            for label in ("h", "rest"):
                d["add." + label] = base and ok("add." + label)
                d["cut." + label] = base and ok("cut." + label + "_only")
            d["individual"] = pair and all(
                d[f"{s}.{k}"] for s in p.OPS for k in ("h", "rest")
            )
            d["shared"] = d["individual"] and ok("add.both", "cut.both")
            d["diminishing"] = d["shared"] and ok("add.overlap", "cut.overlap")
            d["weight"] = d["add.h"] and ok("weight")
            d["spatial"] = d["weight"] and ok("rescue")
            d["selective"] = d["spatial"] and angles[l][t]["pass"] and ok("geometry")
            results.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return results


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
