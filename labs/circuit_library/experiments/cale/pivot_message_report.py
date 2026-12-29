"""Report interventions on an archived direction with per-list amplitude checks."""

import json
import re

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_message as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def geometry(raw):
    measured = np.asarray([z["alignment"] for z in raw], float)
    a = np.asarray([z["controls"] for z in raw], float)
    check(
        a.shape == (96, 3, 2, 2, 3)
        and measured.shape == (96, 2, 3)
        and np.isfinite(a).all()
        and np.isfinite(measured).all(),
        "geometry",
    )
    check(
        (measured[..., 0] >= 0).all()
        and (np.abs(measured[..., 1]) <= 1 + 1e-8).all()
        and (a[..., :2] >= 0).all()
        and np.array_equal(a[:, :, :, 0, 0], a[:, :, :, 1, 0]),
        "measurement",
    )
    out = []
    for t in range(2):
        length, cos, scale = measured[:, t].T
        rows = {
            "median_norm": float(np.median(length)),
            "median_signed_cosine": float(np.median(cos)),
            "mean_square_cosine": float(np.mean(cos**2)),
            "positive": int((cos > 0).sum()),
            "median_coefficient": float(np.median(scale)),
            "zero": int((length == 0).sum()),
        }
        for j, name in enumerate(("fixed", "one", "two")):
            norm, r, c = np.moveaxis(a[:, j, t], -1, 0)
            bad = (norm <= 0) | (np.abs(r - 1) > 0.03) | (np.abs(c) >= 0.03)
            rows[name] = {
                "range": [float(r.min()), float(r.max())],
                "max_cos": float(np.abs(c).max()),
                "failed": np.flatnonzero(bad.any(1)).tolist(),
                "pass": bool(not bad.any()),
            }
        out.append(rows)
    return out


def load(root):
    scores = [None] * 384
    checks = [None] * 384
    hashes = {}
    axes = []
    for j in range(3):
        z = rr.r.read(root / "pivot-280" / f"message-{j}.json", hashes)
        check(
            all(z[k] == v for k, v in p.metadata(j).items())
            and (z["hooks"], z["recovery"]) == (1, 16)
            and len(z["angles"]) == len(z["scores"]) == 128,
            "identity",
        )
        axes.append(z["artifact"])
        scores[j::3] = z["scores"]
        checks[j::3] = z["angles"]
    verify(axes)
    data = {}
    for i, (g, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
        data[g] = {}
        for j, l in enumerate(p.timing.PROMPTS):
            start = (2 * i + j) * 96
            panel = slice(start, start + 96)
            data[g][l] = (
                rr.decode(words, scores[panel], p.ARMS, p.REPLAYS),
                geometry(checks[panel]),
            )
    return data, hashes, axes[0]


def verify(axes):
    a = axes[0]
    check(
        len(axes) == 3
        and all(z == a for z in axes)
        and set(a) == {"sha256", "norm", "bytes"}
        and re.fullmatch("[0-9a-f]{64}", a["sha256"])
        and np.isfinite(a["norm"])
        and a["norm"] > 0
        and 7168 < a["bytes"] < 7500,
        "axis identity",
    )


def joint(d, t):
    native = d["clean"]["native"][:, t].astype(bool)

    def hit(k):
        return d[k]["other"][:, t].astype(bool)

    eligible = native & ~hit("post19")
    live = eligible & hit("live")
    parallel = live & hit("parallel") & ~hit("residual")
    fixed = eligible & hit("fixed") & ~hit("reverse") & ~hit("plus") & ~hit("minus")
    c1 = (
        native
        & hit("clean.one")
        & ~hit("clean.rev1")
        & ~hit("clean.plus1")
        & ~hit("clean.minus1")
    )
    c2 = (
        native
        & hit("clean.two")
        & ~hit("clean.rev2")
        & ~hit("clean.plus2")
        & ~hit("clean.minus2")
    )

    def score(b):
        return int(b.sum())

    return {
        "native_and_early_miss": score(eligible),
        "live_switch": score(live),
        "parallel_without_residual": score(parallel),
        "fixed_without_controls": score(fixed),
        "both": score(parallel & fixed),
        "clean_one_only_against_controls": score(c1),
        "clean_two_only_against_controls": score(c2),
        "all": score(c1 & c2 & parallel & fixed),
    }


def verdict(gates, tests, geometry):
    check(len(tests) == 128, "family")
    out = {}
    for l in p.timing.PROMPTS:
        for t in range(2):

            def ok(*items, l=l, t=t):
                return all(
                    tests[f"{l}.{item}.{t}.{m}"]["pass"]
                    for item in items
                    for m in p.timing.METRICS
                )

            native = gates[l]["pass"]
            anchor = native and ok("anchor.abs", "anchor.control", "anchor.late")
            live = anchor and ok("live")
            a = geometry[l][t]
            fixed = live and a["fixed"]["pass"] and ok("fixed.direction")
            d = {
                "anchor": anchor,
                "live": live,
                "remove": live and ok("remove"),
                "parallel": live and ok("parallel"),
                "split": live and ok("parallel", "remove"),
                "fixed": fixed,
            }
            for tag in ("abs", "order", "half", "mean", "last"):
                d["fixed." + tag] = fixed and ok("fixed." + tag)
            for key in ("one", "two"):
                name = "clean." + key
                d[name] = native and a[key]["pass"] and ok(name + ".control")
                d[name + ".abs"] = d[name] and ok(name + ".abs")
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
    data, hashes, axis = load(root)
    groups = {g: grade(x) for g, x in data.items()}
    both = {
        k: all(d["verdict"][k] for d in groups.values())
        for k in groups[p.GROUPS[0]]["verdict"]
    }
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "artifact": axis,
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
