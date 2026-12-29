"""Report reversible weight dependence separately from localized message effects."""

import json

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_block as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def load(root):
    scores = [None] * 384
    angles = [None] * 384
    hashes = {}
    for job in range(3):
        z = rr.r.read(root / "pivot-276" / f"block-{job}.json", hashes)
        check(
            all(z[k] == v for k, v in p.metadata(job).items())
            and (z["hooks"], z["recovery"]) == (1, 16)
            and len(z["scores"]) == len(z["angles"]) == 128,
            "block identity",
        )
        scores[job::3] = z["scores"]
        angles[job::3] = z["angles"]
    data = {}
    for i, (key, words) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
        data[key] = {}
        for j, label in enumerate(p.timing.PROMPTS):
            start = (i * 2 + j) * 96
            panel = slice(start, start + 96)
            data[key][label] = (
                rr.decode(words, scores[panel], p.ARMS, p.REPLAYS),
                geometry(angles[panel]),
            )
    return data, hashes


def geometry(raw):
    a = np.asarray(raw, float)
    check(a.shape == (96, 2, 2, 2, 3) and np.isfinite(a).all(), "geometry")
    check(
        np.array_equal(a[:, :, :, 0, 0], a[:, :, :, 1, 0]) and (a[..., :2] >= 0).all(),
        "paired perturbation",
    )
    summary = {}
    for j, mode in enumerate(("add", "cut")):
        for t in range(2):
            z = a[:, j, t]
            norms = z[:, :, 0]
            ratios = z[:, :, 1]
            cos = np.abs(z[:, :, 2])
            failed = (norms <= 0) | (np.abs(ratios - 1) > 0.03) | (cos >= 0.03)
            summary[f"{mode}.{t}"] = {
                "min_norm": float(norms.min()),
                "max_norm": float(norms.max()),
                "ratios": [float(ratios.min()), float(ratios.max())],
                "max_absolute_cosine": float(cos.max()),
                "zero": int((norms[:, 0] == 0).sum()),
                "failed_rows": np.flatnonzero(failed.any(1)).tolist(),
                "pass": bool(not failed.any()),
            }
    return summary


def verdict(gates, tests, geometry):
    check(len(tests) == 128, "family")
    out = {}
    for key in p.timing.PROMPTS:
        for t in (0, 1):

            def passed(*names, key=key, t=t):
                return all(
                    tests[f"{key}.{n}.{t}.{m}"]["pass"]
                    for n in names
                    for m in p.timing.METRICS
                )

            base = gates[key]["pass"] and passed(
                "base.abs", "base.controls", "base.later"
            )
            claims = {"base": base, "absolute": base and passed("add.abs")}
            for mode in ("add", "cut"):
                claims[mode + "_effect"] = base and passed(mode + ".effect")
                claims[mode] = (
                    claims[mode + "_effect"]
                    and geometry[key][f"{mode}.{t}"]["pass"]
                    and passed(mode + ".angle")
                )
            claims["message"] = claims["add"] and claims["cut"]
            for background in ("native", "early", "active"):
                claims[background] = base and passed(
                    background + ".drop", background + ".control"
                )
            claims["specific"] = claims["active"] and passed(
                "active.specific", "active.angle"
            )
            out.update({f"{key}.{name}.{t}": v for name, v in claims.items()})
    return out


def grade(panel):
    x = {label: v[0] for label, v in panel.items()}
    metrics = {label: v[1] for label, v in panel.items()}
    gates = {
        label: rr.g.grade_pair({m: v[:, None, :] for m, v in a["clean"].items()}, 0)
        for label, a in x.items()
    }
    tests = trio_stats.evaluate(p.terms(x))
    return {
        "gate": gates,
        "angles": metrics,
        "tests": tests,
        "verdict": verdict(gates, tests, metrics),
        "scores": {label: rr.summarize(d) for label, d in x.items()},
        "transitions": {label: transitions(d) for label, d in x.items()},
    }


def transitions(d):
    out = {}
    for k in p.BACKGROUND:
        metric = "native" if k == "clean" else "other"
        before = d[k][metric]
        for tag in p.WEIGHTS:
            hit = d[k + "." + tag][metric]
            out[k + "." + tag] = {
                "lost": (before * (1 - hit)).sum(0).tolist(),
                "gained": ((1 - before) * hit).sum(0).tolist(),
                "held": (before * hit).sum(0).tolist(),
            }
    return out


def main(root=p.ROOT):
    data, hashes = load(root)
    groups = {g: grade(x) for g, x in data.items()}
    both = {
        k: all(g["verdict"][k] for g in groups.values())
        for k in groups["276"]["verdict"]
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
