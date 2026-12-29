"""Preregistered same-question tests. All denominators and ties survive the audit."""

import json

import numpy as np

from experiments.cale import lab_plan, match_report
from experiments.cale import span_data as data
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check


def tests(terms):
    names = list(terms)
    a = np.stack(list(terms.values()), axis=-1)
    check(a.shape == (384, len(names)) and np.isfinite(a).all(), "unpaired contrast")
    units = a.reshape(96, 4, -1).mean(1)
    panels = units.reshape(4, 24, -1).mean(1)
    lower = match_report.lower(units)
    means = units.mean(0)
    return {
        key: {
            "mean": round(float(means[i]), 10),
            "panels": panels[:, i].round(10).tolist(),
            "lower": round(float(lower[i]), 10),
            "pass": bool(min(lower[i], panels[:, i].min()) > 1e-12),
        }
        for i, key in enumerate(names)
    }


def primary(scores):
    check(set(scores) == {"base", *p.ARMS}, "incomplete design")
    responses = {
        k: data.d.strength(z, np.ones(len(z), dtype=int)) for k, z in scores.items()
    }
    gaps = {k: z[:, 1] - z[:, 0] for k, z in scores.items()}
    contrast = {}
    for metric in ("margin", "choice"):
        y = {k: s[metric] for k, s in responses.items()}
        for cut, other in (("j", "r"), ("r", "j")):
            key = "l" + cut
            prefix = cut + "."
            for against in ("l", cut, prefix + "n0", prefix + "n1"):
                contrast[prefix + "edit." + metric + "." + against] = (
                    y[key] - y[against]
                )
            contrast[prefix + "site." + metric + ".positive"] = y[key]
            for against in ("ld", "lo", "l" + other):
                contrast[prefix + "site." + metric + "." + against] = (
                    y[key] - y[against]
                )
            block = prefix + "block"
            keep = prefix + "keep"
            contrast[prefix + "path." + metric + ".keep"] = y[keep]
            contrast[prefix + "path." + metric + ".block"] = data.d.strength(
                scores[block], np.zeros(len(y[key]), dtype=int)
            )[metric]

            def distance(k, target, values=y, metric=metric):
                if metric == "margin":
                    return np.abs(values[k] - values[target])
                return (responses[k]["win"] != responses[target]["win"]).astype(float)

            for against in ("l", block, prefix + "keep0", prefix + "keep1"):
                contrast[prefix + "path.keep." + metric + "." + against] = distance(
                    against, key
                ) - distance(keep, key)
            for against in (key, prefix + "near", prefix + "block0", prefix + "block1"):
                contrast[prefix + "path.block." + metric + "." + against] = distance(
                    against, "l"
                ) - distance(block, "l")
        contrast["joint." + metric + ".positive"] = y["ljr"]
        for against in ("lj", "lr"):
            contrast["joint." + metric + "." + against] = y["ljr"] - y[against]
        contrast["bracket." + metric] = y["lb"] - y["ls"]
        contrast["space." + metric] = y["ls"] - y["lb"]
    for cut in p.CUTS:
        contrast[cut + ".site.interaction"] = (
            gaps["l" + cut] - gaps["l"] - gaps[cut] + gaps["base"]
        )
    contrast["joint.interaction"] = gaps["ljr"] - gaps["lr"] - gaps["lj"] + gaps["l"]
    audit = tests(contrast)
    groups = {}
    for cut in p.CUTS:
        groups[cut + "_site"] = (cut + ".edit.", cut + ".site.")
        groups[cut + "_path"] = (cut + ".edit.", cut + ".path.")
    for name in ("joint", "bracket", "space"):
        groups[name] = (name + ".",)
    verdict = {}
    for key, starts in groups.items():
        chosen = [k for k in audit if k.startswith(starts)]
        check(bool(chosen), "missing gate")
        failed = [k for k in chosen if not audit[k]["pass"]]
        verdict[key] = {"pass": not failed, "tested": len(chosen), "failed": failed}
    return audit, verdict


def describe(z, rows):
    base = np.array([r["prompt_gold"] for r in rows])
    peer = base[np.arange(len(rows)) ^ 1]
    out = {}
    for slot in range(4):
        for direction in (0, 1):
            ix = np.array(
                [
                    i
                    for i, r in enumerate(rows)
                    if r["slot"] == slot and (r["mask"] & 1) == direction
                ]
            )
            check(
                len(ix) == 384 and np.all(np.bincount(ix // 32) == 4),
                "unbalanced slots",
            )
            a, b = base[ix], peer[ix]
            name = str(slot + 1) + ("-BA" if direction else "-AB")
            order = np.arange(len(ix))
            win = {}
            summary = {}
            for k, scores in z.items():
                data0 = scores[ix]
                v = data.d.strength(data0, b)
                w = win[k] = v["win"]
                summary[k] = {
                    "counts": np.bincount(w, minlength=5).tolist(),
                    "original": int((w == a).sum()),
                    "peer": int((w == b).sum()),
                    "peer_margin": round(float(v["margin"].mean()), 8),
                    "peer_minus_original": round(
                        float((data0[order, b] - data0[order, a]).mean()), 8
                    ),
                }
            chains = {}
            for cut in p.CUTS:
                change = (win["l"] == a) & (win["l" + cut] == b)
                block = win[cut + ".block"] == a
                keep = win[cut + ".keep"] == b
                chains[cut] = {
                    "changed": int(change.sum()),
                    "block": int((change & block).sum()),
                    "keep": int((change & keep).sum()),
                    "both": int((change & block & keep).sum()),
                }
            out[name] = {"n": len(ix), "scores": summary, "chains": chains}
    return out


def cohort(group, root=p.ROOT):
    source = [data.half(root, seed) for seed in p.COHORTS[group]]
    all_rows = [r for rows, _, _ in source for r in rows]
    raw = np.concatenate([a for _, a, _ in source], axis=1)
    lookup = dict(zip(p.KEYS, raw, strict=True))
    out = {"files": [part for _, _, info in source for part in info]}
    ix = p.predictions(all_rows)["first_ab"]
    check(
        len(ix) == 384
        and all(
            all_rows[i]["prompt_gold"] == 0 and all_rows[i ^ 1]["prompt_gold"] == 1
            for i in ix
        ),
        "wrong primary",
    )
    for label, suffix in (("live", ""), ("fixed", ".fixed")):
        z = {"base": raw[0]} | {arm: lookup[arm + suffix] for arm in p.ARMS}
        audit, verdict = primary({k: v[ix] for k, v in z.items()})
        out[label] = {
            "contrasts": audit,
            "verdict": verdict,
            "panels": describe(z, all_rows),
        }
    return out


def report(root=p.ROOT):
    gates = data.gate(root)
    check(p.unique() == 8976, "list reuse")
    studies = {k: cohort(k, root) for k in p.COHORTS}
    views = [v[m] for v in studies.values() for m in ("live", "fixed")]
    verdict = {
        k: all(v["verdict"][k]["pass"] for v in views) for k in views[0]["verdict"]
    }
    check(
        len(views) * len(views[0]["contrasts"]) + 2 * 2 * 32 <= 1024, "testing budget"
    )
    return {
        "preregistration": lab_plan.digest(p.RULES),
        "baseline": lab_plan.digest(gates),
        "replicated": verdict,
        "studies": studies,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
