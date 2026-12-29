"""Reconstruct and cross-check native writes by layer and projection head."""

import numpy as np

from experiments.cale import causal_crosscue_report as grid
from experiments.cale import causal_originscan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "3ef0e22d74265b7aa467c00ce31676da5ccd9cef4e0acc5968a206a78eb58e69"
KINDS = ("attn", "moe", "head")


def load(out, module, frozen):
    raw = p.prior.basis.fit(out.parent / p.prior.fit.NAME)
    rules = module.contract()
    check(
        p.prior.basis.prior.digest(raw) == p.prior.DIGEST
        and lab_plan.digest(rules) == frozen
        and preflight.read(out / "rules.json") == rules,
        "conditions",
    )
    rows = module.rows()
    states = np.full((48, 2, 20, 4, 4, 2), np.nan)
    heads = {}
    norms = {}
    layouts = {}
    residual = np.full((48, 2, 20, 4), np.nan)
    for shard in p.weight.order.SHARDS:
        group = [r for r in rows if r["block"] % 3 == int(shard)]
        d = preflight.read(out / f"part-{shard}.json")
        check(
            d["used"] == [r["id"] for r in group]
            and d["rules"] == frozen
            and d["tokens"] == module.RULES["tokens"]
            and d["rows"] == lab_plan.digest(group)
            and len(d["layers"]) == 20,
            "source",
        )
        indices = [(r["block"], r["style"] // 2) for r in group[::8]]
        for i, entry in enumerate(d["layers"]):
            count = len(entry["norms"])
            width = entry["width"]
            check(
                entry["layer"] == i
                and len(entry["pairs"]) == len(indices) == 32
                and (width, count, entry["kind"])
                == (
                    (256, 16, "indexed_attention")
                    if i % 4 == 3
                    else (128, 32, "linear_attention")
                ),
                "head layout",
            )
            check(
                layouts.setdefault(i, entry["kind"]) == entry["kind"], "layer mismatch"
            )
            for h, n in enumerate(entry["norms"]):
                tag = (i, h)
                check(
                    n > 0 and np.isfinite(n) and norms.setdefault(tag, n) == n,
                    "weight norm",
                )
                if tag not in heads:
                    heads[tag] = np.full((48, 2, 4), np.nan)
            for (b, e), rec in zip(indices, entry["pairs"], strict=True):
                st = np.asarray(rec["states"])
                y = np.asarray(rec["heads"])
                check(
                    st.shape == (4, 4, 2) and y.shape == (4, count), "projection layout"
                )
                check(
                    np.allclose(
                        (st[2] - st[1]).sum(1) - y.sum(1),
                        rec["rounding"],
                        atol=1e-10,
                        rtol=0,
                    ),
                    "head sum",
                )
                states[b, e, i] = st
                residual[b, e, i] = rec["rounding"]
                for h in range(count):
                    heads[i, h][b, e] = y[:, h]
    check(
        np.isfinite(states).all()
        and np.isfinite(residual).all()
        and all(np.isfinite(u).all() for u in heads.values()),
        "incomplete",
    )
    check(
        np.allclose(states[:, :, :-1, 3], states[:, :, 1:, 0], atol=1e-10, rtol=0),
        "layer continuity",
    )
    delta = np.diff(states, axis=3)
    check(
        np.allclose(
            states[:, :, 0, 0] + delta.sum(axis=(2, 3)),
            states[:, :, -1, 3],
            atol=1e-10,
            rtol=0,
        ),
        "accounting",
    )
    check(
        (delta[:, :, [i for i in range(20) if i != 1], 0] == 0).all(), "unexpected PLE"
    )
    values = {
        k: {(i, -1): delta[:, :, i, j].sum(-1) for i in range(20)}
        for k, j in (("attn", 1), ("moe", 2))
    }
    values["head"] = heads
    summary = {
        "initial": states[:, :, 0, 0].mean((0, 1)).tolist(),
        "end": states[:, :, -1, 3].mean((0, 1)).tolist(),
        "writes": delta.mean((0, 1)).tolist(),
        "rounding_mean": residual.mean((0, 1)).tolist(),
        "rounding_max": float(abs(residual).max()),
        "layers": [layouts[i] for i in range(20)],
    }
    return values, norms, summary


def contrasts(u):
    return {"r1": u[:, :, 0], "specific": u[:, :, 0] - u[:, :, 1:].mean(2)}


def minimum(u):
    return min(float(x.reshape(2, 24, 2).mean(1).min()) for x in contrasts(u).values())


def select(values, norms):
    result = {}
    for group in KINDS:
        candidates = values[group]
        best = min(candidates, key=lambda t: (-minimum(candidates[t]), t))
        score = minimum(candidates[best])
        selected = {"location": list(best), "margin": score, "eligible": score > 0}
        if group == "head":
            pool = [k for k in norms if k[0] == best[0] and k != best]
            controls = sorted(pool, key=lambda k: (abs(norms[k] - norms[best]), k))[:2]
            selected["controls"] = [k[1] for k in controls]
            selected["norms"] = [norms[k] for k in (best, *controls)]
        result[group] = selected
    return result


def evaluate(values, norms, candidates):
    out = {}
    for group, c in candidates.items():
        site = tuple(c["location"])
        if group == "head":
            ids = [site, *[(site[0], h) for h in c["controls"]]]
            check([norms[k] for k in ids] == c["norms"], "different projection norms")
        u = values[group][site]
        test = {
            end: grid.cue.tests({name: w[:, e] for name, w in contrasts(u).items()}, 3)
            for e, end in enumerate(grid.route.ENDINGS)
        }
        out[group] = {
            "means": u.mean(0).tolist(),
            "tests": test,
            "passed": c["eligible"] and all(t["passes"] for t in test.values()),
        }
    return out


def report(out):
    values, norms, summary = load(out, p, FROZEN)
    candidates = select(values, norms)
    return {
        "rules": FROZEN,
        "summary": summary,
        "nominees": candidates,
        "descriptive": {
            k: values[k][tuple(v["location"])].mean(0).tolist()
            for k, v in candidates.items()
        },
    }


if __name__ == "__main__":
    grid.p.basis.prior.cli.main(p.NAME, report)
