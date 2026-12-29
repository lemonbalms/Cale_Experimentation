"""Score independent mean writes, their controls and incremental contributions."""

import json

import numpy as np

from experiments.cale import pivot_axis_report as r
from experiments.cale import pivot_locus as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural")
CONTRASTS = (*p.SITES, "add_focus", "add_rest")


def control(m):
    n, size, leak, base, cos = np.moveaxis(m, -1, 0)
    check(
        np.isfinite(m).all()
        and (m[..., :4] >= 0).all()
        and (base > 0).all()
        and (abs(cos) <= 1.00002).all()
        and (leak <= size + 1e-5).all(),
        "invalid control",
    )
    tiny = n < 0.002 * base
    return np.where(
        tiny,
        (abs(size - n) <= 0.002 * base) & (leak <= 0.002 * base),
        (abs(size - n) <= 0.03 * n) & (leak < 0.03 * size),
    )


def geometry(rows):
    primary, before, after = (
        np.array([[z[k] for z in t["reads"]] for t in rows]) for k in (1, 2, 3)
    )
    check(
        primary.shape == (96, 6, 5, 2, 2, 4)
        and before.shape == after.shape == (96, 6, 6, 2, 2, 5),
        "audit dimensions",
    )
    n, base, along, amount = np.moveaxis(primary, -1, 0)
    check(
        np.isfinite(primary).all()
        and (base > 0).all()
        and (n >= 0).all()
        and (amount >= 0).all()
        and (abs(along) <= n + 1e-5).all()
        and np.array_equal(before[..., [0, 3]], after[..., [0, 3]]),
        "invalid movement",
    )
    ok, final = control(before), control(after)
    check(
        np.array_equal(before[ok], after[ok])
        and np.array_equal(before[~final], after[~final]),
        "invalid rematch",
    )
    by_arm = {}
    fail = {}
    sample = {}
    for j, layer in enumerate(p.LAYERS):
        edits, pairs = p.conditions(layer)
        for q, k in enumerate(edits + ["self"]):
            dose = n[:, j, q]
            big = dose >= 0.02 * base[:, j, q]
            fail.setdefault(k, []).append(big & (along[:, j, q] < 0.8 * dose))
            sample.setdefault(k, []).append(big)
        for q, (k, key) in enumerate(pairs):
            sl = (slice(None), j, slice(2 * q, 2 * q + 2))
            a = after[sl]
            check(
                (a[..., 0] == n[:, j, edits.index(key), None]).all(),
                "wrong control target",
            )
            by_arm.setdefault(k, []).append((ok[sl], final[sl], a[..., 4]))
    result = {}
    for k, items in by_arm.items():
        old, new, cos = [np.concatenate(v, axis=1) for v in zip(*items, strict=True)]
        result[k] = [
            {
                "n": int(w.size),
                "bad_initial": int((~old[..., i]).sum()),
                "bad": int((~w).sum()),
                "min_alignment": float(cos[..., i].min()),
            }
            for i, w in enumerate(np.moveaxis(new, -1, 0))
        ]
    primary = {}
    for k, items in fail.items():
        flagged = np.stack(items)
        total = np.stack(sample[k])
        primary[k] = [
            {"tested": int(total[..., i].sum()), "bad": int(flagged[..., i].sum())}
            for i in (0, 1)
        ]
    return {"control": result, "primary": primary}


def terms(x):
    tests = {}
    for role in (0, 1):
        for metric, sfx in (("wins", ""), ("margin", "_gap")):
            for key, sign in (("own", -1), ("donor", 1)):
                scores = sign * x[key + sfx][:, :, role]
                z = dict(zip(ARMS, scores[:, :, 1].T, strict=True))
                for site in CONTRASTS:
                    add = site.startswith("add_")
                    chosen = "all" if add else site
                    refs = (p.COMP[site[4:]],) if add else ("clean", "natural", "self")
                    vs = {name: z[chosen] - z[name] for name in refs}
                    vs["matched"] = z[chosen] - np.maximum(
                        *(z[site + "." + c] for c in p.CONTROL)
                    )
                    if key == "donor" and not add:
                        vs["cue"] = vs["clean"] - (
                            scores[:, p.I[site], 0] - scores[:, 0, 0]
                        )
                    for name, v in vs.items():
                        tests[f"{site}.{role}.{key}.{name}.{metric}"] = (v, 0)
    check(len(tests) == 140 and 2 * len(tests) <= p.FAMILY, "test family")
    return tests


def verdict(gates, audit, tests):
    native = all(v["pass"] for layout in gates.values() for v in layout)
    out = {"native": native}
    for site in CONTRASTS:
        add = site.startswith("add_")
        required = (
            ("all", p.COMP[site[4:]], *(site + "." + c for c in p.CONTROL))
            if add
            else (site, "self")
        )
        valid = [
            all(
                audit["primary"][t][cue]["bad"] == 0
                and audit["primary"][t][cue]["tested"] > 0
                for t in required
            )
            and audit["control"][site][cue]["bad"] == 0
            for cue in [0, 1]
        ]
        scores = {k: v["pass"] for k, v in tests.items() if k.startswith(site + ".")}
        check(len(scores) == (16 if add else 36), "missing contrast")
        out[site] = (
            native
            and valid[1]
            and all(v for k, v in scores.items() if ".cue." not in k)
        )
        if not add:
            out[site + "_cue"] = out[site] and valid[0] and all(scores.values())
    return out


def grade(pairs, rows):
    audit = geometry(rows)
    x = r.decode(pairs, [row["scores"] for row in rows])
    gates = r.native_gates(x, ARMS)
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "geometry": audit,
        "tests": tests,
        "verdict": verdict(gates, audit, tests),
        "scores": r.summarized(x, ARMS),
        "paired": r.joint(x, ARMS, p.SITES),
        "by_pair": {
            s: x["donor"][:, p.I[s], :, 1].reshape(4, 24, 2).sum(1).tolist()
            for s in p.SITES
        },
    }


def main(root=p.ROOT):
    rows, hashes, weights, fit, training = r.read(root, study=p, key="locus", width=4)
    prev = p.preflight.read(p.ROOT / "pivot-axis.json")
    check(prev["fit"] == fit and weights == prev["layers"], "calibration drift")
    first = p.preflight.read(p.ROOT / "pivot-324/axis-0.json")
    check(training == first["natural"][:4], "training drift")
    cohorts = {
        name: grade(group, rows[96 * i : 96 * (i + 1)])
        for i, (name, group) in enumerate(zip(p.GROUPS, p.samples()[1:], strict=True))
    }
    return {
        "plan": p.frozen()["plan"],
        "family": p.FAMILY,
        "hashes": hashes,
        "layers": weights,
        "fit": fit,
        "cohorts": cohorts,
        "replicated": {
            k: all(d["verdict"][k] for d in cohorts.values())
            for k in cohorts[p.GROUPS[0]]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
