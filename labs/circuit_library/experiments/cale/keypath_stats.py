"""242–243. Separate conditional site gains from the marginal effects of keys."""

from itertools import permutations

import numpy as np

from experiments.cale import keypath_plan as p
from experiments.cale import limb_report, trio_stats
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def vectors(z, gold):
    out = {}
    for k, a in z.items():
        r = strength(a, gold)
        out[k] = np.stack([r["choice"] > 0, r["margin"]])
    return out


def number(x):
    return round(float(x), 8)


def summarize(delta):
    w, m = delta
    return {
        "net": number(w.sum()),
        "margin": number(m.mean()),
        "gained": int((w > 0).sum()),
        "lost": int((w < 0).sum()),
        "flat": int((w == 0).sum()),
    }


def shift(start, end):
    win, gap = start
    out = summarize(end - start)
    groups = np.digitize(gap, [-2, 0, 2], right=True)
    out.update(
        start=int(win.sum()),
        end=int(end[0].sum()),
        before=number(gap.mean()),
        bins=[int((groups == i).sum()) for i in range(4)],
    )
    return out


def keys(d):
    """Six paths through the cube. Integer sums over orders retain exact ties."""
    gains = {i: np.zeros_like(d["bbb"]) for i in p.SITES}
    for order in permutations(p.SITES):
        t = "vvv"
        for i in order:
            a = p.substitute(t, i, "b")
            gains[i] += d[a] - d[t]
            t = a
    check(
        np.allclose(sum(gains.values()), 6 * (d["bbb"] - d["vvv"]), rtol=0, atol=1e-10),
        "telescoping",
    )
    return gains


def contrasts(z, y):
    new = vectors(z, y[:, 1])
    old = vectors(z, y[:, 0])
    raw, scales = {}, {}

    def compare(key, delta, n=1):
        check(key + ".choice" not in raw, "duplicate")
        raw[key + ".choice"] = (delta[0], 0)
        raw[key + ".margin"] = (delta[1] / n, 0)
        scales[key + ".choice"] = n

    strict = old["l"][0] * new["u1"][0] * new["pass.11.35"][0] * old["cut.00.35"][0]
    raw["strict"] = (strict, 0.6)
    info = {}
    for mode in p.MODES:
        matched = {}
        gains = {i: [] for i in p.grid.OTHERS}
        components = {"k": [], "v": [], "k_after_v": [], "v_after_k": []}
        prefix = mode + ".read."
        target = new if mode == "pass" else old
        d = {t: target[prefix + t] for t in p.READS}
        for pair in p.grid.PAIRS:
            pre = mode + "." + pair + "."
            sites = {}
            for i, changes in gains.items():
                lo, hi = new[pre + "base"], new[pre + str(i)]
                if mode == "cut":
                    lo, hi = hi, lo
                changes.append(hi - lo)
                sites[str(i)] = shift(lo, hi)
            tag = p.grid.code(mode, pair)
            a, k, v, b = (d[tag + t] for t in "0kvb")
            partial = {}
            for name, x, other in (
                ("k", k, a),
                ("v", v, a),
                ("k_after_v", b, v),
                ("v_after_k", b, k),
            ):
                components[name].append(x - other)
                partial[name] = shift(other, x)
            matched[pair] = {
                "sites": sites,
                "components": partial,
                "interaction": summarize(b - v - k + a),
            }
        site = mode + ".route."
        effect = {i: sum(gains[i]) for i in gains}
        compare(site + "35", effect[35], 4)
        for i in (25, 30, 39):
            compare(site + "vs" + str(i), effect[35] - effect[i], 4)
        compare(mode + ".attenuation", gains[35][0] - gains[35][3])
        for name, diffs in components.items():
            compare(mode + ".partial." + name, sum(diffs), 4)
        for site_id in ("joint", *p.SITES):
            code = mode + ".key." + str(site_id) + "."
            for c in "v" + p.CONTROLS:
                ref = c * 3 if site_id == "joint" else p.substitute("bbb", site_id, c)
                compare(code + c, d["bbb"] - d[ref])
        contributions = keys(d)
        parts = {}
        for i, val in contributions.items():
            compare(mode + ".order." + str(i), val, 6)
            parts[str(i)] = {
                "first": shift(d["vvv"], d[p.substitute("vvv", i, "b")]),
                "last": shift(d[p.substitute("bbb", i, "v")], d["bbb"]),
                "average": summarize(val / 6),
            }
        info[mode] = {
            "pairs": matched,
            "route": {str(i): summarize(total / 4) for i, total in effect.items()},
            "over": {
                str(i): summarize((effect[35] - effect[i]) / 4) for i in (25, 30, 39)
            },
            "partial": {
                name: summarize(sum(seq) / 4) for name, seq in components.items()
            },
            "joint": shift(d["vvv"], d["bbb"]),
            "keys": parts,
        }
    return raw, scales, info, int(strict.sum())


def diagnostics(rows, y):
    stats = {}
    for row, letters in zip(rows, y, strict=True):
        pair = "".join("ABCD"[i] for i in letters[:2])
        check(
            row["checks"]["wrong_pair"] == p.trio_plan.old.old.previous.WRONG[pair],
            "wrong label",
        )
    for m in p.MODES:
        for site in p.SITES:
            tag = m + "." + str(site)
            entries = [r["checks"][tag] for r in rows]
            direction = [e["directions"] for e in entries]
            ratios = np.array([d["ratio"] for d in direction])
            cos = np.array([d["cos"] for d in direction])
            lengths = np.array([d["length"] for d in direction])
            check(
                cos.shape == ratios.shape == (96, 3)
                and lengths.shape == (96,)
                and all(np.isfinite(x).all() for x in (ratios, cos, lengths)),
                "control shape",
            )
            errors = np.abs(ratios - 1).max(1)
            largest = np.abs(cos[:, :2]).max(1)
            ok = (errors <= 0.02) & (largest < 0.95) & (lengths > 0)
            stats[tag] = {
                "matched": int(ok.sum()),
                "max_error": number(errors.max()),
                "max_rotation_cos": number(largest.max()),
                "geometry": geometry([e["response"] for e in entries]),
            }
    return stats


def geometry(values):
    order = ["v0", "v1", "k0", "k1", "interaction"]
    v = np.array([[row[k] for k in order] for row in values])
    check(v.shape == (96, 5) and (v >= 0).all() and np.isfinite(v).all(), "norms")
    cosines = []
    for (x, y, u, w, d), r in zip(v, values, strict=True):
        c = r["v_cos"]
        check(abs(w - u) - 1e-8 <= d <= u + w + 1e-8, "key difference")
        if x * y > 0:
            check(c is not None and abs(c) <= 1 + 1e-10, "cosine")
            cosines.append(c)
        else:
            check(c is None, "null direction")
        check(
            np.isclose(
                d * d, x * x + y * y - 2 * x * y * (c or 0), atol=1e-8, rtol=1e-7
            ),
            "response triangle",
        )
    return {
        "nonzero": int((v[:, 4] > 0).sum()),
        "v_larger": int((v[:, 1] > v[:, 0]).sum()),
        "medians": {k: number(np.median(v[:, j])) for j, k in enumerate(order)},
        "cosines": len(cosines),
        "median_cos": number(np.median(cosines)) if cosines else None,
    }


def grade(rows, y, z):
    raw, scales, info, n = contrasts(z, y)
    tests = trio_stats.evaluate(raw)
    check(len(tests) == 113, "prespecified tests")
    for key, scale in scales.items():
        result = tests[key]
        result["mean"] = number(result["mean"] / scale)
        for field in ("panels", "lower"):
            result[field] = [number(x / scale) for x in result[field]]
    diag = diagnostics(rows, y)

    def passed(prefix):
        subset = [
            test["pass"] for key, test in tests.items() if key.startswith(prefix + ".")
        ]
        check(subset, "empty test")
        return all(subset)

    decision = {"strict": tests["strict"]["pass"]}
    for mode in p.MODES:
        for effect in (
            "route",
            "attenuation",
            "partial.k",
            "partial.v",
            "partial.k_after_v",
            "partial.v_after_k",
            *("order." + str(i) for i in p.SITES),
        ):
            tag = mode + "." + effect
            decision[tag] = passed(tag)
        for site in ("joint", *p.SITES):
            tag = f"{mode}.key.{site}"
            decision[tag] = passed(tag) and all(
                diag[f"{mode}.{i}"]["matched"] == 96 for i in p.SITES
            )
    second_new = vectors(z, y[:, 3])
    second_old = vectors(z, y[:, 2])
    other = (
        second_old["second.l"][0]
        * second_new["second.u1"][0]
        * second_new["second.pass.triple"][0]
        * second_old["second.cut.triple"][0]
    )
    return {
        "tests": tests,
        "diagnostics": diag,
        "counts": limb_report.describe(z, y),
        "strict": n,
        "second": int(other.sum()),
        "effects": info,
        "verdict": decision,
    }
