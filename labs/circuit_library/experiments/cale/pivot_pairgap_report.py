"""Locate residuals under intervention, keeping original and held-out evidence separate."""

import numpy as np

from experiments.cale import pivot_arrival_report as paired
from experiments.cale import pivot_pairgap_verify as v
from experiments.cale import pivot_readstage_report as prior
from experiments.cale.causal_stats import check

p = v.p
LANG = ("ko", "ko2", "en")
FORMATS = ("BF16", "FP64")
SITES = (*p.SITES, "logits")
ORDER = (p.CUTS[3], *SITES)
SLOTS = ("term", "sumExit", "sumScore")
ADJ = (*p.COMPARE, *((b, a) for a, b in p.COMPARE))
check(p.FAMILY == paired.p.FAMILY and len(ADJ) == 14, "family")


def draws():
    rng = np.random.default_rng(p.SEED)
    return np.hstack(
        [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(8)]
    ).astype(float)


def packed(a, names):
    return {k: a[..., i] for i, k in enumerate(names)}


def margins(z, dot):
    ordinary = packed(z[..., 0] - z[..., 9], v.WITH_LOGITS.ARMS)
    precise = packed(dot[..., 0] - dot[..., 1], p.ARMS)
    for d in (ordinary, precise):
        a, b, c = (d[k] for k in p.CUTS[:3])
        if "logits" in d:
            check(np.array_equal(b + c - a, d["logits"]), "full vocabulary gap")
        else:
            d["logits"] = b + c - a
        base = d["heads.weights"]
        d["sumScore"] = base + sum(d["one." + k] - base for k in p.old.SLOTS)
    return ordinary, precise


def stats(x):
    if not len(x):
        return None
    return [
        float(x.min()),
        float(x.mean()),
        float(x.max()),
        float(np.abs(x).mean()),
        int((x > 0).sum()),
    ]


def component(z):
    # Signed, ordered contrasts. Each intervention re-executes the real suffix.
    x = np.stack([z[k] for k in ORDER])
    d = x[:-1] - x[1:]
    check(np.allclose(d.sum(0), x[0] - x[-1], rtol=0, atol=1e-10), "telescoping")
    return d


def detail(out, mask):
    d = component(out)
    return {
        "signed": stats((out[ORDER[0]] - out["logits"])[mask]),
        "steps": {k: stats(d[i][mask]) for i, k in enumerate(SITES)},
        "gap": {k: stats(out[k][mask]) for k in (*p.CUTS, *SITES)},
        "error": {k: stats((out[ORDER[0]] - out[k])[mask]) for k in SITES},
    }


def flags(z):
    best = packed(prior.identity(z), v.WITH_LOGITS.ARMS)
    win = packed(prior.stats.wins(z), v.WITH_LOGITS.ARMS)
    a, b, c, d = p.CUTS
    moved = win["native"] & (best[a] == 32)
    both = moved & win[d] & ~win[b] & ~win[c]
    return (
        best,
        win,
        {"primary": np.ones_like(both), "induced": moved, "jointOnly": both},
    )


def groups(z, dot, dist, active):
    best, win, cases = flags(z)
    low, full = margins(z, dot)
    residuals = [m[ORDER[0]] - m["logits"] for m in (low, full)]
    readout = residuals[0] - residuals[1]
    check(
        np.allclose(readout + component(full).sum(0), residuals[0], rtol=0, atol=1e-10),
        "precision residual",
    )
    result = {}
    for name, mask in cases.items():
        row = {"n": int(mask.sum()), "lists": int(mask.any(0).sum())}
        result[name] = row
        if not row["n"]:
            continue
        row["precision"] = stats(readout[mask])
        row["largerPrecision"] = int(
            (mask & (np.abs(readout) > np.abs(residuals[1]))).sum()
        )
        row["preciseLead"] = int((mask & (full["logits"] > 0)).sum())
        row["ordinaryLead"] = int((mask & (low["logits"] > 0)).sum())
        row["wins"] = {k: int((mask & win[k]).sum()) for k in (*p.CUTS, *SITES)}
        row["ties"] = {k: int((mask & (best[k] < 0)).sum()) for k in (*p.CUTS, *SITES)}
        row["extras"] = {k: int((mask & ~win["high.p2"] & win[k]).sum()) for k in SITES}
        row["misses"] = {k: int((mask & win["high.p2"] & ~win[k]).sum()) for k in SITES}
        row["changes"] = {
            k: int((mask & (best[k] != best["high.p2"])).sum()) for k in SITES
        }
        row["pairDifference"] = {
            k: int((mask & ((low[k] > 0) != (full[k] > 0))).sum())
            for k in (*p.CUTS, *SITES)
        }
        for k, values in zip(FORMATS, (low, full), strict=True):
            row[k] = detail(values, mask)
        hidden = dist[mask]
        row["state"] = {}
        for i, k in enumerate(p.SITES):
            norm = hidden[:, i, 0].sum()
            err = hidden[:, i, 1].sum()
            row["state"][k] = [
                float(err),
                float(norm),
                float(np.sqrt(err / norm)) if norm else None,
                int((hidden[:, i, 1] > 0).sum()),
            ]
    count = active.sum((-1, -2))
    for key, mask in (
        ("multiple", count >= 2),
        ("eighth", active[..., 7].sum(-1) >= 2),
    ):
        result[key] = {"n": int(mask.sum()), "lists": int(mask.any(0).sum())}
        for fmt, values in zip(FORMATS, (low, full), strict=True):
            result[key][fmt] = {
                k: stats((values[k] - values["member"])[mask])
                for k in (*SLOTS, "heads.weights")
            }
    return result


def contrast(err, pairs, selected, boot, sparse):
    allow = selected.reshape(4, 192).sum(1)
    valid = not sparse or bool((allow >= 10).all())
    delta = {f"{a}>{b}": np.where(selected, err[b] - err[a], 0.0) for a, b in pairs}
    tests = {k: paired.sign(v) for k, v in delta.items()}
    if valid:
        draws = boot @ np.stack(list(delta.values())).T
        den = boot @ selected.astype(float)
        check((den > 0).all(), "conditional support")
        interval = np.quantile(draws / den[:, None], [0.025, 0.975], axis=0)
    for i, (k, q) in enumerate(tests.items()):
        q.update(
            {
                "eligible": valid,
                "pass": valid and q["pass"],
                "n": allow.tolist(),
                "difference": float(delta[k][selected].mean())
                if selected.any()
                else None,
                "interval": interval[:, i].tolist() if valid else None,
            }
        )
    return tests


def analyze(z, dot, active, boot):
    ok = prior.eligible(z[:, 0, :])
    mask = active.sum((-1, -2)) >= 2
    reports = {}
    for fmt, gap in zip(FORMATS, margins(z, dot), strict=True):
        err = {k: (gap[k] - gap["high.p2"]) ** 2 for k in SITES}
        loc = {k: (gap[k] - gap["member"]) ** 2 for k in SLOTS}
        tests = contrast(err, ADJ, np.ones(768, dtype=bool), boot, False)
        tests.update(contrast(loc, p.SHIFT, mask, boot, True))
        reports[fmt] = tests
    return {"original": ok, "tests": reports}


def report(root, fresh):
    z, dot, dist, active, hashes = v.collect(root, fresh)
    summary = {}
    tests = {}
    boot = draws() if fresh else None
    for i, lang in enumerate(LANG):
        subset = slice(i * 3, (i + 1) * 3)
        summary[lang] = groups(z[subset], dot[subset], dist[subset], active[subset])
        if fresh:
            rows = [
                analyze(z[j], dot[j], active[j], boot)
                for j in range(i * 3, (i + 1) * 3)
            ]
            ok = all(row["original"]["pass"] for row in rows)
            passed = [
                k
                for k in rows[0]["tests"]["BF16"]
                if ok
                and all(row["tests"][fmt][k]["pass"] for row in rows for fmt in FORMATS)
            ]
            tests[lang] = {"eligible": ok, "roles": rows, "pass": passed}
    summary["Korean"] = groups(z[:6], dot[:6], dist[:6], active[:6])
    if not fresh:
        joint = summary["Korean"]["jointOnly"]
        check(
            summary["Korean"]["induced"]["n"] == 35
            and joint["n"] == 6
            and joint["ordinaryLead"] == 6
            and joint["BF16"]["signed"][-1] == 5,
            "earlier six",
        )
    total = sum(
        len(row["tests"][fmt])
        for lang in tests.values()
        for row in lang["roles"]
        for fmt in FORMATS
    )
    check(total == (306 if fresh else 0) and total < p.FAMILY, "family count")
    return {"hashes": hashes, "summary": summary, "tests": tests, "total": total}


def run(root=p.ROOT):
    return {"spec": p.spec(), "replay": report(root, False), "new": report(root, True)}


if __name__ == "__main__":
    d = run()
    prior.stats.write(p.ROOT / "pivot-pairgap.json", d)
    for phase in ("replay", "new"):
        info = d[phase]
        for lang in ("Korean", "en"):
            data = info["summary"][lang]
            print(
                phase,
                lang,
                data["induced"]["n"],
                data["jointOnly"]["n"],
                data["jointOnly"].get("wins"),
            )
    for lang, q in d["new"]["tests"].items():
        print(lang, q["eligible"], q["pass"])
