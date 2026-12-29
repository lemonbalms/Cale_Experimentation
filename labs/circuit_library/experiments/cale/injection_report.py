"""Independent checks of the layer-31, 36 and 38 natural-pair interventions."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import binding_screen as s
from experiments.cale import injection_plan as p
from experiments.cale import injection_seal as seal
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

PAIR = {
    f"attention_{k}{i}": (f"attention{i}", f"{k}{i}")
    for i in p.SITES_TO_TEST
    for k in p.TERMS
    if k != "attention"
}
CHAIN = ("attention31", "pass38", "block38", "attention38")
DIMS = (48, 2, 4)


def read(folder, kind="exact"):
    check(kind in ("part", "exact"), "unknown dataset")
    seed = seal.verify(folder)
    rows = p.generate(seed)
    records = {k: {} for k in p.ARMS}
    loc = {}
    hashes = []
    norms = {k: [] for k in p.EDITS}
    limits = {k: [] for k in p.EDITS}
    for j in range(3):
        d = preflight.read(folder / f"{kind}-{j}.json")
        group = [r for r in rows if r["block"] % 3 == j]
        hashes.append(lab_plan.digest(d))
        check(
            d["rows"] == lab_plan.digest(group)
            and d["rules"] == seal.SIGNED[seed]
            and set(d["scores"]) == set(p.ARMS),
            "condition mismatch",
        )
        for k, v in d["scores"].items():
            check(set(v) == {r["id"] for r in group}, "partial arm")
            records[k].update(v)
        for b in d["diagnostics"]:
            check(set(b["edits"]) == set(p.EDITS) and len(b["ids"]) == 8, "conditions")
            for k in p.EDITS:
                info = b["edits"][k]
                size = np.array(info["size"])
                check(
                    size.shape == (8,)
                    and np.isfinite(size).all()
                    and (size >= 0).all(),
                    "length",
                )
                norms[k].extend(size)
                for t in p.CONDS[1:]:
                    for field in ("error", "cos", "fixed"):
                        v = np.abs(np.array(info[t][field]))
                        check(
                            v.shape == (8,) and (v <= 1e-9 + (field != "error")).all(),
                            "control",
                        )
                    limits[k].extend(info[t]["error"])
            for i, name in enumerate(b["ids"]):
                check(name not in loc and name in d["scores"]["base"], "duplicate")
                ids = b["ids"]
                check(
                    all(
                        ids[i ^ mask]
                        == name.rsplit("-", 1)[0]
                        + "-"
                        + str(int(name.split("-")[-1]) ^ bit)
                        for mask, bit in [(1, 1), (2, 4), (3, 5)]
                    ),
                    "invalid donor",
                )
                j0, n, lo, hi = b["offsets"][i]
                check(0 < j0 < lo and lo == n - 56 and hi == n - 13, "token offsets")
                loc[name] = [j0, lo, hi, n]
    check(
        lab_plan.digest([loc[r["id"]] for r in rows[::2]]) == p.SITES
        and all(
            loc[u["id"]] == loc[v["id"]]
            for u, v in zip(rows[::2], rows[1::2], strict=True)
        ),
        "token sites",
    )
    for k, ref in p.IDENTITY.items():
        check(records[k] == records[ref], "restore mismatch")
    raw = {
        k: np.array([v[r["id"]] for r in rows]).reshape(*DIMS, 4)
        for k, v in records.items()
    }
    check(all(np.isfinite(v).all() for v in raw.values()), "scores")
    return (
        rows,
        raw,
        hashes,
        {
            k: {
                "mean": float(np.mean(n)),
                "zeros": int(np.sum(np.array(n) == 0)),
                "max_error": float(np.max(limits[k])),
            }
            for k, n in norms.items()
        },
    )


def grade(a):
    flat = a.reshape(48, -1)
    panels = np.stack([v.mean(0) for v in np.split(flat, 2)])
    lo, hi = np.quantile(
        s.common.weights() @ flat, [0.025 / 256, 1 - 0.025 / 256], axis=0
    )
    lo = lo.round(10)
    return {
        "mean": float(a[..., 0].mean()),
        "lower": float(lo.min()),
        "worst": int(lo.argmin()),
        "pass": bool((lo > 0).all() and (panels > 0).all()),
        "bounds": np.stack([lo, flat.mean(0), hi], -1).round(10).tolist(),
        "panels": panels.round(10).tolist(),
    }


def features(rows, raw):
    y = np.array([p.prev.axes(r)["label"] for r in rows]).reshape(DIMS)
    truth = np.array([r["gold"] for r in rows]).reshape(DIMS)
    return {k: s.features(v, (y, y[..., [1, 0, 3, 2]], truth)) for k, v in raw.items()}


def interpret(f, metric):
    z = {k: v[metric] for k, v in f.items()}
    raw = {}
    for k in p.EDITS:
        block = k == "block38"
        start = z["attention31" if block else "base"]
        raw[k] = np.stack(
            [(start - z[k + t]) * (-1 if block else 1) for t in p.CONDS], axis=-1
        )
    raw.update({k: raw[a] - raw[b] for k, (a, b) in PAIR.items()})
    result = {"native": grade(z["base"][..., None])}
    for k, v in raw.items():
        result[k] = grade(
            np.concatenate([v[..., 0:1], v[..., 0:1] - np.abs(v[..., 1:])], axis=-1)
        )
    return result


def count(f):
    tracked = f["base"]["tracked"]
    native = f["base"]["choice"]
    pairs = {
        str(j): int((tracked & tracked[..., np.arange(4) ^ j]).sum(0).min())
        for j in (1, 2, 3)
    }
    eligible = bool(tracked.sum(0).min() >= 36 and min(pairs.values()) >= 32)
    hits = {}
    strict = {}
    masks = {}
    for key, v in f.items():
        block = key.startswith("block38")
        init = tracked & (f["attention31"]["choice"] == -1) if block else tracked
        orig = -1 if block else 1
        hits[key] = {
            "total": int(init.sum()),
            "changed": int((init & (v["choice"] == -orig)).sum()),
            "held": int((init & (v["choice"] == orig)).sum()),
            "correct": v["truth"].reshape(48, 2, 2, 2).sum((0, 1, 2)).tolist(),
            "ties": int(v["ties"].sum()),
            "gap": float(v["gap"].mean()),
        }
        if key in p.EDITS:
            expected = 1 if key == "same38" else -orig
            good = init & (v["choice"] == expected)
            for suffix in p.CONDS[1:]:
                good &= f[key + suffix]["choice"] == orig
            masks[key] = good
            strict[key] = (np.flatnonzero(good.all((1, 2))) + 1).tolist()
    chain = (
        np.flatnonzero(np.logical_and.reduce([masks[k] for k in CHAIN]).all((1, 2))) + 1
    ).tolist()
    retention = (tracked & f["same38"]["tracked"]).sum(0) / np.maximum(
        1, tracked.sum(0)
    )
    by_mask = {}
    for mask in range(1 << len(CHAIN)):
        required = [masks[k] for j, k in enumerate(CHAIN) if mask & (1 << j)]
        ok = np.logical_and.reduce(required) if required else native == 1
        by_mask[str(mask)] = {"rows": int(ok.sum()), "lists": int(ok.all((1, 2)).sum())}
    return {
        "frequency": tracked.sum(0).tolist(),
        "pairs": pairs,
        "count_eligible": eligible,
        "hits": hits,
        "strict": strict,
        "chain": chain,
        "chain_combinations": by_mask,
        "min_same": float(retention.min()),
    }


def compare_plain(folder, rows, base):
    seed = seal.verify(folder)
    scores = {}
    hashes = []
    for i in range(3):
        data = preflight.read(folder / f"plain-{i}.json")
        group = [r for r in rows if r["block"] % 3 == i]
        check(
            data["rules"] == seal.SIGNED[seed]
            and data["rows"] == lab_plan.digest(group)
            and set(data["scores"]["base"]) == {r["id"] for r in group},
            "baseline inputs",
        )
        scores.update(data["scores"]["base"])
        hashes.append(lab_plan.digest(data))
    ref = np.array([scores[r["id"]] for r in rows]).reshape(*DIMS, 4)
    check(np.isfinite(ref).all(), "non-finite reference")
    a, b = map(s.common.winner, (base, ref))
    return {
        "hashes": hashes,
        "exact": int(np.all(base == ref, -1).sum()),
        "max_abs": float(np.max(np.abs(base - ref))),
        "changed": int((a != b).sum()),
        "changed_rows": [
            r["id"] for r, bad in zip(rows, (a != b).ravel(), strict=True) if bad
        ],
    }


def trial(folder, kind):
    rows, raw, hashes, geometry = read(folder, kind)
    f = features(rows, raw)
    outcomes = count(f)
    stats = {k: interpret(f, k) for k in ("score", "choice")}
    both = [k for k in stats["score"] if all(x[k]["pass"] for x in stats.values())]
    plain = compare_plain(folder, rows, raw["base"])
    if kind == "exact":
        check(plain["exact"] == 384, "reference disagreement")
    return outcomes | {
        "hashes": hashes,
        "plain": plain,
        "geometry": geometry,
        "stats": stats,
        "both": both,
        "eligible": outcomes["count_eligible"] and "native" in both,
    }


def audit(root, kind="exact"):
    seen = p.history()
    trials = {n: trial(root / n, kind) for n in p.SEEDS.values()}
    eligible = all(t["eligible"] for t in trials.values())
    passed = [
        k
        for k in ("native", *p.EDITS, *PAIR)
        if eligible and all(k in t["both"] for t in trials.values())
    ]
    first = {
        k: next((i for i in p.SITES_TO_TEST if k + str(i) in passed), None)
        for k in p.TERMS
    }
    selective = all(k in passed for k in ("attention38", "display38")) and all(
        t["min_same"] >= 0.9 for t in trials.values()
    )
    chain = all(k in passed for k in CHAIN) and all(
        s.common.balanced(t["chain"]) for t in trials.values()
    )
    return {
        "vectors": len(p.ARMS) * 384 * 2,
        "history": len(seen),
        "trials": trials,
        "eligible": eligible,
        "passed": passed,
        "first": first,
        "selective": selective,
        "chain": chain,
    }


if __name__ == "__main__":
    import sys

    check(sys.argv[1:] in ([], ["--packed"]), "use --packed only for batch diagnostics")
    print(
        json.dumps(
            audit(Path(__file__).parent, "part" if len(sys.argv) > 1 else "exact"),
            indent=2,
            allow_nan=False,
        )
    )
