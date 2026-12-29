"""240. Exploratory follow-up to 237's missed singleton-choice controls."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

PANELS = {s: "trio-240" + suffix for s, suffix in zip(p.SEEDS, "abcd", strict=True)}
OTHERS = (25, 30, 35, 39)
PAIRS = ("00", "10", "01", "11")
BASE = {"pass": "0", "cut": "1"}


def schedule(base, pair, site=None):
    seq = [base] * 15
    seq[27 - 25], seq[31 - 25] = pair
    if site is not None:
        seq[site - 25] = str(1 - int(base))
    return "".join(seq)


PATHS = {"l": p.old.route.LOW, "u1": p.old.route.HIGH}
for m, b in BASE.items():
    for pair in PAIRS:
        PATHS[f"{m}.{pair}.base"] = schedule(b, pair)
        for i in OTHERS:
            PATHS[f"{m}.{pair}.{i}"] = schedule(b, pair, i)
READS = {a + b + c: a + b + c for a in "0b" for b in "0b" for c in "0kvb"} | {
    "undo": "uuu"
}
KEYS = (*PATHS, *p.old.UNDO, *(m + ".read." + k for m in BASE for k in READS))
RULES = {
    "origin": "After seeing 237, joint pass failed the signed-choice comparison against the alternative third sites 25,30,39. No change to those gates. 239 remains unrun. Study 240 reuses all 192 lists and the first slot only. No confirmatory inference.",
    "design": "Force the four states of 27,31 in order. Start other layers either all low or all high. Change each of 25,30,35,39 individually. Compare high minus low on new-label unique win and margin by stratum, and equally average the four conditional effects within list. Count gained and lost wins separately. Do not pool exposures as independent lists.",
    "projection": "In each of the same eight backgrounds apply a full 2 by 2 K/V intervention at 35. Record the key-only and value-only effects versus the relevant receiver, and the extra margin of adding K given V. Compare to actual U swaps, undo and prior endpoints and mixed controls. Inspect the remaining opportunity for changes where both earlier reads were available. No search over heads or output destinations.",
    "panels": PANELS,
    "paths": PATHS,
    "reads": READS,
    "previous": lab_plan.digest(p.RULES),
}


def reference(root, s, j):
    name = f"{p.SEEDS[s]}/edit-{j}.json"
    src = preflight.read(root / name)
    report = preflight.read(p.ROOT / "trio-report.json")
    check(
        lab_plan.digest(src) == report["hashes"][name]
        and report["rules"] == RULES["previous"],
        "source digest",
    )
    check(
        src["seed"] == s and src["job"] == j and src["blocks"] == list(range(j, 48, 3)),
        "pairing",
    )
    return src


def code(mode, pair):
    return "".join("0" if bit == BASE[mode] else "b" for bit in pair)


def replay(z, src):
    a = np.array(list(z.values()))
    check(
        set(z) == set(KEYS) and a.shape == (len(KEYS), 4) and np.isfinite(a).all(),
        "conditions",
    )
    by_path = {path: k for k, path in p.PRIMARY.items()}
    for key, path in PATHS.items():
        if path in by_path:
            check(z[key] == src[by_path[path]], "earlier site " + key)
    for m, base in (("pass", "l"), ("cut", "u1")):
        check(z["undo." + base] == z[m + ".read.undo"] == src[base], "undo")
        for pair in PAIRS:
            prefix = m + ".read." + code(m, pair)
            for k, site in (("0", "base"), ("b", "35")):
                check(z[prefix + k] == z[f"{m}.{pair}.{site}"], "35 projection")
        for tag in ("k", "v"):
            check(
                z[m + ".read.bb" + tag] == src[m + ".proj.bb" + tag], "prior projection"
            )


def inspect(root, s):
    rows = [None] * 48
    hashes = {}
    for j in range(3):
        old = reference(root, s, j)
        path = f"{PANELS[s]}/context-{j}.json"
        raw = preflight.read(root / path)
        hashes[path] = lab_plan.digest(raw)
        ids = list(range(j, 48, 3))
        check(
            raw["job"] == j
            and raw["seed"] == s
            and raw["blocks"] == ids
            and raw["source"] == lab_plan.digest(old)
            and raw["rules"] == lab_plan.digest(RULES),
            "context link",
        )
        for i, z, src in zip(ids, raw["scores"], old["results"], strict=True):
            replay(z, src["scores"])
            rows[i] = z
    return rows, hashes


def estimate(rows, y):
    vals = {k: strength(np.array([r[k] for r in rows]), y) for k in KEYS}

    def win(k):
        return (vals[k]["choice"] > 0).astype(int)

    def delta(k, b):
        return np.array([win(k) - win(b), vals[k]["margin"] - vals[b]["margin"]])

    def describe(d):
        w, v = d
        return {
            "net": round(float(w.sum()), 6),
            "margin": round(float(v.mean()), 8),
            "positive": int((w > 0).sum()),
            "negative": int((w < 0).sum()),
            "unchanged": int((w == 0).sum()),
        }

    results = {}
    for m in BASE:
        by_pair = {}
        means = {i: [] for i in OTHERS}
        for pair in PAIRS:
            k = f"{m}.{pair}."
            b = k + "base"
            sign = 1 if m == "pass" else -1
            sites = {}
            for i in OTHERS:
                d = sign * delta(k + str(i), b)
                means[i].append(d)
                sites[str(i)] = describe(d)
            r = m + ".read." + code(m, pair)
            proj = {c: describe(sign * delta(r + c, b)) for c in ("v", "k", "b")}
            proj["k_after_v"] = describe(sign * delta(r + "b", r + "v"))
            check(proj["b"] == sites["35"], "agreement")
            by_pair[pair] = {
                "new_before": int(win(b).sum()),
                "new_after": int(win(k + "35").sum()),
                "sites": sites,
                "projection": proj,
            }
        means = {i: np.stack(v).mean(axis=0) for i, v in means.items()}
        results[m] = {
            "pairs": by_pair,
            "average": {str(i): describe(d) for i, d in means.items()},
            "difference": {
                str(i): describe(means[35] - d) for i, d in means.items() if i != 35
            },
        }
    return results


def main(root):
    hashes = {}
    groups = {}
    for g, seeds in p.COHORTS.items():
        rows = []
        for s in seeds:
            records, h = inspect(root, s)
            rows.extend(records)
            hashes.update(h)
        y = np.array([r["prompt_gold"] for s in seeds for r in p.generate(s)]).reshape(
            96, 4
        )
        groups[g] = estimate(rows, y[:, 1])
    return {"groups": groups, "rules": lab_plan.digest(RULES), "hashes": hashes}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
