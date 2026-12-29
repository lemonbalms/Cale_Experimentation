"""Assemble eight measured layer-23 combinations from reciprocal letter exchanges."""

import json
from collections import Counter

import numpy as np

from experiments.cale import lab_plan, match_report, preflight
from experiments.cale import match_data as data
from experiments.cale import match_plan as p
from experiments.cale import split_context_plan as plan
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

LETTERS = "ABCD="
SITES = {1: "tag", 2: "digits", 3: "both"}


def verify_pair(a, b):
    start = 2 * a["region"]
    slot = a["options"].index(a["list"][-1 if a["suffix"] else 0])
    expected = "ABCD"[start : start + 2]
    check(
        all(
            a[k] == b[k]
            for k in (
                "block",
                "region",
                "question",
                "list",
                "options",
                "suffix",
                "candidate",
            )
        )
        and a["mask"] % 2 == 0
        and b["mask"] == a["mask"] + 1
        and a["letters"][start : start + 2] == expected
        and b["letters"]
        == a["letters"][:start] + expected[::-1] + a["letters"][start + 2 :]
        and slot in (start, start + 1)
        and a["prompt_gold"] == slot
        and b["prompt_gold"] == slot ^ 1,
        "unmatched inputs",
    )
    tags = [-40 + 7 * pos for pos in (start, start + 1)]
    digits = [j + t for j in tags for t in (3, 4)]
    for r in (a, b):
        for site, ids in (
            ("tag", tags),
            ("digits", digits),
            ("both", sorted(tags + digits)),
        ):
            check(p.positions(r, site)["target"] == ids, "site union")
    return slot


def read(group, native, primary):
    slots = []
    for seed in p.COHORTS[group]:
        rows = p.generate(seed)
        slots.extend(
            verify_pair(a, b) for a, b in zip(rows[::2], rows[1::2], strict=True)
        )
    slots = np.array(slots).reshape(96, 16)
    for s in range(4):
        check(np.all((slots == s).sum(axis=1) == 4), "unbalanced pairs")
    trials = {}
    for bit, site in SITES.items():
        mode = "letter-" + site
        x, (truth, _, _), refs = data.gather(group, mode, native)
        check(refs == primary["inputs"][mode], "unregistered inputs")
        check(np.array_equal(truth.reshape(96, 16, 2)[:, :, 0], slots), "order drift")
        trials[bit] = {k: v.reshape(96, 16, 2, 4) for k, v in x.items()}
        check(np.array_equal(trials[1]["base"], trials[bit]["base"]), "base drift")
    return trials, slots


def cube(base, changed):
    """Axes L, D, R are the low, middle and high bits, respectively."""
    check(
        set(changed) == {1, 2, 3}
        and base.shape[-2:] == (2, 4)
        and all(z.shape == base.shape for z in changed.values()),
        "shape",
    )
    src = {0: base, **changed}
    z = np.stack(
        [src[k if k < 4 else 7 - k][..., int(k >= 4), :] for k in range(8)], axis=-2
    )
    check(np.isfinite(z).all(), "nonfinite")
    return z


def split(m):
    """Difference in L effects along either order of the two context changes."""
    check(m.shape[-1] == 8, "missing margins")
    effects = m[..., ::2] - m[..., 1::2]
    l0, ld, lr, ldr = np.moveaxis(effects, -1, 0)
    d0, d1 = ld - l0, ldr - lr
    r0, r1 = lr - l0, ldr - ld
    total = ldr - l0
    check(np.array_equal(d0 + r1, total) and np.array_equal(r0 + d1, total), "path sum")
    return {
        "total": total,
        "D_first": d0,
        "D_last": d1,
        "R_first": r0,
        "R_last": r1,
        "D_average": (d0 + d1) / 2,
        "R_average": (r0 + r1) / 2,
        "D_minus_R": ld - lr,
        "R_minus_D": lr - ld,
    }


def patterns(w, s):
    check(w.shape[-1] == 8 and np.all((w >= 0) & (w <= 4)), "bad winners")
    rival = s ^ 1
    flat = w.reshape(-1, 8)
    hist = Counter("".join(LETTERS[v] for v in row) for row in flat)
    minimal = Counter()
    for row in flat:
        if row[0] != s or row[7] != rival:
            minimal["native_error"] += 1
            continue
        hits = [k for k, x in enumerate(row) if x == rival]
        minima = [
            plan.ORDER[k] for k in hits if not any(t != k and t & k == t for t in hits)
        ]
        minimal["+".join(minima)] += 1
    joint = np.all(flat[:, [0, 1, 6, 7]] == [s, s, s, rival], axis=1)
    names = {
        (s, s): "neither",
        (rival, s): "D_only",
        (s, rival): "R_only",
        (rival, rival): "either",
    }
    conditional = Counter(
        names.get((row[3], row[5]), "ambiguous") for row in flat[joint]
    )
    exact = {}
    for k in (3, 5, 7):
        target = [rival if t & k == k else s for t in range(8)]
        exact[plan.ORDER[k]] = int(np.all(flat == target, axis=-1).sum())
    return {
        "n": len(flat),
        "histogram": dict(sorted(hist.items())),
        "minimal": dict(sorted(minimal.items())),
        "joint": int(joint.sum()),
        "given_joint": dict(sorted(conditional.items())),
        "exact": exact,
        "single_omission_to_c": {
            k: int(((flat[:, 7] == rival) & (flat[:, 7 ^ bit] == s)).sum())
            for bit, k in [(1, "L"), (2, "D"), (4, "R")]
        },
    }


def margin(z, s):
    return z[..., s] - z[..., s ^ 1]


def omission(scores, base, s):
    """Start at BA (or DC). Restore L or D from the canonical sibling."""
    check(
        np.array_equal(scores["rescue"], scores["edit"])
        and np.array_equal(scores["revert"], base),
        "replay",
    )
    win = {k: WIN(z) for k, z in scores.items()}
    native = WIN(base) == s ^ 1

    def response(name):
        return native & (win[name] == s)

    def route(edit="edit", keep="keep", block="block"):
        return response(edit) & response(keep) & (win[block] == s ^ 1)

    def diff(a, b):
        return a.astype(float) - b.astype(float)

    hit, path = response("edit"), route()
    effects = {
        "hit": hit - 0.5,
        "route": path - 0.5,
        "margin": margin(scores["edit"], s) - margin(base, s),
    }
    for k in plan.CONTROL:
        effects["hit." + k] = diff(hit, response(k))
        effects["margin." + k] = margin(scores["edit"], s) - margin(scores[k], s)
        effects["route." + k] = diff(path, route(edit=k))
    for k in ("block.n0", "block.n1", "near"):
        effects["route." + k] = diff(path, route(block=k))
    for k in ("keep.n0", "keep.n1"):
        effects["route." + k] = diff(path, route(keep=k))
    counts = {
        "response": int(hit.sum()),
        "path": int(path.sum()),
        "native": int(native.sum()),
    }
    return counts, effects


def estimates(terms, bounds):
    vals = np.stack(list(terms.values()), axis=-1)
    check(
        vals.shape[:2] == (96, 4) and np.isfinite(vals).all(), "invalid list contrasts"
    )
    units = vals.mean(axis=1)
    panels = units.reshape(4, 24, -1).mean(1)
    lows = match_report.lower(units) if bounds else None
    result = {}
    for i, name in enumerate(terms):
        r = {"mean": float(units[:, i].mean()), "panels": panels[:, i].tolist()}
        if bounds:
            r.update(
                lower=float(lows[i]),
                positive=bool(lows[i] > 0 and panels[:, i].min() > 0),
            )
        result[name] = r
    return result


def analyze(trials, mask, s, layout):
    def pick(z):
        return z[mask].reshape(96, 4, 2, 4)

    base = pick(trials[1]["base"])
    scores = {
        k: {a: pick(run[data.key(layout, a)]) for a in p.ARMS}
        for k, run in trials.items()
    }
    z = cube(base, {k: run["edit"] for k, run in scores.items()})
    m = margin(z, s)
    values = split(m)
    counts = {}
    for bit in (1, 2):
        label = plan.ORDER[bit]
        reverse = {k: a[:, :, 1] for k, a in scores[bit].items()}
        counts[label], terms = omission(reverse, base[:, :, 1], s)
        values.update({label + "." + k: v for k, v in terms.items()})
    return {
        "patterns": patterns(WIN(z), s),
        "mean_margins": m.mean(axis=(0, 1)).tolist(),
        "omissions": counts,
        "contrasts": estimates(values, layout in ("live", "fixed")),
    }


def supported(results, s):
    tables = [
        group[layout][s]["contrasts"]
        for group in results.values()
        for layout in ("live", "fixed")
    ]
    check(len(tables) == 4, "panels")
    flags = {}
    for key in ("L", "D"):
        names = [k for k in tables[0] if k.startswith(key + ".")]
        check(len(names) == 17, "missing matched control")
        flags[key] = all(t[k]["positive"] for k in names for t in tables)
    for k in ("total", "D_average", "R_average", "D_minus_R", "R_minus_D"):
        flags[k] = all(t[k]["positive"] for t in tables)
    return flags


def build():
    check(
        plan.PLAN == preflight.read(p.ROOT / "split-context-plan.json"), "design drift"
    )
    native = match_report.verified()
    original = preflight.read(p.ROOT / "match-audit.json")
    check(
        lab_plan.digest(native) == plan.PLAN["originals"] == original["native"]
        and lab_plan.digest(original) == plan.PLAN["audit"],
        "reference drift",
    )
    groups = {}
    for g in p.COHORTS:
        trials, slots = read(g, native[g], original["groups"][g])
        groups[g] = {
            l: {str(s): analyze(trials, slots == s, s, l) for s in range(4)}
            for l in p.LAYOUTS
        }
    return {
        "protocol": lab_plan.digest(plan.PLAN),
        "order": list(plan.ORDER),
        "groups": groups,
        "exploratory": {str(s): supported(groups, str(s)) for s in range(4)},
    }


if __name__ == "__main__":
    print(json.dumps(build(), separators=(",", ":"), allow_nan=False))
