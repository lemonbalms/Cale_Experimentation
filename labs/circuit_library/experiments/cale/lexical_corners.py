"""Compare two directions of the token-only weight edit, without merging unequal runs."""

import json

import numpy as np

from experiments.cale import corners_plan, lab_plan, match_report, preflight
from experiments.cale import corners_report as c
from experiments.cale import lexical_corners_plan as plan
from experiments.cale import lexical_report as lex
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

CONTROLS = ("keep.n0", "keep.n1", "block.n0", "block.n1")
ARMS = {
    "AB": ("base", "keep", "block", "token"),
    "BA": ("token", "block", "keep", "base"),
}


def pairs(scores, mask):
    check(mask.shape == (96, 16) and np.all(mask.sum(1) == 4), "invalid pairs")
    out = {}
    for name, v in scores.items():
        check(v.shape == (96, 4, 8, 4) and np.isfinite(v).all(), "scores")
        out[name] = v.reshape(96, 16, 2, 4)[mask].reshape(96, 4, 2, 4)
    return out


def identity(s):
    drift = {}
    for a, b in (("joint", "base"), ("token", "ngram")):
        x, y = s[a], s[b][:, :, ::-1, :]
        delta = abs(x - y)
        drift[a] = {
            "pairs_with_drift": int(np.any(delta > 0, axis=(-2, -1)).sum()),
            "max_abs": float(delta.max()),
            "winner_changes": int((WIN(x) != WIN(y)).sum()),
        }
    return drift


def square(s, background, control=None):
    i = int(background == "BA")
    arms = list(ARMS[background])
    if control:
        name = control.split(".")[0]
        check(name in ("keep", "block") and control in CONTROLS, "invalid control")
        arms[arms.index(name)] = control
    return np.stack([s[a][:, :, i] for a in arms], axis=2)


def outcomes(square, slot):
    wins = WIN(square)
    flag = (wins == np.array([slot, slot, slot, slot ^ 1])).all(-1)
    margin = c.ordinal(square, slot)
    return wins, flag, margin, c.interaction(margin)


def analyze(scores, observed, slot):
    drift = identity(scores)
    cutoff = corners_plan.LIMITS[slot]
    natural = {k: outcomes(z, slot)[1] for k, z in observed.items()}
    check(set(natural) == {"live", "fixed"}, "missing natural layout")
    both_natural = natural["live"] & natural["fixed"]
    flags = {}
    rows = {}
    terms = {}
    rotated_flags = {}
    for bg in ARMS:
        wins, flag, m, interaction = outcomes(square(scores, bg), slot)
        flags[bg] = flag
        rows[bg] = {
            "choices": c.distribution(wins, slot),
            "margin": m.mean((0, 1)).tolist(),
            "controls": {},
        }
        terms["pattern." + bg] = flag - cutoff
        terms["pattern." + bg + ".labels"] = m[..., 2] - m[..., 3]
        terms["pattern." + bg + ".rest"] = m[..., 1] - m[..., 3]
        terms["interaction." + bg] = interaction
        for control in CONTROLS:
            _, rotated, _, other = outcomes(square(scores, bg, control), slot)
            rotated_flags[bg, control] = rotated
            rows[bg]["controls"][control] = int(rotated.sum())
            terms["pattern." + bg + "." + control] = flag.astype(float) - rotated
            terms["interaction." + bg + "." + control] = interaction - other
    same = flags["AB"] & flags["BA"]
    for (bg, control), rotated in rotated_flags.items():
        other_bg = "BA" if bg == "AB" else "AB"
        terms["pattern.same." + bg + "." + control] = same.astype(float) - (
            rotated & flags[other_bg]
        )
    overlap = same & both_natural
    terms["pattern.same"] = same - cutoff
    terms["overlap.same"] = overlap - cutoff
    check(len(terms) == 34, "term count")
    units = np.stack(list(terms.values()), axis=-1)
    check(units.shape == (96, 4, 34) and np.isfinite(units).all(), "unit shape")
    means = units.mean(1)
    panels = means.reshape(4, 24, -1).mean(1)
    lows = match_report.lower(means)
    tests = {
        k: {
            "mean": float(means[:, j].mean()),
            "panels": panels[:, j].tolist(),
            "lower": float(lows[j]),
            "passed": bool(lows[j] > 0 and panels[:, j].min() > 0),
        }
        for j, k in enumerate(terms)
    }
    return {
        "drift": drift,
        "backgrounds": rows,
        "same": int(same.sum()),
        "natural": int(both_natural.sum()),
        "overlap": int(overlap.sum()),
        "tests": tests,
    }


def decide(entries, confirmed):
    check(
        len(entries) == 2 and all(len(x["tests"]) == 34 for x in entries), "incomplete"
    )
    exact = all(
        v["pairs_with_drift"] == 0 for x in entries for v in x["drift"].values()
    )

    def ok(family, n):
        flags = [
            v["passed"]
            for x in entries
            for k, v in x["tests"].items()
            if k.startswith(family + ".")
        ]
        check(len(flags) == 2 * n, "missing comparison")
        return all(flags)

    pattern = exact and ok("pattern", 23)
    return {
        "exact": exact,
        "pattern": pattern,
        "interaction": pattern and ok("interaction", 10),
        "overlap": pattern and confirmed and ok("overlap", 1),
    }


def build():
    check(
        preflight.read(p.ROOT / "lexical-corners-plan.json") == plan.PLAN,
        "protocol drift",
    )
    primary = lex.build()
    natural = c.build()
    native = preflight.read(p.ROOT / "recombine-native.json")
    groups = {}
    for g in p.COHORTS:
        z, gold, refs = lex.prepare(g, primary["replay"])
        x, other, original, slots = c.read(g, native)
        check(
            refs == primary["groups"][g]["sources"]
            and other == natural["groups"][g]["sources"]
            and np.array_equal(gold["original"], original)
            and np.array_equal(z["base"], x["aligned-left"]["base"]),
            "different sources",
        )
        limits = {
            layout: c.partition(x, layout)["edit"] for layout in ("live", "fixed")
        }
        groups[g] = {}
        for slot in (0, 1):
            mask = slots == slot
            observed = {k: v[mask].reshape(96, 4, 4, 4) for k, v in limits.items()}
            subset = pairs(z, mask)
            for v in observed.values():
                check(
                    np.array_equal(v[:, :, [0, 3]], subset["base"]), "mixed endpoints"
                )
            groups[g][str(slot)] = analyze(subset, observed, slot)
    return {
        "protocol": lab_plan.digest(plan.PLAN),
        "primary": lab_plan.digest(primary),
        "natural": lab_plan.digest(natural),
        "original_lexical_decisions": primary["joint"],
        "groups": groups,
        "decisions": {
            s: decide([g[s] for g in groups.values()], natural["confirm"][s]["pattern"])
            for s in ("0", "1")
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), separators=(",", ":"), allow_nan=False))
