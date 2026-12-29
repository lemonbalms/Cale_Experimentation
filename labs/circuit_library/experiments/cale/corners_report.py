"""A two-factor experiment reconstructed only where the causal prefix audit permits it."""

import json
import sys
from collections import Counter

import numpy as np

from experiments.cale import corners_plan as plan
from experiments.cale import lab_plan, match_data, match_report, preflight
from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check

MODES = ("aligned-left", "aligned-right", "cue-left")
LABELS = "ABCD="
FAMILIES = {"pattern": 8, "interaction": 5, "path": 6}


def verify_lengths(lengths):
    """Reverse swaps and flips of the later letters must preserve both displacements."""
    a = np.array(lengths, dtype=float)
    check(
        a.shape == (64, 8, 2) and np.isfinite(a).all() and np.all(a > 0),
        "displacements",
    )
    for bit in (1, 2):
        check(
            np.array_equal(a, a[:, np.arange(8) ^ bit]),
            "asymmetric or late-dependent edit",
        )


def design(group):
    blocks = []
    for seed in p.COHORTS[group]:
        rows = p.generate(seed)
        for i in range(0, len(rows), 2):
            a, b = rows[i : i + 2]
            donor = rows[i ^ 3]
            check(
                a["letters"][:2] == "AB"
                and b["letters"][:2] == "BA"
                and a["letters"][2:] == b["letters"][2:]
                and donor["letters"][:2] == b["letters"][:2]
                and all(
                    a[k] == b[k] == donor[k]
                    for k in ("question", "cue", "options", "list", "slot", "layout")
                ),
                "pair not matched",
            )
            blocks.append(a["slot"])
    slot = np.asarray(blocks).reshape(96, 16)
    for s in range(4):
        check(np.all((slot == s).sum(1) == 4), "slot balance")
    return slot


def read(group, native):
    base, hashes, gold = d.original(group)
    check(
        native[group]["pass"] and native[group]["references"] == hashes,
        "unverified originals",
    )
    trials, refs = {}, {}
    for mode in MODES:
        trials[mode], refs[mode] = d.gather(group, mode, hashes)
        check(np.array_equal(base, trials[mode]["base"]), "baseline drift")
    for h, seed in enumerate(p.COHORTS[group]):
        for j in range(3):
            trial = preflight.read(
                p.ROOT / p.SEEDS[seed] / f"trial-aligned-left-{j}.json"
            )
            check(
                lab_plan.digest(trial) == refs["aligned-left"][3 * h + j]["trial"],
                "changed aligned edit",
            )
            verify_lengths([b["edit"]["length"] for b in trial["logs"]])
    return trials, refs, gold["original"], design(group)


def square(base, changed):
    """00 and 11 from the two originals. 10 and 01 from their reciprocal edits."""
    check(base.shape == changed.shape == (*d.SHAPE, 4), "corner shape")
    a, b = (v.reshape(96, 16, 2, 4) for v in (base, changed))
    return np.stack((a[:, :, 0], b[:, :, 0], b[:, :, 1], a[:, :, 1]), axis=2)


def partition(trials, layout):
    a, t, c = (trials[k] for k in MODES)
    base = a["base"]
    result = {}
    for arm in plan.ARMS:
        x = (
            c[match_data.key(layout, "edit")]
            if arm == "cue"
            else a[match_data.key(layout, arm)]
        )
        check(np.isfinite(x).all(), "invalid scores")
        result[arm] = square(base, x)
    check(
        np.array_equal(
            result["other"], square(base, t[match_data.key(layout, "edit")])
        ),
        "unmatched other edit",
    )
    check(
        np.array_equal(result["rescue"], result["edit"])
        and np.array_equal(result["revert"], square(base, base)),
        "inexact replay",
    )
    return result


def distribution(wins, c):
    other = c ^ 1
    valid = (wins[..., 0] == c) & (wins[..., 3] == other)
    check(
        wins.shape == (96, 4, 4) and np.all((wins >= 0) & (wins <= 4)), "winner shape"
    )
    table = Counter("".join(LABELS[v] for v in row) for row in wins.reshape(-1, 4))
    f = {}
    for name, x, y in (
        ("both_needed", c, c),
        ("labels_only", other, c),
        ("rest_only", c, other),
        ("either", other, other),
    ):
        f[name] = int((valid & (wins[..., 1] == x) & (wins[..., 2] == y)).sum())
    return {
        "total": int(valid.size),
        "native_pair": int(valid.sum()),
        "named": f,
        "unclassified": int(valid.size - sum(f.values())),
        "histogram": dict(sorted(table.items())),
    }


def ordinal(x, slot):
    return x[..., slot] - x[..., slot ^ 1]


def interaction(m):
    return m[..., 1] + m[..., 2] - m[..., 0] - m[..., 3]


def analyze(states, slot, s, late):
    check(s in (0, 1) and slot.shape == (96, 16) and late.shape == (96, 8), "design")
    mask = slot == s
    check(np.all(mask.sum(1) == 4), "slot count")
    parts = {k: x[mask].reshape(96, 4, 4, 4) for k, x in states.items()}
    wins = {k: d.WIN(x) for k, x in parts.items()}
    truth = np.array([s, s, s, s ^ 1])
    rest = np.array([s, s, s ^ 1, s ^ 1])
    both = {k: np.all(w == truth, axis=-1) for k, w in wins.items()}
    recovery = {k: np.all(w == rest, axis=-1) for k, w in wins.items()}
    margins = {k: ordinal(x, s) for k, x in parts.items()}
    m = margins["edit"]
    extra = interaction(m)

    def through(block="block", keep="keep"):
        return both["edit"] & recovery[block] & both[keep]

    def mean(x):
        return x.mean(axis=1)

    rate = mean(both["edit"])
    route = mean(through())
    cutoff = plan.LIMITS[s]
    tests = {
        "pattern.rate": rate - cutoff,
        "pattern.labels_necessary": mean(m[..., 2] - m[..., 3]),
        "pattern.rest_necessary": mean(m[..., 1] - m[..., 3]),
        "pattern.late_preserved": mean(late) - 0.90,
        "interaction.signed": mean(extra),
        "path.rate": route - cutoff,
    }
    for control in plan.CONTROL:
        tests["pattern." + control] = rate - mean(both[control])
        tests["interaction." + control] = mean(extra - interaction(margins[control]))
    for name in ("keep.n0", "keep.n1"):
        tests["path." + name] = route - mean(through(keep=name))
    for name in ("block.n0", "block.n1", "near"):
        tests["path." + name] = route - mean(through(block=name))
    # A descriptive per-pair diagnostic. Predict the missing full logit vector from
    # the other three corners under additivity, including ties and both distractors.
    z = parts["edit"]
    guess = z[:, :, 1] + z[:, :, 2] - z[:, :, 0]
    predicted = d.WIN(guess)
    target = wins["edit"][:, :, 3]
    joint = both["edit"]
    details = {
        "outcomes": {k: distribution(w, s) for k, w in wins.items()},
        "mean_margin": {k: v.mean((0, 1)).tolist() for k, v in margins.items()},
        "both_block_keep": int(through().sum()),
        "conditional": [
            float(v.mean())
            for v in (
                m[..., 0] - m[..., 1],
                m[..., 2] - m[..., 3],
                m[..., 0] - m[..., 2],
                m[..., 1] - m[..., 3],
            )
        ],
        "interaction": float(extra.mean()),
        "additive_prediction": {
            "all_disagree": int((predicted != target).sum()),
            "joint_disagree": int((joint & (predicted != target)).sum()),
            "joint_canonical": int((joint & (predicted == s)).sum()),
            "joint_tie": int((joint & (predicted == 4)).sum()),
            "joint_correct": int((joint & (predicted == target)).sum()),
        },
        "late_preserved": int(late.sum()),
        "late_count": int(late.size),
    }
    return details, tests


def statistics(terms, confirm):
    for family, n in FAMILIES.items():
        check(sum(k.startswith(family + ".") for k in terms) == n, "missing tests")
    values = np.stack(list(terms.values()), axis=1)
    check(
        values.shape == (96, sum(FAMILIES.values())) and np.isfinite(values).all(),
        "list tests",
    )
    means = values.mean(0)
    panels = values.reshape(4, 24, -1).mean(1)
    lower = match_report.lower(values) if confirm else None
    rows = {}
    for i, k in enumerate(terms):
        rows[k] = {"mean": float(means[i]), "panels": panels[:, i].tolist()}
        if confirm:
            rows[k].update(
                lower=float(lower[i]),
                passed=bool(lower[i] > 0 and panels[:, i].min() > 0),
            )
    return rows


def assess(trials, gold, slot, layout, confirm):
    states = partition(trials, layout)
    target = gold.reshape(96, 16, 2)
    check(
        np.array_equal(target[:, :, 0][slot < 2], slot[slot < 2])
        and np.array_equal(target[:, :, 1][slot < 2], slot[slot < 2] ^ 1),
        "wrong early pair",
    )
    check(
        np.array_equal(target[:, :, 0][slot >= 2], target[:, :, 1][slot >= 2])
        and np.all(target[:, :, 0][slot >= 2] >= 2),
        "wrong late pair",
    )
    late_y = target[:, :, 0][slot >= 2].reshape(96, 8)
    late_z = states["edit"][slot >= 2].reshape(96, 8, 4, 4)
    late = (d.WIN(late_z) == late_y[..., None]).all(axis=2)
    output = {}
    for s in (0, 1):
        results, terms = analyze(states, slot, s, late)
        output[str(s)] = results | {"tests": statistics(terms, confirm)}
    return output


def decide(layouts, slot):
    flags = {}
    for family, count in FAMILIES.items():
        vals = [
            t["passed"]
            for l in ("live", "fixed")
            for k, t in layouts[l][str(slot)]["tests"].items()
            if k.startswith(family + ".")
        ]
        check(len(vals) == 2 * count, "decision")
        flags[family] = all(vals)
    return {
        "pattern": flags["pattern"],
        "nonadditive": flags["pattern"] and flags["interaction"],
        "mediated": flags["pattern"] and flags["path"],
    }


def build(first_only=False):
    check(plan.PLAN == preflight.read(p.ROOT / "corners-plan.json"), "plan changed")
    native = preflight.read(p.ROOT / "recombine-native.json")
    check(
        lab_plan.digest(native) == plan.PLAN["native"] and native == d.native(),
        "different baseline",
    )
    results = {}
    for group in ("208",) if first_only else ("208", "209"):
        trials, refs, gold, slot = read(group, native)
        results[group] = {
            "sources": refs,
            "layouts": {
                l: assess(trials, gold, slot, l, group == "209") for l in plan.PANELS
            },
        }
    output = {
        "protocol": lab_plan.digest(plan.PLAN),
        "alpha": match_report.CUTOFF,
        "groups": results,
    }
    if not first_only:
        output["confirm"] = {
            str(s): decide(results["209"]["layouts"], s) for s in (0, 1)
        }
    return output


if __name__ == "__main__":
    check(sys.argv[1:] in ([], ["--discovery"]), "expected optional --discovery")
    print(json.dumps(build(bool(sys.argv[1:])), separators=(",", ":"), allow_nan=False))
