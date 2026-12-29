"""A secondary test of the ordinal letter favored by a two-position intervention."""

import json

import numpy as np

from experiments.cale import lab_plan, match_report, preflight
from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale import recombine_report as primary
from experiments.cale.causal_stats import check

PLAN = {
    "when": "After exploring 208a. Before reading 208b interventions or generating 209 interventions. The existing primary tests stand regardless of this result.",
    "exploration": "Of 192 first-slot A receivers in 208a, 2 select B after cross edit. For first-slot B, 190 select A. The early pair shows the largest excess of slot-index choices relative to natural relabelling.",
    "unit": "All 32 receivers in a list. s is the zero-based physical slot containing the queried number. Canonical means choosing letter ABCD[s] even when that slot bears another letter. Pair by flipping the queried pair within the same eight prompts. Each side, slot and letter orientation is balanced within each list.",
    "metrics": "Canonical logit minus its within-pair rival and unique canonical win (0 for ties or any other winner). The exact one-pair native peer is a permutation within each list and side, so the two canonical means must equal the base means before intervention.",
    "primary": "In 209, on the early pair, the canonical mean after queried-pair edit exceeds the one-pair native reference, each edit rotation, cue-only same-site edit and other-pair edit. Separately require edit excess over the native reference to be greater on the early pair than on the late pair. Both donors cross and aligned, both live and fixed, both metrics.",
    "path": "Only after the primary decision passes, require on the early pair both edit and keep above block, and keep above its two 24-layer rotations. These comparisons do not certify exact recovery or identify a unique path.",
    "decision": "208a is discovery. Show 208b and each 24-list panel separately. Only 209 (96 lists) counts for confirmation. Require all four 209 panel means and paired 100000-draw stratified lower bounds > 0 at 0.025/1024. Report every comparison including failures. No exclusion based on native or edited performance.",
    "limits": "Canonical letter, absolute position, order, and the bracket token remain confounded. This does not establish a learned alphabetical rule, its origin in weights or evidence outside this template.",
}
LAYOUTS = ("live", "fixed")
FAMILIES = {"order": 5, "placement": 1, "path": 4}


def metrics(z, slots):
    check(z.shape == (*slots.shape, 4) and np.isfinite(z).all(), "scores")

    def at(k):
        return np.take_along_axis(z, k[..., None], axis=-1)[..., 0]

    return {
        "margin": at(slots) - at(slots ^ 1),
        "choice": (d.WIN(z) == slots).astype(float),
    }


def paired_means(value, slots):
    check(slots.shape == value.shape and slots.shape[1:] == (4, 8), "dimensions")
    return np.stack(
        [value[slots // 2 == side].reshape(len(value), 16).mean(1) for side in (0, 1)],
        axis=1,
    )


def contrasts(samples, slots, gold):
    y = gold["original"]
    check(slots.shape == y.shape and np.all((slots // 2) == (y // 2)), "target side")
    for s in range(4):
        for letter in (s, s ^ 1):
            check(
                np.all(((slots == s) & (y == letter)).sum((1, 2)) == 4),
                "unbalanced list",
            )
    for site in p.SIDES:
        use = slots // 2 == p.SIDES.index(site)
        ix = np.arange(8) ^ (1 << p.SIDES.index(site))
        check(
            np.all((slots == slots[..., ix]) & ((y[..., ix] == (y ^ 1)) == use)),
            "peer changed slot",
        )
    ref = samples["queried.reference"]
    means = {
        name: {k: paired_means(v, slots) for k, v in metrics(z, slots).items()}
        for name, z in samples.items()
    }
    check(
        np.array_equal(
            ref,
            primary.combine(
                primary.reference(samples["base"], "left"),
                primary.reference(samples["base"], "right"),
                slots < 2,
            ),
        ),
        "wrong native peer",
    )
    out = {}
    counts = {}
    for donor in primary.CHANGED:
        prefix = "queried." + donor + "."
        w = d.WIN(samples[prefix + "edit"])
        counts[donor] = []
        for s in range(4):
            for letter in (s, s ^ 1):
                mask = (slots == s) & (y == letter)
                counts[donor].append(
                    {
                        "slot": s,
                        "letter": letter,
                        "total": int(mask.sum()),
                        "choices": np.bincount(w[mask], minlength=5).tolist(),
                    }
                )
        for metric in ("margin", "choice"):
            original = means["base"][metric]
            peer = means["queried.reference"][metric]
            check(
                np.allclose(original, peer, atol=1e-10, rtol=0), "unbalanced reference"
            )

            def value(name, prefix=prefix, metric=metric):
                return means[prefix + name][metric]

            edit = value("edit")
            keep = value("keep")
            block = value("block")

            def add(label, diff, donor=donor, metric=metric):
                out[f"{label}.{donor}.{metric}"] = diff

            for arm, ctrl in (
                ("peer", peer),
                ("n0", value("edit.n0")),
                ("n1", value("edit.n1")),
                ("cue", means["queried.cue.edit"][metric]),
                ("other", means["other." + donor + ".edit"][metric]),
            ):
                add("order." + arm, (edit - ctrl)[:, 0])
            add("placement.early_late", (edit - peer)[:, 0] - (edit - peer)[:, 1])
            add("path.edit.block", (edit - block)[:, 0])
            for arm in ("block", "keep.n0", "keep.n1"):
                add("path.keep." + arm, (keep - value(arm))[:, 0])
    return out, counts


def summarize(units, confirm):
    mat = np.stack(list(units.values()), axis=1)
    check(len(mat) in (48, 96) and np.isfinite(mat).all(), "input")
    check(not confirm or len(mat) == 96, "confirmation cohort")
    panels = mat.reshape(-1, 24, len(units)).mean(1)
    low = match_report.lower(mat) if confirm else None
    result = {}
    for i, name in enumerate(units):
        result[name] = {
            "panels": panels[:, i].tolist(),
            "mean": float(mat[:, i].mean()),
        }
        if confirm:
            result[name].update(
                lower=float(low[i]), passed=bool(low[i] > 0 and panels[:, i].min() > 0)
            )
    return result


def half(seed):
    rows, _, _, pred = d.source(seed)
    y = np.array(pred["original"]).reshape(48, 4, 8)
    slots = np.array([row["slot"] for row in rows]).reshape(y.shape)
    trials, refs = {}, {}
    for mode in p.MODES:
        trials[mode], refs[mode] = d.half(seed, mode)
    terms, counts = {}, {}
    for layout in LAYOUTS:
        samples = primary.partition(trials, layout, y)
        v, counts[layout] = contrasts(samples, slots, {"original": y})
        terms.update({k + "." + layout: z for k, z in v.items()})
    return terms, {"seed": seed, "trials": lab_plan.digest(refs), "counts": counts}


def decision(stats):
    result = {}
    for family, count in FAMILIES.items():
        rows = [v for k, v in stats.items() if k.startswith(family + ".")]
        check(len(rows) == 8 * count, "incomplete comparisons")
        result[family] = all(r["passed"] for r in rows)
    result["mediated_order"] = (
        result["order"] and result["placement"] and result["path"]
    )
    return result


def build():
    check(
        preflight.read(p.ROOT / "recombine-order-plan.json") == PLAN, "changed protocol"
    )
    groups = {}
    for group, seeds in p.COHORTS.items():
        a, b = [half(seed) for seed in seeds]
        stats = summarize(
            {k: np.concatenate((v, b[0][k])) for k, v in a[0].items()}, group == "209"
        )
        groups[group] = {"halves": [a[1], b[1]], "tests": stats}
    return {
        "plan": lab_plan.digest(PLAN),
        "groups": groups,
        "confirm": decision(groups["209"]["tests"]),
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, indent=2))
