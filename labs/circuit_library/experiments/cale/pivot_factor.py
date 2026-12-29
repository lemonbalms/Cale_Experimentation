"""269/270. Joint causal reads by linear and full attention with matched receivers."""

import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_writer as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
edge = prior.edge
GROUPS = ("269", "270")
SEEDS = (280637, 280643)
SITES = {
    "tail": tuple(range(11, 18)),
    "seps": (1, 2, 4, 5, 7, 8, 10),
    "letters": (0, 3, 6, 9),
    "all": tuple(range(18)),
}
PATHS = {"L": edge.LINEAR, "F": edge.FULL, "LF": edge.r.LAYERS}
ARMS = edge.r.old.TAGS + tuple(
    f"{op}.{tag}.{kind}" for tag in SITES for kind in PATHS for op in ("add", "cut")
)
I = {k: i for i, k in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("add.all.LF", "post27"),
    ("cut.all.LF", "post19"),
    ("add.all.L", "cut.all.F"),
    ("add.all.F", "cut.all.L"),
)
METRICS = {"wins": "other", "gap.margin": "target_gap", "swing.margin": "swing"}


def existing():
    return [
        prior.dial.TASK.sample(),
        *edge.r.panels(),
        *prior.dial.panels(),
        *edge.panels(),
        *prior.panels(),
    ]


def generate(seeds, used):
    known = {frozenset(w) for items in used for w in items}
    out = []
    for seed in seeds:
        rng = random.Random(seed)
        group = []
        while len(group) < 96:
            w = "".join(rng.sample(prior.dial.TASK.ABC[:-4], 4))
            if frozenset(w) not in known:
                known.add(frozenset(w))
                group.append(w)
        out.append(group)
    return out


def panels():
    return generate(SEEDS, existing())


PLAN = {
    "parent": lab_plan.digest(edge.PLAN),
    "samples": panels(),
    "arms": ARMS,
    "replay": REPLAYS,
    "receivers": SITES,
    "layers": PATHS,
    "task": "Same Korean left/right prompts as 265 and 266. Exclude every old unordered four-letter set. Two independent cohorts of 96, both choices paired per list. Report all first-step vocabulary decisions. No substitutions.",
    "design": "Exchange the eight states before the first letter at exit 15 and keep the resulting post-list state at 19. At exits 19 through 27 use the same 64-row joint computation. At 20 through 27 rerun attention with the opposite source at those eight positions. Change only the designated attention outputs, preserving recipient queries. Add starts from clean pre-list states at exit 19. Cut starts from changed pre-list states. In both restore pre-list positions at exit 27. Reconstruct all-output reference and complementary routes exactly, retain undo and matched seven delimiters.",
    "factorial": "For each receiving region order cells as 00,10,01,11, meaning neither, linear, full, both active. The add background leaves other receivers closed. Cut leaves them open. Main effects average the two simple effects. Use twice that mean for integer tests. Interaction is 11 - 10 - 01 + 00. Zero does not imply equivalence. Test both signs separately, report change in strict rank, gap over best rival and fixed alternative logit difference separately. Require a consistent sign on all three metrics for a joint interaction claim. Compare tail interaction against delimiter interaction for fixed-alternative difference and wins.",
    "gates": "Require both original native gates, prefix and post27 absolute and over clean and both rotations, plus post27 over post19. Require add.tail.LF absolute, over post19, cut.tail.LF and add.seps.LF, and cut.tail.LF below post27 and cut.seps.LF on both wins and strongest-rival gap. This jointly tests the receiver family, independent of interaction. Factor effects require this family. For a claim over both directions and backgrounds require every applicable test in both cohorts. Report subgroup outcomes as such. No claims of unique mediation or equivalence.",
    "statistics": "124 preplanned one-sided tests per cohort. 0.025/256 across both. Four consecutive groups of 24 lists each. Exact discrete stratified bootstrap and two fixed 1.2M continuous draws. Require every stratum mean and corrected lower above threshold. Absolute wins >0.5 and gap >0. All paired contrasts >0. No pooling.",
}


def prepare_for(tok, plan, groups):
    seqs = []
    specs = []
    ref = preflight.read(ROOT / "pivot-edge-inputs.json")["meta"]
    for items, tasks, target in zip(groups, edge.r.prior.SPLITS, ref, strict=True):
        seq, m = prior.dial.TASK.tensors(tok, items, (tasks[1],))
        check(
            all(
                m[k] == target[k]
                for k in ("tasks", "rules", "start", "letters", "length")
            ),
            "tokens",
        )
        seqs.append(seq)
        specs.append(m)
    return seqs, {"plan": lab_plan.digest(plan), "meta": specs}


def inputs_for(name, plan, groups):
    obj = preflight.read(ROOT / f"pivot-{name}-inputs.json")
    check(obj["plan"] == lab_plan.digest(plan), "plan digest")
    for m, g in zip(obj["meta"], groups, strict=True):
        check(m["items"] == lab_plan.digest(g), "group digest")
    return obj


def metadata_for(job, name, plan, groups):
    return {
        "plan": lab_plan.digest(plan),
        "job": job,
        "inputs": lab_plan.digest(inputs_for(name, plan, groups)),
        "words": [w for items in groups for w in items[job::3]],
    }


def cells(tag, background):
    if background == "add":
        return ("post19", f"add.{tag}.L", f"add.{tag}.F", f"add.{tag}.LF")
    check(background == "cut", "background")
    return (f"cut.{tag}.LF", f"cut.{tag}.F", f"cut.{tag}.L", "post27")


def effects(x, site, bg, field):
    a, b, c, d = (x[t][field] for t in cells(site, bg))
    return {"L": b - a + d - c, "F": c - a + d - b, "interaction": d - b - c + a}


def anchors(x):
    out = {
        k: v
        for k, v in edge.r.old.terms(x).items()
        if k.startswith(("prefix.", "post27."))
    }
    for t in (0, 1):
        for m, k in (("wins", "other"), ("margin", "target_gap")):
            out[f"later.{t}.{m}"] = (x["post27"][k][:, t] - x["post19"][k][:, t], 0)
    check(len(out) == 36, "anchors")
    return out


def terms(x):
    out = anchors(x)
    for t in (0, 1):
        for m, k in (("wins", "other"), ("margin", "target_gap")):
            a = "add.tail.LF"
            b = "cut.tail.LF"
            out[f"tail.abs.{t}.{m}"] = (x[a][k][:, t], 0.5 if m == "wins" else 0)
            for u, v in (
                (a, "post19"),
                (a, b),
                (a, "add.seps.LF"),
                ("post27", b),
                ("cut.seps.LF", b),
            ):
                out[f"tail.{u}-{v}.{t}.{m}"] = (x[u][k][:, t] - x[v][k][:, t], 0)
        for bg in ("add", "cut"):
            for m, k in METRICS.items():
                z = effects(x, "tail", bg, k)
                for axis in ("L", "F"):
                    out[f"{axis}.{bg}.{t}.{m}"] = (z[axis][:, t], 0)
                for key, sign in (("positive", 1), ("negative", -1)):
                    a = z["interaction"][:, t]
                    out[f"{key}.{bg}.{t}.{m}"] = (sign * a, 0)
                    if k != "target_gap":
                        b = effects(x, "seps", bg, k)["interaction"][:, t]
                        out[f"specific_{key}.{bg}.{t}.{m}"] = (sign * (a - b), 0)
    check(len(out) == 124, "family")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare_for(
            preflight.check_tokenizer(Path(sys.argv[1])), PLAN, panels()
        )
    print(json.dumps(meta, indent=2))
