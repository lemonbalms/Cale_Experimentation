"""314–317. Test whether the current-position route counteracts the next one."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_plan as task
from experiments.cale import pivot_replica as prompts
from experiments.cale import pivot_sites as sites
from experiments.cale import pivot_splice as prev
from experiments.cale.causal_stats import check

ROOT = task.ROOT
LINEAR = prev.LINEAR
GROUPS = {"fork": ("314", "315"), "crossread": ("316", "317")}
SEEDS = {"fork": (281381, 281419), "crossread": (281423, 281459)}
PAST = prev.PAST + prev.Study().panels()
FORMATS = {
    "fork": tuple(a[1] for a in prompts.SPLITS),
    "crossread": (task.TASKS[2], task.TASKS[0]),
}
MODE = ("last", "free")
SITES = {"three": (-3,), "two": (-2,), "both": (-3, -2)}
OP = ("swap", "cut", "move", "rotate", "restore")
ARMS = (
    "clean",
    *(f"{mode}.{site}.{op}" for mode in MODE for site in SITES for op in OP),
    "full",
)
I = {tag: i for i, tag in enumerate(ARMS)}
REPLAYS = tuple((tag, "clean") for tag in ARMS if tag.endswith(".restore"))
FAMILY = 2048


def panels(key):
    past = PAST if key == "fork" else PAST + panels("fork")
    return prev.rank.p.timing.f.generate(SEEDS[key], past)


def plan(key):
    parent = prev.plan() if key == "fork" else plan("fork")
    return {
        "parent": lab_plan.digest(parent),
        "key": key,
        "groups": GROUPS[key],
        "seeds": SEEDS[key],
        "samples": panels(key),
        "templates": FORMATS[key],
        "arms": ARMS,
        "replays": REPLAYS,
        "layers": LINEAR,
        "question": "Is a change at -3 carried forward by the -2 value write, suppressed by -3 itself, or explained by the frozen history? Run identical probes on Korean A/B then English first/last and Python index 0/3, without a fitted sender or a task-specific site.",
        "prediction": "Predict selective opposite transfer through -2 with last-only. Test persistence when history evolves, and attenuation when -3 also changes. Expect a negative swap interaction where attenuation is genuine. Also test deletion and joint loss. Count contrary effects and failed native gates.",
        "design": "Start every arm from native through layer 31. For each linear filter replace only its current prefilter V at -3 by the opposite instruction's clean V for this list. Take postactivation V at -3 (lag 0), -2 (lag 1), both, or all (descriptive full). In cut replace those sites with results using a checkpoint copy excluding the corresponding lag in V only. Independently verify their equality to setting prefilter V at -3 to zero. In last let only the last position evolve by restoring earlier positions to clean after each layer, in free let the entire run evolve. The last-only MLP executes before restoring history. All QK inputs and remaining V sites within each filter call are untouched.",
        "controls": "For swap, move the same local prefilter donor-minus-current difference to -4. Match the resulting postactivation V change at each selected destination to the real swap arm length for the same mode, layer, site, item and side. The other control rotates that swap change by 90 degrees in channel pairs. Use three BF16 radial candidates per item with no output labels. Record all sizes and require positive lengths, ratio within 3 percent and absolute rotation cosine below .03. Require exact post-activation and downstream restoration for independent restore arms that install the selected swap then revert only those sites using reloaded weights. No response filtering.",
        "tests": "Per native loss and opposite gain, mode, direction, template and metric: swap, swap over better control, and cut for each destination; for swap and cut compare two vs three, both directions of both vs each single, both signs of interaction (both minus singles plus clean). Also compare free and last in both directions per site for swap and cut. 58 x 2 targets x 2 sides x 2 prompts x 2 metrics=928 per cohort. Require four positive strata, strict wins and strongest alternative margins, .025/2048 one-sided in each phase, exact discrete tails and both 1.2M continuous draws. All 96 lists per prompt. Both native directions or no claim.",
        "claims": "Selective transfer requires dose, recovery and swap and matched tests for both targets. Antagonism requires selective two, two over both and negative interaction for both targets. A reliable joint cut effect requires original loss and joint loss over both single cuts; it is not a matched deletion. Test free vs last explicitly, no invariance from a null. Report each task separately and require both independent cohorts. Shared claims require all named tasks in the same mode and direction. No training, independent storage or broad coding claim.",
    }


class Study(prev.Study):
    ARMS = ARMS
    I = I

    def __init__(self, key="fork"):
        super().__init__()
        self.key = key
        self.PLAN = plan(key)
        self.GROUPS = GROUPS[key]
        self.REPLAYS = REPLAYS
        self.FINAL_ONLY = ()

    def prepare(self, tok):
        seqs = []
        meta = []
        for w in self.panels():
            for template in FORMATS[self.key]:
                x, m = task.tensors(tok, w, (template,))
                check(
                    m["letters"] == list(range(32, 58))
                    and all(
                        tuple(u[-7:]) == sites.SUFFIX and len(u) == m["start"][0] + 18
                        for pair in x.values()
                        for u in pair
                    ),
                    "unaligned rows",
                )
                seqs.append(x)
                meta.append(m)
        return seqs, {"plan": lab_plan.digest(self.PLAN), "meta": meta}


def freeze(key):
    with redirect_stdout(sys.stderr):
        _, meta = Study(key).prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    freeze("fork")
