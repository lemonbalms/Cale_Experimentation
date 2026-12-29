"""282/283. Select by one calibration example, test token sites and one column on new lists."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_message as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
timing = prior.timing
GROUPS = ("282", "283")
SEEDS = (280789, 280801)
PAST = prior.PRIOR + prior.panels()
SUFFIX = (248046, 198, 248045, 74455, 198, 248068, 248069)
SPELL = ("<|im_end|>", "\n", "<|im_start|>", "assistant", "\n", "<think>", "</think>")
LINES = (1, 4)
MOVED = (0, 3)
TOP = 22
NEAR = 17
NEXT = 78
ARMS = timing.ARMS[:8] + (
    "live",
    "lines",
    "others",
    "column",
    "remainder",
    "cross",
    "except",
    "rank",
    "rank.rest",
    "fixed",
    "fixed.lines",
    "fixed.column",
    "fixed.cross",
    "move",
    "plus",
    "minus",
    "zero",
    "near",
    "next",
    "reload",
    "line.repair",
    "outside",
    "clean.zero",
    "active.zero",
)
I = {k: i for i, k in enumerate(ARMS)}
REPLAYS = (("undo", "clean"), ("live", "reload"))


def spectrum():
    a = preflight.read(ROOT / "pivot-spectrum.json")
    check(
        a["plan"] == lab_plan.digest(prior.PLAN)
        and a["weight_sha256"]
        == prior.previous.prev.projection()["heads"][3]["block_sha256"],
        "source",
    )
    return a


def panels():
    return timing.f.generate(SEEDS, PAST)


def terms(data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in timing.METRICS.items():

                def v(tag, x=x, k=k, t=t):
                    return x[tag][k][:, t]

                def high(*tags, v=v):
                    return np.maximum.reduce([v(n) for n in tags])

                def put(name, z, absolute=False, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (
                        z,
                        0.5 if absolute and m == "wins" else 0,
                    )

                anchor = np.minimum(v("prefix"), v("post27"))
                put("anchor.abs", anchor, True)
                put("anchor.control", anchor - high("clean", "rot+", "rot-"))
                put("anchor.late", v("post27") - v("post19"))
                put("live", v("live") - v("post19"))
                for yes, no in (
                    ("lines", "others"),
                    ("column", "remainder"),
                    ("cross", "except"),
                ):
                    put(yes + ".gain", v(yes) - v("post19"))
                    put(yes + ".loss", v("live") - v(no))
                put("lines.control", v("lines") - high("move", "plus", "minus"))
                put("rank", v("rank") - high("rank.rest", "post19"))
                put("transfer", np.minimum(v("fixed"), v("fixed.lines")) - v("post19"))
                drop = v("live") - v("zero")
                put(
                    "weight",
                    np.minimum.reduce([v("live"), v("near"), v("next")]) - v("zero"),
                )
                put("repair", v("line.repair") - high("zero", "outside"))
                field = "native" if m == "wins" else "gap"
                damage = x["clean"][field][:, t] - x["clean.zero"][field][:, t]
                put(
                    "specific",
                    drop - np.maximum(damage, v("post27") - v("active.zero")),
                )
    check(len(out) == 128, "family")
    return out


PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "spectrum": lab_plan.digest(spectrum()),
    "selection": [LINES, MOVED, TOP, NEAR, NEXT],
    "tokens": SUFFIX,
    "spelling": SPELL,
    "groups": GROUPS,
    "samples": panels(),
    "seeds": SEEDS,
    "arms": ARMS,
    "replays": REPLAYS,
    "scope": "Select only from WXYZ prompt A geometry. No target-list activation selection. Two new disjoint panels, all directions and both Korean wordings. Row, column and intersection edits concern only the 7x128 H3 live message, added in 100 at layer 24. Lines are the top two energy sites (identical token id 198), column is top energy coordinate 22. Test keeping each subset alone against 100 and live against keeping its complement. Neither contrast establishes absolute sufficiency.",
    "controls": "Move the realized two-site output increment to the two preceding tokens, or rotate it in place by each signed 90 degree turn. Each realized norm ratio must be within .03 of unity and absolute cosine less than .03, all nonzero. Rank uses the best rank-one approximation of the signed WXYZ direction in preprojection space, not an approximation of each target's message. Test over fixed residual and post19, and fixed and fixed.lines minimum over post19. No claim that token identity alone is causal.",
    "weights": "Only live H3 open. Drop projection column 406 across all positions from a copy. Compare vs intact, closest other column by norm and second largest calibration channel. Restore from private archive globally and at either the two newline positions or all other positions. Demand exact 16-layer state recovery and stored scores for full restoration. Conditional specificity contrasts drop with the larger of losses on original correctness or 111 target choice. No unique storage claim.",
    "verdict": "Require native gate per wording plus all three directional anchors and live. Sites require gain, loss, controls and geometry. Column and intersection require gain and loss. Weight requires selective drop. Repair requires weight and line.repair over both controls. Specificity separately requires repair and differential loss. Both directional metrics must pass, replicate across both cohorts in each wording. Corrected one-sided .025/256, 128 tests per panel with exact discrete and two 1.2M continuous stratified resamples. Every block of 24 and lower bound above zero (absolute wins above .5). No pooling, answer is full-vocabulary first choice. Report raw failures.",
}


def prepare(tok):
    seqs = []
    records = []
    for w in panels():
        x, y = timing.f.prepare_for(tok, PLAN, (w, w))
        seqs.extend(x)
        records.extend(y["meta"])
    for seq in seqs:
        for pair in seq.values():
            check(all(tuple(u[-7:]) == SUFFIX for u in pair), "tail tokens")
    check(tuple(tok.decode([k]) for k in SUFFIX) == SPELL, "site types")
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": records}


def inputs():
    obj = timing.f.inputs_for(
        "sites", PLAN, [w for w in panels() for _ in timing.PROMPTS]
    )
    check(len(obj["meta"]) == 4, "metadata")
    return obj


def metadata(job):
    check(type(job) is int and 0 <= job < 3, "job")
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "words": [w for g in panels() for _ in timing.PROMPTS for w in g[job::3]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
