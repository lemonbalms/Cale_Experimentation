"""280/281. Does one stored H3 direction transfer between lists and Korean phrasings?"""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_branch as previous
from experiments.cale.causal_stats import check

ROOT = previous.ROOT
timing = previous.timing
GROUPS = ("280", "281")
SEEDS = (280751, 280769)
CALIBRATE = "WXYZ"
PRIOR = previous.PREVIOUS + previous.panels()
ARMS = timing.ARMS[:8] + (
    "live",
    "parallel",
    "residual",
    "rejoin",
    "fixed",
    "reverse",
    "plus",
    "minus",
    "half",
    "extra",
    "double",
    "mean",
    "deviation",
    "flip",
    "last",
    "other6",
    "clean.one",
    "clean.rev1",
    "clean.plus1",
    "clean.minus1",
    "clean.two",
    "clean.rev2",
    "clean.plus2",
    "clean.minus2",
)
I = {k: j for j, k in enumerate(ARMS)}
REPLAYS = (("undo", "clean"), ("rejoin", "live"))
ROT = ((5, 12, 14), (0, 24, 26), (0, 28, 30))


def panels():
    return timing.f.generate(SEEDS, PRIOR)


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
                put("remove", v("live") - v("residual"))
                put("parallel", v("parallel") - high("residual", "post19"))
                put("fixed.abs", v("fixed"), True)
                put(
                    "fixed.direction",
                    v("fixed") - high("post19", "reverse", "plus", "minus"),
                )
                put("fixed.half", v("fixed") - v("half"))
                put("fixed.order", v("fixed") - v("flip"))
                put("fixed.mean", v("mean") - high("deviation", "post19"))
                put("fixed.last", v("last") - high("other6", "post19"))
                for suffix, key in (("1", "one"), ("2", "two")):
                    signal = v("clean." + key)
                    put("clean." + key + ".abs", signal, True)
                    put(
                        "clean." + key + ".control",
                        signal
                        - high(
                            "clean",
                            *("clean." + q + suffix for q in ("rev", "plus", "minus")),
                        ),
                    )
    check(len(out) == 128, "family")
    return out


PLAN = {
    "parent": lab_plan.digest(previous.PLAN),
    "groups": GROUPS,
    "samples": panels(),
    "seeds": SEEDS,
    "arms": ARMS,
    "replays": REPLAYS,
    "rotations": ROT,
    "feature": "Layer 24 linear attention H3, before projection, columns [384,512) at the seven trailing sites. At 100 rerun with the eight exchanged pre-list inputs. The live increment is alternate minus original. Compute one template A WXYZ direction D from half the difference of the left-to-right and right-to-left live increments. One 7x128 float64 matrix reloaded from a private file per job. Same hash required across jobs. No other fitting. No calibration outcomes in the sample.",
    "design": "Two fresh panels with both Korean wordings. Retain native misses. Arms live through other6 use the 100 recipient. Parallel and residual split the live increment in the Euclidean preprojection metric along D. Their sum must reconstruct live before and after the network. Fixed edits add D for a prescribed right turn and -D for left. Calibrated sign comes from the requested destination. No recipient-specific donor values in fixed edits. Anchor rows, live diagnostics and fixed rows share one batch. Transfer across wording is A calibration to B. No standalone skill claim.",
    "controls": "Dose 0.5,1,1.5,2. Reverse sign and two opposite quarter-turns of the realized fixed output increment. At the preprojection input also compare reversing seven positions, mean repeated across sites, centered deviation, last only, other six. Only order preserves preprojection norm. Clean one and two use original unexchanged states without E and the same signed D and 2D, each with its own reverse and two postprojection rotations. Require nonzero and each rotation norm ratio within 3 percent, absolute cosine below 0.03. Record preprojection alignment and postprojection controls separately.",
    "verdict": "Native gate per wording, both original directions. Anchor and live gain required for 100 claims. Test separate removal and parallel gain. Fixed steering requires direction test including rotations. Absolute separate. Order, half, mean and last are conditional. Clean test requires native only and matched controls at its own scale. Absolute separate. No dose selection. Report 1.5 and 2 on 100 as diagnostics. A high cosine alone is not a causal effect.",
    "statistics": "All claims require both strict full-vocabulary first-token wins and gap over strongest competitor. Require four blocks of 24 and stratified corrected lower above 0 for every difference and absolute gap, above 0.5 for absolute wins. 128 tests per panel at one-sided .025/256. Exact integer and two 1.2M continuous bootstrap runs. Require both panels separately and both wordings for cross-template claims.",
}


def prepare(tok):
    seqs = []
    records = []
    for w in panels():
        x, y = timing.f.prepare_for(tok, PLAN, (w, w))
        seqs.extend(x)
        records.extend(y["meta"])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": records}


def inputs():
    obj = timing.f.inputs_for(
        "message", PLAN, [w for w in panels() for _ in timing.PROMPTS]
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
