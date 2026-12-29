"""332–335. Identify the immediate layer 34 signal across heads and physical columns."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_stride as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
LAYERS = prior.LAYERS
PAIRS = ("BT", "DR", "XY", "WZ")
SEED = 281657
FAMILY = 512
HEADS, WIDTH, TAKE = 32, 128, 4
SITES = ("v", "state", "out")
KEY = preflight.PREFIX + "34.linear_attn.out_proj.weight"
GROUPS = {"conduit": ("332", "333"), "columns": ("334", "335")}
MODES = ("off", "other", "plus", "minus", "back")
ARMS = {
    "conduit": (
        "clean",
        "rest",
        "open",
        *(s + "." + op for s in SITES for op in ("keep", "drop")),
        "post.keep",
        "post.drop",
        "turn",
        "reverse",
        "post.all",
        "repair",
        "undo",
    ),
    "columns": (
        "clean",
        "rest",
        "open",
        *(k + "." + x for k in MODES for x in ("rest", "open")),
        "native.off",
        "native.other",
        "undo",
    ),
}
REPLAY = {
    "conduit": (
        ("out.keep", "post.keep"),
        ("out.drop", "post.drop"),
        ("open", "post.all"),
        ("open", "repair"),
    ),
    "columns": (("rest", "back.rest"), ("open", "back.open")),
}


def history():
    old, seen = prior.history()
    for group in prior.PLAN["panels"]:
        for a, b in group:
            old.update((frozenset(a), frozenset(b)))
            seen.add(frozenset(a[:3]))
    check((len(old), len(seen)) == (8344, 896), "history")
    return old, seen


def samples():
    old, seen = history()
    panels = [prior.PLAN["panels"][0][:32].copy(), [], []]
    for i, pair in enumerate(PAIRS):
        rng = random.Random(SEED)
        pool = [
            t
            for t in itertools.combinations(ascii_uppercase, 3)
            if not set(pair) & set(t)
            and frozenset(t) not in seen
            and all(frozenset((*t, v)) not in old for v in pair)
        ]
        choices = rng.sample(pool, 48 if i < 2 else 64)
        for j, t in enumerate(choices):
            prefix = "".join(rng.sample(t, 3))
            panels[1 + j // 24 if j < 48 else 0].append([prefix + c for c in pair])
            seen.add(frozenset(t))
            old.update(frozenset((*t, v)) for v in pair)
    check(len(seen) == 1120 and len(old) == 8792, "reused context")
    return panels


PLAN = {
    "previous": "ff6170acdcc42b2177f975427313ebe2b7e095126c5533c2b3df59abbb17f587",
    "panels": samples(),
    "seed": SEED,
    "family": FAMILY,
    "groups": GROUPS,
    "arms": ARMS,
    "pairs": PAIRS,
    "sites": SITES,
    "take": TAKE,
    "layout": [HEADS, WIDTH],
    "layers": LAYERS,
    "key": KEY,
    "template": prior.PLAN["template"],
    "replays": REPLAY,
    "question": "Does the immediate layer 34 margin contribution under the fixed dose condition pass through a small fixed group of value heads? Does the specific orientation of their output columns matter? Separate this from needing the same columns for the unedited task.",
    "inputs": "Reuse only the older BT and DR calibration rows. XY and WZ have new calibration. Two fresh disjoint panels, 24 prefixes per contrast each, both directions and cues. Pair i is the bootstrap unit. Both studies use exactly these inputs with different remaining arms. They are paired tests, NOT four independent samples. Keep every failure.",
    "selection": "Use only 16 calibration pairs per contrast at the last cue. On unmodified calibration histories change only the post-convolution V contribution at -2 in layer 34 by the signed mean span from 328. Compare per-head squared change in V, final-query raw state read, and projected gated normalized contribution via the checkpoint output matrix. Normalize each vector of 32 energies per example, then average equally across roles, examples, and contrasts. Select four largest per site, descending with lower index breaking ties. Output top four is primary. Next four by output are a count control, not strength matched. No logit selection. Hash the weight and all variants.",
    "route": "As in 328, dose 1 at the five companion layers except for clean, native controls and undo. At 34 open adds the sixth edit, rest omits it. All edited paths take position -2 from rest immediately after layer 34. Native conditions keep the native prefix. No later read of the original layer-34 -2 change. Compare keeping each selection at the V input vs dropping it. For out, independently transplant only those heads of normalized gated final input to out_proj in either direction and the full vector into rest. Require bitwise replay after clamping the prefix, all later hidden states and all recorded scores. Reinsert removed heads from the full state. Undo original fixed writes from the checkpoint filters.",
    "equation": "With Q,K,rates and gate checked equal, predict final raw state-read change headwise by normalized query dot earlier key minus final-key overwrite, times earlier update and final decay. Compare to omitting overwrite, and ignoring decay and overwrite. No model output used to correct this formula. Report relative RMS discrepancy after BF16 and signed similarities by cohort. Require pooled relative error below .1 and lower than ignoring both effects separately in each panel to call the equation predictive for the edited last cue. No inference of independent necessity from this numerical fit.",
    "controls": "Apply the two opposite adjacent-coordinate quarter turns to the selected heads' actual post-projection increment at the final position. Match the realized BF16 length per row and enforce orthogonality by the same 326 tolerance with no exclusions. Require the 328 dose and native checks. Test cue selectivity separately from effects at the last cue.",
    "columns": "Replace the matrix only at the final row of layer 34 using checkpoint-verified BF16 copies. Zero the selected four 128-column blocks, zero the next four, or rotate the selected blocks by opposite 90-degree output rotations. Restore damaged blocks from independent checkpoint. Test each in rest and open. Clamp -2 as before. Also test the two zeroings in otherwise unmodified model. Verify all unselected blocks unchanged, rotation Gram invariance by signed permutation, full restore equality and perturbation sizes.",
    "tests": "For both roles of each panel test the open minus rest increment. At each selection test keep minus rest and open minus drop, and both above half the full increment. For out require both contrasts also above the stronger per-item rotated alternative in the corresponding direction for sufficiency (keep > both) and loss (open-drop > both controls minus rest). Compare out vs v and state, and last minus first effect separately. For columns test the full increment vs each altered increment and loss under selected zeroing vs half the full increment. Independently test native own score margin and win loss vs original, separate batch and next-four control. Causal margin and strict single winner are decided separately. A concentrated claim needs all half, control, dose, native and replay gates for out on both panels and roles. A weight claim needs this and all column increment contrasts. Repeat the previous stratified bootstrap with positive means in every letter group, 2 x 1.2M draws for continuous, exact discrete tails for twice-scaled half tests and other integers, one-sided .025/512 for the combined family. Cue and native specificity require their own evidence. No storage or modularity claim from projection damage alone.",
}


def selected(energies):
    x = np.asarray(energies)
    check(
        x.shape == (4, 3, 32)
        and np.isfinite(x).all()
        and (x >= 0).all()
        and np.allclose(x.sum(-1), 1, atol=1e-5),
        "calibration energies",
    )
    order = np.argsort(-x.mean(0), axis=-1, kind="stable")
    return {s: row[:TAKE].tolist() for s, row in zip(SITES, order, strict=True)} | {
        "other": order[-1, TAKE : 2 * TAKE].tolist()
    }


def inputs(tok):
    seq, meta = prior.prior.prior.ORDER.prepare(
        tok,
        [w for group in PLAN["panels"] for ab in group for w in ab],
        PLAN["template"],
    )
    check(len(seq) == 512 and meta["length"] == 61 and meta["cue"] == -20, "layout")
    for panel in PLAN["panels"]:
        for a, b in panel:
            for u, v in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if u[i] != v[i]] == [52], "token drift")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-reread.json").read_bytes()).hexdigest()
        == PLAN["previous"],
        "previous report",
    )
    meta = preflight.read(ROOT / "pivot-conduit-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "changed plan")
    return meta


class Study(prior.Study):
    PAIRS = PAIRS
    inputs = staticmethod(inputs)
    frozen = staticmethod(frozen)

    def __init__(self, key):
        self.key = key
        self.GROUPS = GROUPS[key]
        self.ARMS = ARMS[key]
        self.I = {k: i for i, k in enumerate(self.ARMS)}

    def samples(self):
        return PLAN["panels"]

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "input": lab_plan.digest(frozen()),
            "plan": lab_plan.digest(PLAN),
            "pairs": [g[job::3] for g in self.samples()[1:]],
            "arms": list(self.ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
