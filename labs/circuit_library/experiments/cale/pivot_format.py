"""286--289. Factorial fixed-site token exchange and token-preserving order swaps."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_pair as p
from experiments.cale.causal_stats import check

# 0 = canonical newline first. 1 = tab for fixed, or newline second for shifted.
LAYOUTS = ("00", "01", "10", "11")
TOKENS = {
    "fixed": (("\n", (198,)), ("\t", (197,))),
    "shift": (("\n\u200b", (198, 15231)), ("\u200b\n", (15231, 198))),
}
SEEDS = {"fixed": (280841, 280849), "shift": (280853, 280879)}
GROUPS = {"fixed": ("286", "287"), "shift": ("288", "289")}


def suffix(key, code):
    (a, x), (b, y) = [TOKENS[key][int(c)] for c in code]
    text = f"<|im_end|>{a}<|im_start|>assistant{b}<think></think>"
    return text, (248046, *x, 248045, 74455, *y, 248068, 248069)


def samples(key):
    prev = p.PAST + p.panels()
    if key == "shift":
        prev += samples("fixed")
    return p.timing.f.generate(SEEDS[key], prev)


def sites(key, code):
    if key == "fixed":
        return {"first": (1,), "second": (4,), "pair": (1, 4), "rest": (0, 2, 3, 5, 6)}
    a, b = map(int, code)
    return {
        "lf": (1 + a, 5 + b),
        "space": (2 - a, 6 - b),
        "front": (1, 5),
        "back": (2, 6),
    }


def plan(key):
    edits = tuple(sites(key, "00"))
    arms = tuple(
        f"{code}.{k}"
        for code in LAYOUTS
        for k in ("clean", "post27", "early", "full", *edits)
    )
    replays = (
        ()
        if key == "fixed"
        else (
            ("00.lf", "00.front"),
            ("00.space", "00.back"),
            ("11.lf", "11.back"),
            ("11.space", "11.front"),
        )
    )
    return {
        "parent": lab_plan.digest(p.PLAN),
        "key": key,
        "groups": GROUPS[key],
        "seeds": SEEDS[key],
        "samples": samples(key),
        "arms": arms,
        "replays": replays,
        "layouts": {c: suffix(key, c) for c in LAYOUTS},
        "masks": {c: sites(key, c) for c in LAYOUTS},
        "task": "Two fresh panels. Both Korean prompts, paired endpoint directions. Same 64-row invocation across four formats and eight interventions per format. No padding. Re-encode the entire modified input. Preserve tokens outside the suffix. Report all native failures, never rerank formats.",
        "read": "For each format separately keep original and swapped prefix until exit 27, post19 reset or H3 at layer 24 recomputed on that background with the swapped source. Full restores all post-list sites of that head, each subset restores only the specified rows. Check reconstruction of full from complementary subsets before projection. Assert exact equality of duplicated shift conditions over 16 layers and at scoring.",
        "fixed": "Cross LF and TAB at both trailing slots without shifting any index. Test pair over early and full over rest within each format. Does the marginal gain from restoring both positions change when just the first or second token changes? Contrast each LF-minus-TAB difference and its reverse by summing over both settings of the other slot. Record single-slot counts descriptively. No equality inferred from a miss.",
        "shift": "Insert one zero-width space beside each newline and swap order at each boundary independently. Each suffix is nine tokens. Compare equal-cardinality LF and spacer edits. Test both signs separately within each order. In homogeneous 00, LF occupies both front slots. In 11, LF occupies both back slots. A consistent front or back advantage requires one sign in 00 and the opposite in 11. Changes alter local context as well as distance. Never identify universal absolute position or all whitespace tokens.",
        "gates": "At each wording and format require clean native gate on both directions and post27 absolute (.5 strict wins, positive target gap) plus full over early. For fixed require pair over early and full over rest. For shift require the tested subset over early and over the competing two sites. Cross-format contrasts require applicable gates, no pooling across panel or wording. For each panel 128 one-sided comparisons with exact stratified discrete or both continuous bounds using trio_stats, .025/256 per family of two panels. Require four positive 24-row strata. Fixed and shift are separate questions with disjoint samples. Each claim requires both endpoints (wins and margin) and replication on both panels.",
    }


class Study:
    ROOT = p.ROOT
    timing = p.timing

    def __init__(self, key):
        self.key = key
        self.PLAN = plan(key)
        self.GROUPS = GROUPS[key]
        self.ARMS = self.PLAN["arms"]
        self.I = {k: j for j, k in enumerate(self.ARMS)}
        self.REPLAYS = self.PLAN["replays"]

    def panels(self):
        return self.PLAN["samples"]

    def prepare(self, tok):
        seqs, metas = [], []
        for items in self.panels():
            inputs, metadata = self.timing.f.prepare_for(tok, self.PLAN, (items, items))
            for seq, m in zip(inputs, metadata["meta"], strict=True):
                rows = {}
                for word, pair in seq.items():
                    cases = []
                    for name in LAYOUTS:
                        text, ids = suffix(self.key, name)
                        edit = []
                        for u in pair:
                            check(tuple(u[-7:]) == p.prior.SUFFIX, "tail")
                            v = u[:-7] + list(ids)
                            prefix = tok.decode(
                                u[:-7],
                                skip_special_tokens=False,
                                clean_up_tokenization_spaces=False,
                            )
                            check(
                                tok.encode(prefix + text, add_special_tokens=False)
                                == v,
                                "retokenization",
                            )
                            edit.append(v)
                        cases.append(edit)
                    rows[word] = cases
                seqs.append(rows)
                metas.append(
                    {
                        **m,
                        "layout_tokens": lab_plan.digest(rows),
                        "layout_length": len(cases[0][0]),
                    }
                )
        return seqs, {"plan": lab_plan.digest(self.PLAN), "meta": metas}

    def inputs(self):
        return self.timing.f.inputs_for(
            self.key, self.PLAN, [w for w in self.panels() for _ in self.timing.PROMPTS]
        )

    def metadata(self, job):
        check(type(job) is int and 0 <= job < 3, "job")
        return {
            "job": job,
            "plan": lab_plan.digest(self.PLAN),
            "inputs": lab_plan.digest(self.inputs()),
            "words": [
                w for g in self.panels() for _ in self.timing.PROMPTS for w in g[job::3]
            ],
        }


def terms(key, data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in p.timing.METRICS.items():

                def get(c, tag, x=x, k=k, t=t):
                    return x[c + "." + tag][k][:, t]

                def gain(c, tag, get=get):
                    return get(c, tag) - get(c, "early")

                def add(name, y, absolute=False, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (
                        y,
                        0.5 if absolute and m == "wins" else 0,
                    )

                for c in LAYOUTS:
                    add(c + ".abs", get(c, "post27"), True)
                    add(c + ".full", gain(c, "full"))
                    if key == "fixed":
                        # A single paired bound on the weaker of addition and removal.
                        add(
                            c + ".pair",
                            np.minimum(
                                gain(c, "pair"), get(c, "full") - get(c, "rest")
                            ),
                        )
                    else:
                        add(
                            c + ".lf",
                            get(c, "lf") - np.maximum(get(c, "early"), get(c, "space")),
                        )
                        add(
                            c + ".space",
                            get(c, "space") - np.maximum(get(c, "early"), get(c, "lf")),
                        )
                if key == "fixed":
                    for index, name in enumerate(("first", "second")):
                        delta = sum(
                            (1 - 2 * int(c[index])) * gain(c, "pair") for c in LAYOUTS
                        )
                        add(name + ".lf", delta)
                        add(name + ".tab", -delta)
    check(len(out) == 128, "family")
    return out


def emit(key, path):
    with redirect_stdout(sys.stderr):
        _, meta = Study(key).prepare(preflight.check_tokenizer(Path(path)))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    emit(sys.argv[1], sys.argv[2])
