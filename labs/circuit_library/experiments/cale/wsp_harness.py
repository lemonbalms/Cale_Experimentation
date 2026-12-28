"""Selected WSP-Harness policy and statistics adapted for a packed BF16 worker.

Source: https://github.com/jpacifico/wsp-harness/blob/main/harness/wsp.py
Git blob: 1e2aa349a9122c248265f2dbaddc671f979aaf6b. Copyright (c) 2026 Jonathan Pacifico.
MIT terms in WSP-LICENSE.txt. File-backed session replaces the upstream globals.
The worker charges before executing a request, including failed requests.
"""

import json
import math
import re
import time
from pathlib import Path

from experiments.cale import full


def fail(msg):
    raise ValueError(msg)


CFG = {
    "forbidden_tensors": [r"^(?!layers\.[0-9]+\.experts\.down$)"],
    "forbid_tensor_scaling": True,
}


def get_tensor(mapping, name):
    return mapping[name]


def check_edit_allowed(new, ref_dir):
    """Rules of the configuration: forbidden tensors (regular expressions), and no edit that only multiplies a
    whole tensor by a constant."""

    for k in new:
        for pat in CFG.get("forbidden_tensors") or []:
            if re.search(pat, k):
                fail(f"Editing {k} is not allowed in this experiment (rule: {pat}).")
    if CFG.get("forbid_tensor_scaling"):
        for k, v in new.items():
            old = get_tensor(ref_dir, k).float()
            nz = old != 0
            if nz.sum() == 0:
                continue
            ratio = v.float()[nz] / old[nz]
            r0 = float(ratio.median())
            # almost every entry multiplied by the same factor (up to bfloat16 rounding), and that factor is not 1
            same = float(
                ((ratio - r0).abs() <= 0.01 * max(abs(r0), 1e-6)).float().mean()
            )
            if (
                abs(r0 - 1) > 0.01
                and same >= 0.999
                and bool((v.float()[~nz] == 0).all())
            ):
                fail(
                    f"The edit of {k} only multiplies the whole tensor by a constant ({r0:.4g}): not allowed."
                )


def mean_se(d):
    m = sum(d) / len(d)
    return m, (sum((v - m) ** 2 for v in d) / max(len(d) - 1, 1) / len(d)) ** 0.5


def paired_lengths(base, sc):
    """Length of the answers with the edit against the current weights, on the same rows: the difference in tokens
    and in the share of answers cut at the token limit, each with its standard error."""
    t, t_se = mean_se([y["n_tokens"] - x["n_tokens"] for x, y in zip(base, sc)])
    c, c_se = mean_se([int(y["cut"]) - int(x["cut"]) for x, y in zip(base, sc)])
    return {
        "tokens_diff": round(t, 1),
        "tokens_se": round(t_se, 1),
        "cut_at_max_tokens_diff_pct": round(100 * c, 2),
        "cut_se_pct": round(100 * c_se, 2),
    }


def choice_stats(base, results, resamples=2000):
    """Statistics of a choice among candidates scored on the same rows. base: the scores of the current weights;
    results: [(info, scores)]. Items are the unit: the samples of one item are not independent."""
    import random

    items = list(dict.fromkeys(x["item"] for x in base))

    def per_item(sc):
        t = dict.fromkeys(items, 0)
        for x in sc:
            t[x["item"]] += int(x["strict"])
        return t

    k = len(base) / len(items)  # samples per item
    b = per_item(base)
    cands = {i["with_edit"]: per_item(sc) for i, sc in results}
    names = sorted(cands, key=lambda n: -sum(cands[n].values()))
    first, second = names[0], names[1]
    d = [(cands[first][it] - cands[second][it]) / k for it in items]
    mean = sum(d) / len(d)
    se = (sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d)) ** 0.5
    rng = random.Random(0)
    wins, left_out = dict.fromkeys(names, 0), []
    for _ in range(resamples):
        samp = [rng.choice(items) for _ in items]
        tot = {n: sum(cands[n][it] for it in samp) for n in names}
        top = max(tot.values())
        best = rng.choice([n for n in names if tot[n] == top])
        wins[best] += 1
        inbag = set(samp)
        out = [it for it in items if it not in inbag]
        if out:
            left_out.append(sum(cands[best][it] - b[it] for it in out) / (k * len(out)))
    gain = sum(cands[first][it] - b[it] for it in items) / (k * len(items))
    return {
        "best": first,
        "second": second,
        "best_minus_second_pct": round(100 * mean, 2),
        "se_pct": round(100 * se, 2),
        "share_of_resamples_won": {n: round(wins[n] / resamples, 2) for n in names},
        "best_gain_pct": round(100 * gain, 2),
        "gain_of_the_resample_winner_on_left_out_items_pct": round(
            100 * sum(left_out) / len(left_out), 2
        )
        if left_out
        else None,
        "items_for_two_se_between_best_and_second": (
            math.ceil(len(items) * (2 * se / abs(mean)) ** 2) if mean else None
        ),
        "items": len(items),
        "resamples": resamples,
    }


class PassBook:
    def __init__(self, path: Path, plan, budget):
        self.path = path
        self.cfg = {"budget": budget}
        if not path.exists():
            self.save_state(
                {"plan": plan, "budget": budget, "runs_used": {}, "log": []}
            )
        s = self.load_state()
        if s["plan"] != plan or s["budget"] != budget:
            fail("different worker budget or run")
        if any(
            s["runs_used"].get(k, 0) != sum(r["phase"] == k for r in s["log"])
            for k in budget
        ):
            fail("inconsistent pass ledger")

    def load_state(self):
        return json.loads(self.path.read_text())

    def save_state(self, s):
        full.dump(self.path, s)

    def reserve(self, phase, operation, items):
        if phase not in self.cfg["budget"] or not 1 <= items <= 20:
            fail("invalid request")
        s = self.load_state()
        s["phase"] = phase
        self.save_state(s)
        self.take_budget()
        return self.count_run(phase, operation=operation, items=items)

    def take_budget(
        self,
    ):
        s = self.load_state()
        ph = s["phase"]
        used, limit = s["runs_used"].get(ph, 0), self.cfg["budget"].get(ph, 0)
        if limit == 0:
            fail(f'No run allowed during the "{ph}" phase.')
        if used >= limit:
            fail(
                f'Budget exhausted for the "{ph}" phase ({used}/{limit}). Finish with what you have.'
            )
        return ph

    def count_run(self, ph, **kw):
        s = self.load_state()
        s["runs_used"][ph] = s["runs_used"].get(ph, 0) + 1
        s["log"].append({"phase": ph, "at": time.time(), **kw})
        self.save_state(s)
        return self.cfg["budget"][ph] - s["runs_used"][ph]
