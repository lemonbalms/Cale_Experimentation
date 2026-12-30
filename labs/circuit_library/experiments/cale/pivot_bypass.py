"""Screen the paths outside channel 241 on the unchanged 391 prompts."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_bilinear as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
WRITES = ("attention38", "mlp38", "attention39", "mlp39")
PARTS = ("routed", "shared", "mix", "gain")
CODES = tuple(range(16))
PINS = (0, 1)
INDICES = (1, 3)
FRAMES = prev.prev.LABELS
PANELS = prev.PANELS
PLAN = {
    "prior": prev.spec(),
    "writes": WRITES,
    "parts": PARTS,
    "pins": PINS,
    "codes": CODES,
    "subjects": "Reuse exactly 391 with its worker assignments. Native and head-5 scores plus both crossed product backgrounds must reproduce all recorded next-token scores. No claim of replication on these rows.",
    "operation": "Exchange head 5 in layer 38, restoring by double exchange and checking all other positions. Collect natural downstream writes. Clamp the final shared expert product 241 before down projection, first to original then to changed. Reconstruct all 16 combinations of clean and changed writes with exact BF16 addition order. A set bit takes the actual addend from the changed run, without recomputing other addends. Include both endpoints under both pins. Verify native and restored states and 17-place rotation for all layers.",
    "components": "With all other writes held original or all held changed, split each MLP write into routed output, shared output before its scalar gate, mixing logit and four injection gains. Reconstruct every combination including endpoint equality. The shared output at 39 always uses the fixed 241 scalar. Full-vocabulary scores. For each four-player cube distribute the joint loss by the average over all orders, and report interactions as joint minus sum of single losses.",
    "selection": "First select one of four writes by its largest minimum mean loss among J last stems for both panels, both wordings, both pins, both requested lead and J minus partner, and both single insertion and single restoration (32 values). For an MLP also nominate one part by the same rule over that part's single insertion into the all-original background and restoration into the all-changed background. Ties by smallest index. Report first cues, partner and strict wins separately. Freeze the winning location even if the minimum is nonpositive. Test on disjoint pairs next.",
}


def codes():
    for pin in PINS:
        for bits in CODES:
            yield f"{pin}.{bits}", (pin, bits, None, None)
        for i in INDICES:
            for source in PINS:
                for choice in range(1, 15):
                    yield (
                        f"{pin}.{source * 15}.{i}.{choice}",
                        (pin, source * 15, i, choice),
                    )


def best(rows):
    check(len(rows) == 4 and all(len(x) == 32 for x in rows), "selection coverage")
    return max(range(4), key=lambda i: min(rows[i]))


def spec():
    return {"plan": lab_plan.digest(PLAN), "index": prev.spec()["index"]}


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
