"""Select layer-38 heads by factor movement only, on the existing 386 subjects."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_port as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
HEADS = tuple(range(32))
FACTORS = ("gate", "up", "product")
ARMS = ("clean", *(f"h{i}" for i in HEADS), "all", "undo")
PLAN = {
    "previous": prev.spec(),
    "heads": HEADS,
    "arms": ARMS,
    "factors": FACTORS,
    "subjects": "Discovery on 386 only. First 24 pairs of each 64-row batch. Use both J-last prompts in JB and JD for selection. Show the first cue and the reverse direction separately.",
    "intervention": "At the final answer position in layer 38 exchange one 128-value output of linear attention before out_proj. Keep the recipient injection gains. Recompute the remaining operations including expert routing. Compare all-head transfer to value-only in 386 and an involution to the native result. Check all native states on a 17-row rotation. Allow reuse only of identical non-final expert inputs, routes, weights and outputs.",
    "measure": "For postactivation gate and up at channel 241 in layer 39 and their product, d is the unmodified partner minus recipient. e is the intervened minus unmodified recipient. Sum d*e over J rows and divide by sum d^2 in each cell. Report full-vocabulary lead and J minus paired letter with no conditioning on success.",
    "rule": "For gate and up independently, rank 32 single heads by decreasing minimum signed fraction over the four cells, breaking ties by lower index. Select only the first for each. Keep the same index if they coincide. Neither answer outcomes nor product rank enter selection. No significance or separation claim from discovery.",
}


def spec():
    return {"plan": lab_plan.digest(PLAN), "index": prev.spec()["index"]}


def choose(v):
    check(len(v) == 32 and all(len(t) == 4 for t in v), "head coverage")
    return max(HEADS, key=lambda i: min(v[i]))


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
