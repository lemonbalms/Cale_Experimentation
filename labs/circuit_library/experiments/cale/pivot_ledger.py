"""Discovery only. Replay individual PLE, attention and MLP writes into the final gate."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_ferry as f
from experiments.cale.causal_stats import check

ROOT = f.ROOT
WRITES = tuple(
    f"{i}.{kind}"
    for i in range(40)
    for kind in (("ple", "attention", "mlp") if i == 1 else ("attention", "mlp"))
)[:-1]
PLAN = {
    "prior": f.spec(),
    "writes": WRITES,
    "screen": "Discovery only on the rows of study 384 with their original order. Recheck clean logits against 384, capture actual last-position residual injections including gains and certify exact BF16 operand replay at every step. Swap just one write between paired prompts. Keep later writes constant. Recompute the layer 39 MLP input through its own normalization and mixing. Recompute post-activation gate 241 on the full 4096-row GEMM grid. Restore every clean and all-donor operand to reference before scoring.",
    "choice": "For each of the four panel and last-cue J cells, divide summed directed gate change times the clean donor difference by summed squared donor difference. Rank all 80 writes by the minimum of the four ratios, descending, breaking ties by earlier write. Reserve the first candidate only. Report first cue, both partner directions, total displacement and negative effects. Do not interpret a ranking as a confirmed path.",
}


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": f.spec()["index"],
        "rows": f.spec()["pairs"],
    }


def best(table):
    check(set(table) == set(WRITES), "write inventory")
    return min(WRITES, key=lambda k: -min(table[k]))


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
