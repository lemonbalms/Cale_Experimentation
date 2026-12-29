"""Discover one potential mediator using panel A only. Test only that layer on B."""

from experiments.cale import causal_order as order
from experiments.cale import causal_space as space
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "layer-transfer-7"
SEED = 280045
LAYERS = tuple(range(20, 28))
ARMS = (
    "base",
    "question",
    "ignored",
    "hold",
    "send",
    *(k + str(i) for i in LAYERS for k in ("hold", "send")),
    "noop",
)
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "arms": list(ARMS),
    "source": "List-after queries in English and Korean. Change index digit or record number. Exchange positions after the index ending before first option value, after layer 19.",
    "receiver": "Option value through last token. Hold one layer's attention output at base during source transfer, or inject that layer from the source run into clean. All-layer hold and send are positive controls. Duplicate clean checked through final layer.",
    "selection": "In first 24 lists, maximize the minimum mean across English/Korean and hold/send contrasts. For hold use question minus hold-layer; for send use send-layer minus base. Subtract absolute ignored minus base per trial. Break ties by smaller layer number.",
    "test": "Only chosen layer on last 24 lists with new templates. Require positive adjusted 95% lower bounds and positive raw means in both directions for block and injection in both languages, as well as positive original separation and positive adjusted question and all-layer contrasts. If not met do not register an isolated layer.",
    "interval": "10000 bootstrap samples over 24 lists, ID and index directions averaged within list.",
}


def items():
    data = [r for r in order.items(SEED) if r["order"] == "after"]
    old = {tuple(sorted(r["options"])) for r in order.items()}
    for seed in (space.SEED, space.WIDE_SEED):
        fit, test = space.datasets(seed)
        old.update(tuple(sorted(r["options"])) for r in fit + test["english"])
    check(not any(tuple(sorted(r["options"])) in old for r in data), "list overlap")
    return data


def contract():
    return RULES | {"rows": lab_plan.digest(items())}
