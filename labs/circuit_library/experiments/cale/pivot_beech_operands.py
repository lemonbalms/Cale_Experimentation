"""Exploratory post hoc re-pairing of the two operands before the 39th MLP product."""

import numpy as np

from experiments.cale import pivot_beech_data as data
from experiments.cale.causal_stats import check


def separate(start, delta):
    """Change only the chosen operands, reproducing the two original BF16 casts."""
    x = data.bf16(start[..., :2] + delta)
    return data.bf16(x[..., 0] * x[..., 1]) - start[..., 2]


def attribute(first, last):
    """The average of the two possible orders for replacing baseline and increment."""
    x, a = first
    y, b = last
    ff, fl = separate(x, a), separate(x, b)
    lf, ll = separate(y, a), separate(y, b)
    baseline = ((ff - lf) + (fl - ll)) / 2
    change = ((ff - fl) + (lf - ll)) / 2
    check(
        np.allclose(ff - ll, baseline + change, atol=1e-12, rtol=0), "product partition"
    )
    return {
        "ff": ff,
        "fl": fl,
        "lf": lf,
        "ll": ll,
        "base": baseline,
        "increment": change,
    }


def summarize(jobs, i):
    # Four wordings are clustered within the same 96 prompts.
    operands = []
    for j in (i, i + 1):
        x = data.read(jobs, j, "operands")[:, 1]
        y = data.read(jobs, j, "changes", "pulse", "operands")[:, 1]
        delta = y[..., :2] - x[..., :2]
        check(
            np.array_equal(separate(x, delta), y[..., 2] - x[..., 2]),
            "unchanged product endpoints",
        )
        operands.append((x, delta))
    result = attribute(*operands)
    for key, (x, delta) in zip(("first", "last"), operands, strict=True):
        a, u, _ = np.moveaxis(x, -1, 0)
        da, du = np.moveaxis(delta, -1, 0)
        fields = {
            "act": a,
            "up": u,
            "delta_act": da,
            "delta_up": du,
            "act_only": u * da,
            "up_only": a * du,
            "joint": da * du,
            "rounding": separate(x, delta) - (u * da + a * du + da * du),
        }
        result.update({key + "." + k: v for k, v in fields.items()})
    return {
        name + "." + channel: values[:, col]
        for name, values in result.items()
        for col, channel in enumerate(("58", "82"))
    }
