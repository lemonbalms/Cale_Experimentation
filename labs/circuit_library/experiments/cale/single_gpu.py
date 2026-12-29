"""Collect only the zero- or one-fusion path trials after both new cohorts qualify."""

import argparse
from pathlib import Path

import torch

from experiments.cale import lab_plan, relay_runtime
from experiments.cale import single_data as data
from experiments.cale import single_plan as p
from experiments.cale import spacing_gpu as old
from experiments.cale import span_gpu as shared
from experiments.cale.causal_stats import check


def batches(seed, job, tok, lm, spec=p):
    rows, ids, info = spec.batch_inputs(seed, tok)
    check(
        lab_plan.digest(info) == spec.INPUTS[seed]
        and all(layer.ple is None for layer in lm.layers[20:]),
        "unexpected input",
    )
    keep = data.select(rows, "path")
    check(
        len(keep) == 1920 and all(rows[i]["mask"] != 3 for i in keep),
        "intervention on excluded row",
    )
    blocks = old.native.prepare(
        lm, [rows[i] for i in keep], [ids[i] for i in keep], job
    )
    return rows, blocks, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        shared.run_study(
            **vars(cli.parse_args()),
            spec=p,
            reader=data,
            batches=batches,
            splice=old.initial,
            name="single",
        )
