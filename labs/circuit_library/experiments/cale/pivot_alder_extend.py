"""Run the unchanged 453 interventions on each extension of the AC panel."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.cale import pivot_alder as p
from experiments.cale import pivot_oak_gpu as oak
from experiments.cale.causal_stats import check


def frozen(folder):
    meta = (folder / "calibration.json").read_bytes()
    check(hashlib.sha256(meta).hexdigest() == p.CAL, "locked calibration")
    _, _, info = oak.fit.read(folder)
    check(info == json.loads(meta), "edit not changed")


def run(dest, packed, source, folder, job, block):
    frozen(folder)
    check(block in (1, 2, 3), "extension")
    execute = oak.g.base.execute

    def apply(plan, dest, packed, source, job, key, idx, prior, operate):
        check(key == "oak" and idx == 453 and plan is oak.p, "same oak experiment")
        return execute(
            p.study(block),
            dest,
            packed,
            source,
            job,
            p.KEYS[block],
            457 + block,
            prior,
            operate,
        )

    with patch.object(oak.g.base, "execute", apply):
        oak.run(dest, packed, source, folder, job)


def cli():
    parser = argparse.ArgumentParser()
    for key in ("dest", "packed", "source", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("job", type=int, choices=range(3))
    parser.add_argument("block", type=int, choices=(1, 2, 3))
    torch.set_num_threads(2)
    return parser


if __name__ == "__main__":
    run(**vars(cli().parse_args()))
