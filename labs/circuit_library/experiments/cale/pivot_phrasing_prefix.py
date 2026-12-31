"""Capture a four-wording shard without loading the other three into RAM."""

import torch

from experiments.cale import pivot_fjord_prefix as capture
from experiments.cale import pivot_phrasing as p

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    args = vars(capture.port.cli.cli().parse_args())
    part = p.shard(args["dest"])
    capture.run(**args, design=part, inputs=part.inputs)
