"""Run both signed cut points under the same cap as the 199 experiments."""

import sys
from pathlib import Path

import torch

from experiments.cale import flank_plan as p
from experiments.cale import relay_runtime, tandem_gpu

if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        tandem_gpu.run(
            *map(Path, sys.argv[1:4]),
            int(sys.argv[4]),
            sys.argv[5:] == ["smoke"],
            spec=p,
        )
