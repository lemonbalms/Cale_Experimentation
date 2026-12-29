"""Original raw BF16 reference, no interventions."""

import sys
from pathlib import Path

import torch

from experiments.cale import lookup_native, relay_runtime
from experiments.cale import match_plan as p

if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        lookup_native.run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), spec=p)
