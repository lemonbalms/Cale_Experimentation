"""Run an untouched model shard with the preregistered 210/211 inputs."""

import sys
from pathlib import Path

import torch

from experiments.cale import lookup_native, relay_runtime
from experiments.cale import span_plan as p

if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        lookup_native.run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), spec=p)
