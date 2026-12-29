"""Original, no edits, eight masks per physical position and particle."""

import sys
from pathlib import Path

import torch

from experiments.cale import flank_screen, lookup_native, relay_runtime


def run(folder, packed, source, job):
    if folder.name.startswith("flank-201-"):
        spec = flank_screen.Screening(folder.name.split("-")[-1])
    elif folder.name.startswith("flank-repeat-"):
        from experiments.cale import flank_repeat

        spec = flank_repeat.Repeat(folder.name.split("-")[-1])
    else:
        from experiments.cale import flank_plan as spec
    lookup_native.run(folder, packed, source, job, spec=spec)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
