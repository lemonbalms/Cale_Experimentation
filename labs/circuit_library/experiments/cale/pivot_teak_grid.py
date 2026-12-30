"""Post hoc CUDA arithmetic check on existing, private features only."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.cale import pivot_teak_replay as ref
from experiments.cale.causal_stats import check


def run(folder):
    info = json.loads((folder / "manifest.json").read_bytes())
    ids = info["ids"]
    variants = {
        "narrow": [],
        "rows": ["--rows", 4096],
        "columns": ["--columns", *ids],
        "front": ["--columns", *range(8), "--rows", 4096],
        "original": ["--columns", *ids, "--rows", 4096],
    }
    unit = Path(__file__).with_name("pivot_teak_unit.py")
    checks = {}
    for name, flags in variants.items():
        label = "grid-" + name
        output = folder / (label + ".safetensors")
        check(not output.exists(), "fresh diagnostic")
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(unit),
                str(folder / "unit.safetensors"),
                str(folder / "x.safetensors"),
                str(output),
                "--device",
                "cuda:0",
                *map(str, flags),
            ],
            check=True,
        )
        checks[name] = ref.audit(folder, label)
    check(
        checks["narrow"]["result"] == ref.digest(folder / "cuda.safetensors"),
        "unchanged compact execution",
    )
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False))
