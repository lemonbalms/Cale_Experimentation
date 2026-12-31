"""Reuse the measured Qwen4 prefix with disjoint boundary-study items."""

import torch

from experiments.cale import pivot_fjord_prefix as capture
from experiments.cale import pivot_littoral as p

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    capture.run(
        **vars(capture.port.cli.cli().parse_args()),
        design=p,
        inputs="pivot-littoral-inputs.json",
    )
