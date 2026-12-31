"""Observe the first state differences without changing the recipient."""

import torch

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_fjord_prefix as capture
from experiments.cale.causal_stats import check


class Probe:
    def __init__(self):
        self.buffer = {}
        self.rows = []
        self.n = 0

    def __call__(self, layer, row, hidden):
        check(
            (layer, row) == divmod(self.n, p.CELLS)
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 3
            and hidden.shape[:2] == (64, 64),
            "prefix order",
        )
        self.n += 1
        sub = hidden[:, p.WATCH].float()
        if row % 4 < 2:
            self.buffer[row] = sub
            return
        delta = sub - self.buffer.pop(row - 2)
        diff = delta.square().sum(-1)
        check(not diff[:, 0].any() and torch.isfinite(diff).all(), "before word")
        if layer == 0:
            check((diff[:, 1] > 0).all() and not diff[:, 2:].any(), "initial word only")
        self.rows.append(
            [
                [(v > 0).sum(0).tolist(), v.double().sum(0).tolist()]
                for v in (diff[::2], diff[1::2])
            ]
        )

    def finish(self):
        check(not self.buffer and len(self.rows) == 36 * p.CELLS // 2, "probe coverage")
        return self.rows


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    args = vars(capture.port.cli.cli().parse_args())
    part = p.shard(args["dest"])
    capture.run(**args, design=part, inputs=part.inputs, observer=Probe())
