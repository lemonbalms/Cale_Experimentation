"""Same four-layer intervention engine, now with two separate boundary rows."""

import torch

from experiments.cale import pivot_entrysplit as p
from experiments.cale import pivot_writebridge_gpu as w
from experiments.cale.causal_stats import check


def initial(a, donor, mode, edges, log, *, arm=None):
    check(
        a.shape == donor.shape and a.shape[1] == 64 and a[:, :61].equal(donor[:, :61]),
        "common prefix",
    )
    out = a[:, 62:].clone()
    for i, edge in enumerate(("early62", "early63")):
        if edge not in edges:
            continue
        target = donor[:, 62 + i]
        if mode in p.ENTRY:
            target, norm = w.refgpu.g.rotate(out[:, i], target)
            log["norms"].append(norm.tolist())
        out[:, i] = target
        if mode == "undo":
            out[:, i] = a[:, 62 + i]
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    w.run(
        **vars(w.port.cli.cli().parse_args()),
        p=p,
        initial=initial,
        number=806,
        tag="entrysplit",
    )
