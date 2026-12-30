"""Reread the edited outputs under the comparison's original reduction shape."""

from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pivot_split_gpu as e
from experiments.cale import pivot_split_replay as plan

original = e.replace


def replay(inputs, out, weights, row):
    result = original(inputs, out, weights, row)
    z = e.g.pack(result)[:, :, :, -1]
    base = z[0].float()
    delta = z[2].float() - base
    via_pair = e.g.norm(delta.expand(2, *delta.shape))
    via_turns = e.g.norm(z[7:9].float() - base.expand(2, *base.shape))
    row["layout"] = torch.stack([via_pair, via_turns], -1).tolist()
    return result


if __name__ == "__main__":
    args = vars(e.g.a.base.cli().parse_args())
    study = plan.Study()
    e.check(args["dest"].name == "pivot-342", "repeat destination")
    rec = e.Recorder()
    with patch.object(e, "replace", replay):
        e.g.a.run(
            **args,
            study=study,
            key="replay",
            step=partial(e.step, rec=rec),
            recorder=rec,
        )
