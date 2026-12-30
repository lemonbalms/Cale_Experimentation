"""Recover calibration features on 449 only. Keep private activations on the GPU host."""

import hashlib
import json
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from experiments.cale import pivot_aspen_gpu as a
from experiments.cale.causal_stats import check

ARCHIVE = (
    "64711508e828dced8957031701eaa8240c0d94d2b68607dcc33fec2cfd99bee3",
    "09f28e2a69b038d8357680d766111204bee12a6824117bc28b51642c2233710d",
    "1fd3edefed331bcc514e161146abc64048779389555b7d58281a1b7789d96e72",
)
STATES = ("native", "drop", "base", "direct")


def run(dest, packed, source, folder, job):
    original = a.p.ROOT / f"pivot-449/aspen-{job}.json"
    check(
        hashlib.sha256(original.read_bytes()).hexdigest() == ARCHIVE[job],
        "calibration archive",
    )
    ref = json.loads(original.read_bytes())
    target = folder / f"oak-{job}.safetensors"
    check(
        not target.exists() and dest.resolve() != original.parent.resolve(),
        "private staging",
    )
    features = []
    fixed = {}

    def record(head, vectors, d, first):
        row = ref["rows"][len(features)]
        cross = row["cross"]
        for k in STATES:
            prior = (
                (cross[a.p.NATIVE]["base"] if k == "native" else cross["core"][k])
                if k != "direct"
                else row["paths"]["natural"]["full"][15]
            )
            check(
                a.pack(a.raw(head, vectors[k]), first, k != "direct") == prior,
                "calibration output differs",
            )
        features.append(torch.stack([vectors[k] for k in STATES]).cpu())
        for name, t in (("direction", d), ("row", head.weight[34])):
            x = t.detach().cpu().clone()
            check(fixed.setdefault(name, x).equal(x), "readout changed")
        return {}, {}

    with (
        patch.object(a, "edited_scores", record),
        patch.object(a, "grid", lambda *unused: {}),
    ):
        a.run(dest, packed, source, folder, job)
    replay = json.loads((dest / f"aspen-{job}.json").read_bytes())
    check(
        all(
            replay[k] == ref[k] for k in ("spec", "tokens", "weights", "source", "fold")
        ),
        "same weights and examples",
    )
    check(
        len(features) == 24
        and all(
            r["scores"] == s["scores"]
            for r, s in zip(replay["rows"], ref["rows"], strict=True)
        ),
        "complete calibration",
    )
    state = torch.stack(features)
    check(
        state.shape == (24, 4, 64, 2048) and torch.isfinite(state).all(),
        "finite features",
    )
    save_file(
        {**fixed, "state": state},
        target,
        metadata={"archive": ARCHIVE[job], "tokens": ref["tokens"]},
    )
    print(
        "calibration verified",
        job,
        hashlib.sha256(target.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    run(**vars(a.g.iris.g.cli.cli().parse_args()))
