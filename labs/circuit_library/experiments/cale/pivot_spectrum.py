"""Descriptive geometry of the private 7 x 128 signal before and after projection."""

import hashlib
import json
import math
import sys
from pathlib import Path

from experiments.cale import lab_plan
from experiments.cale import pivot_message as p
from experiments.cale import pivot_projection as bank
from experiments.cale.causal_stats import check


def describe(table):
    import torch

    check(
        table.ndim == 2
        and len(table) == 7
        and table.shape[1] >= 7
        and table.isfinite().all()
        and table.square().sum() > 0,
        "signal",
    )
    x = table.double()
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    check(torch.isclose((u * s) @ v, x, rtol=1e-11, atol=1e-11).all(), "reconstruction")
    mass = x.square().sum()
    modal = s.square() / mass
    temporal = x.square().sum(1) / mass
    channels = x.square().sum(0) / mass
    mean = x.mean(0, keepdim=True).expand_as(x)
    check(
        torch.isclose((x - mean).square().sum() + mean.square().sum(), mass),
        "centering",
    )
    return {
        "squared_norm": mass.item(),
        "mean_fraction": (mean.square().sum() / mass).item(),
        "site_fractions": temporal.tolist(),
        "mode_fractions": modal.tolist(),
        "top_channel_fraction": channels.max().item(),
        "channels_for_90pct": int(
            (torch.sort(channels, descending=True).values.cumsum(0) < 0.90).sum()
        )
        + 1,
        "modes_for_99pct": int((modal.cumsum(0) < 0.99).sum()) + 1,
    }


def analyze(d, w):
    import torch

    check(
        d.shape == (7, 128) and w.shape == (2048, 128) and d.dtype == torch.float64,
        "shape",
    )

    def apply(x):
        return x @ w.double().T

    y = apply(d)
    first = describe(d)
    second = describe(y)
    u, s, v = torch.linalg.svd(d, full_matrices=False)
    mode = (u[:, :1] * s[:1]) @ v[:1]
    approx = apply(mode)
    return {
        "before": first,
        "after": second,
        "output_fraction_of_input_rank_one": (
            approx.square().sum() / y.square().sum()
        ).item(),
        "rms_gain": math.sqrt(second["squared_norm"] / first["squared_norm"]),
    }


def main(archive, directory):
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    w = load_file(archive / "private-columns.safetensors")["3"]
    w_sha = bank.fingerprint(w)
    check(w_sha == p.previous.prev.projection()["heads"][3]["block_sha256"], "weights")
    files = [directory / f"private-message-{i}.safetensors" for i in range(3)]
    hashes = {hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    check(len(hashes) == 1, "different calibration")
    d = load_file(files[0])["direction"]
    return {
        "plan": lab_plan.digest(p.PLAN),
        "direction_sha256": hashes.pop(),
        "weight_sha256": w_sha,
        "scope": "One WXYZ prompt A. Double precision algebra only. No behavioral intervention on singular modes, positions or channels in this diagnostic.",
        **analyze(d, w),
    }


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
