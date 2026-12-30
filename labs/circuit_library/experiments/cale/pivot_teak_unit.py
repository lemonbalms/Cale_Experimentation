"""Run a single 8-channel contribution without the original model or Cale."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


def forward(weights, x, columns=None, rows=None):
    if set(weights) != {"gate", "up", "down"} or any(
        W.shape != (8, 2048) or W.dtype != torch.bfloat16 or not torch.isfinite(W).all()
        for W in weights.values()
    ):
        raise ValueError("eight BF16 rows per projection")
    if (
        x.ndim != 2
        or x.shape[1] != 2048
        or x.dtype != torch.bfloat16
        or not torch.isfinite(x).all()
    ):
        raise ValueError("BF16 feature rows")
    if columns is not None:
        if (
            len(columns) != 8
            or len(set(columns)) != 8
            or min(columns) < 0
            or max(columns) >= 512
        ):
            raise ValueError("eight distinct columns")

        def pad(v):
            w = v.new_zeros(512, 2048)
            w[columns] = v
            return w

        weights = {key: pad(v) for key, v in weights.items()}
    n = len(x)
    if rows is not None:
        if not n or rows < n or rows > 4096:
            raise ValueError("row grid")
        x = x.repeat((rows + n - 1) // n, 1)[:rows]
    act = F.silu(F.linear(x, weights["gate"]))
    up = F.linear(x, weights["up"])
    mid = act * up
    projection = weights["down"].T
    if columns is not None:
        projection = projection.contiguous()
    output = F.linear(mid, projection)

    def selected(v):
        return v[:n] if columns is None else v[:n, columns].contiguous()

    return {
        "act": selected(act),
        "up": selected(up),
        "mid": selected(mid),
        "output": output[:n].clone(),
    }


@torch.inference_mode()
def run(weights, features, dest, device, columns=None, rows=None):
    inputs = load_file(features, device=device)
    if set(inputs) != {"x"} or dest.exists():
        raise ValueError("fresh output and features only")
    out = forward(load_file(weights, device=device), inputs["x"], columns, rows)
    save_file({k: v.cpu() for k, v in out.items()}, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("weights", "features", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--columns", type=int, nargs=8)
    parser.add_argument("--rows", type=int)
    run(**vars(parser.parse_args()))
